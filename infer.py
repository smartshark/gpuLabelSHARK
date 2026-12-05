#!/usr/bin/env python3
"""
Run inference with a language model for a classification or generation task.

Expected input columns:
    text        - input text (required)
    label       - (optional, classification) ground-truth class name or ID; enables metrics
    reference   - (optional, generation) reference text; enables EM and ROUGE metrics

Examples:
    python infer.py --task classification --model-name outputs/classifier/final_model \
        --data-file data/test.csv
    python infer.py --task classification --model-name outputs/classifier/final_model \
        --dataset-name dair-ai/emotion --split test \
        --label-mapping-file outputs/classifier/results/label_mapping.json
    python infer.py --task generation --model-name meta-llama/Llama-3.2-1B-Instruct \
        --data-file data/prompts.jsonl --use-chat-template
    python infer.py --task generation --model-name outputs/generator/final_model \
        --data-file data/eval.parquet --reference-column reference \
        --prompt-template "Summarize: {text}"

Output structure:
    <output-dir>/
    ├── results/
    └── logs/

The script:
1. Loads a single split from local CSV, JSON/JSONL, or Parquet files, or a Hugging Face dataset.
2. Cleans text (and labels/references when present).
3. Loads a model from a local path or the Hugging Face Hub (auto-detecting the task
   from the model config when --task is not given).
4. Classification: predicts labels in batches; computes accuracy, macro-F1, weighted-F1,
   a classification report, and a confusion matrix when ground-truth labels are available.
5. Generation: generates text in batches; computes exact match and ROUGE when
   references are available (requires the 'rouge-score' package).
6. Stores per-example predictions or generations as JSONL.
"""

import argparse
import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


LOGGER = logging.getLogger("llm-inference")

GENERIC_LABEL_PATTERN = re.compile(r"^LABEL_\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference with a language model for a classification or generation task."
    )

    task = parser.add_argument_group("Task")

    task.add_argument(
        "--task",
        type=str, default=None, choices=["classification", "generation"],
        help="Inference task. When omitted, the task is inferred from the model configuration."
    )

    data = parser.add_argument_group("Data")

    data.add_argument(
        "--data-file",
        type=str, default=None, help="Input file local path."
    )

    data.add_argument(
        "--dataset-name",
        type=str, default=None, help="Hugging Face's dataset name."
    )
    data.add_argument(
        "--dataset-config",
        type=str, default=None, help="(Optional) Hugging Face's dataset configuration or subset."
    )
    data.add_argument(
        "--split",
        type=str, default=None,
        help="(Optional) Hugging Face dataset split. Defaults to 'test' when available, otherwise the first split."
    )

    data.add_argument(
        "--text-column",
        type=str, default="text", help="Text column name."
    )
    data.add_argument(
        "--label-column",
        type=str, default="label",
        help="(Classification) Ground-truth label column name. Metrics are skipped when the column is absent."
    )
    data.add_argument(
        "--reference-column",
        type=str, default=None,
        help="(Generation) Reference text column name. When provided, EM and ROUGE metrics are computed."
    )

    data.add_argument(
        "--max-samples",
        type=int, default=None, help="(Optional) Maximum samples, useful for quick smoke tests."
    )

    model = parser.add_argument_group("Model")

    model.add_argument(
        "--model-name",
        type=str, required=True, help="Model name on the Hugging Face Hub or local path."
    )
    model.add_argument(
        "--max-length",
        type=int, default=512, help="Maximum tokenized input sequence length."
    )
    model.add_argument(
        "--dtype",
        type=str, default="auto", choices=["auto", "float32", "float16", "bfloat16"],
        help="Model weights dtype."
    )
    model.add_argument(
        "--device-map",
        type=str, default=None,
        help="(Generation only) Passed to from_pretrained, e.g. 'auto' to shard across GPUs. Requires 'accelerate'."
    )
    model.add_argument(
        "--label-mapping-file",
        type=str, default=None,
        help="(Classification) Path to a label_mapping.json produced by the training script. "
             "Overrides the id2label mapping stored in the model configuration."
    )

    inference = parser.add_argument_group("Inference")

    inference.add_argument(
        "--batch-size",
        type=int, default=16
    )
    inference.add_argument(
        "--num-workers",
        type=int,
        default=0, help="Number of DataLoader workers (classification only)."
    )
    inference.add_argument(
        "--seed",
        type=int, default=42
    )
    inference.add_argument(
        "--save-probabilities",
        action="store_true", help="(Classification) Store per-class probabilities with each prediction."
    )

    generation = parser.add_argument_group("Generation")

    generation.add_argument(
        "--max-new-tokens",
        type=int, default=256
    )
    generation.add_argument(
        "--do-sample",
        action="store_true", help="Enable sampling. When disabled, decoding is greedy (or beam search)."
    )
    generation.add_argument(
        "--temperature",
        type=float, default=1.0, help="Sampling temperature. Only used with --do-sample."
    )
    generation.add_argument(
        "--top-p",
        type=float, default=1.0, help="Nucleus sampling probability. Only used with --do-sample."
    )
    generation.add_argument(
        "--num-beams",
        type=int, default=1
    )
    generation.add_argument(
        "--prompt-template",
        type=str, default=None,
        help="Template applied to each input before tokenization; must contain '{text}', "
             "e.g. \"Summarize: {text}\"."
    )
    generation.add_argument(
        "--use-chat-template",
        action="store_true",
        help="Wrap each (templated) input as a user message via the tokenizer chat template."
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/inference",
        help="Outputs root directory. Subdirectories are created for results and logs."
    )

    args = parser.parse_args()

    if not args.dataset_name and not args.data_file:
        parser.error("Provide either --data-file or --dataset-name")

    if args.dataset_name and args.data_file:
        parser.error(
            "Use either --dataset-name or a local file, not both"
        )

    if args.split and not args.dataset_name:
        parser.error("--split only applies to --dataset-name")

    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be greater than zero")

    if args.batch_size < 1:
        parser.error("--batch-size must be greater than zero")

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be greater than zero")

    if args.temperature <= 0.0:
        parser.error("--temperature must be greater than zero")

    if not 0.0 < args.top_p <= 1.0:
        parser.error("--top-p must be between 0 (exclusive) and 1 (inclusive)")

    if args.num_beams < 1:
        parser.error("--num-beams must be greater than zero")

    if args.num_beams > 1 and args.do_sample:
        parser.error("Use either --num-beams > 1 or --do-sample, not both")

    if args.prompt_template is not None and "{text}" not in args.prompt_template:
        parser.error("--prompt-template must contain the '{text}' placeholder")

    return args


def create_output_directories(output_dir: str) -> dict[str, Path]:
    """
    Create and return the output directories used by this run.

    Structure:
        <output_dir>/
        ├── results/
        └── logs/
    """
    run_dir = Path(output_dir).expanduser().resolve()

    directories = {
        "run": run_dir,
        "results": run_dir / "results",
        "logs": run_dir / "logs"
    }

    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    return directories


def configure_logging(logs_dir: Path) -> None:
    log_file = logs_dir / "inference.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
        force=True
    )

    LOGGER.info("Logging to %s", log_file)


def log_environment(args: argparse.Namespace) -> None:
    import datasets
    import sklearn
    import transformers

    LOGGER.info("Python: %s", sys.version.replace("\n", " "))
    LOGGER.info("PyTorch: %s", torch.__version__)
    LOGGER.info("Transformers: %s", transformers.__version__)
    LOGGER.info("Datasets: %s", datasets.__version__)
    LOGGER.info("scikit-learn: %s", sklearn.__version__)
    LOGGER.info("CUDA available: %s", torch.cuda.is_available())

    if torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            LOGGER.info("GPU %d: %s", device_index, torch.cuda.get_device_name(device_index))

        LOGGER.info("CUDA runtime: %s", torch.version.cuda)
        LOGGER.info("BF16 supported: %s", torch.cuda.is_bf16_supported())
    else:
        LOGGER.warning("No CUDA GPU detected. Model inference on CPU will be slow.")

    LOGGER.info(
        "Arguments:\n%s",
        json.dumps(vars(args), indent=2, sort_keys=True)
    )


def infer_loader_name(file_path: str) -> str:
    suffix = Path(file_path).suffix.lower()

    loaders = {
        ".csv": "csv",
        ".json": "json",
        ".jsonl": "json",
        ".parquet": "parquet"
    }

    if suffix not in loaders:
        raise ValueError(f"Unsupported file extension '{suffix}'. Use CSV, JSON, JSONL, or Parquet.")

    return loaders[suffix]


def load_raw_dataset(args: argparse.Namespace) -> Dataset:
    if args.dataset_name:
        LOGGER.info("Loading Hugging Face dataset: name=%s, config=%s", args.dataset_name, args.dataset_config)
        loaded = DatasetDict(load_dataset(args.dataset_name, args.dataset_config))

        available_splits = list(loaded)

        if args.split:
            if args.split not in loaded:
                raise ValueError(
                    f"Split '{args.split}' not found. Available splits: {available_splits}"
                )
            split_name = args.split
        elif "test" in loaded:
            split_name = "test"
        else:
            split_name = available_splits[0]
            LOGGER.warning("No 'test' split found. Falling back to '%s'.", split_name)

        LOGGER.info("Using split '%s' out of %s.", split_name, available_splits)

        return loaded[split_name]

    loader_name = infer_loader_name(args.data_file)

    LOGGER.info("Loading local %s file: %s", loader_name, args.data_file)
    loaded = load_dataset(loader_name, data_files={"data": args.data_file})

    return loaded["data"]


def normalize_example(example: dict[str, Any], text_column: str, target_column: str | None) -> dict[str, Any]:
    raw_text = example.get(text_column)
    raw_target = example.get(target_column) if target_column else None

    text = "" if raw_text is None else str(raw_text)
    text = re.sub(r"\s+", " ", text).strip()

    target_missing = raw_target is None

    if isinstance(raw_target, float) and np.isnan(raw_target):
        target_missing = True

    if isinstance(raw_target, str):
        raw_target = raw_target.strip()
        target_missing = not raw_target

    return {
        "_clean_text": text,
        "_clean_target": raw_target,
        "_target_missing": target_missing,
        "_valid": bool(text)
    }


def prepare_dataset(raw: Dataset, args: argparse.Namespace, target_column: str | None) -> Dataset:
    if args.text_column not in raw.column_names:
        raise ValueError(
            f"Dataset is missing the text column '{args.text_column}'. "
            f"Available columns: {raw.column_names}"
        )

    original_count = len(raw)

    prepared = raw.map(
        normalize_example,
        fn_kwargs={
            "text_column": args.text_column,
            "target_column": target_column
        },
        desc="Cleaning dataset."
    )

    prepared = prepared.filter(lambda example: example["_valid"], desc="Removing invalid rows.")

    columns_to_remove = [
        column
        for column in prepared.column_names
        if column not in {
            "_clean_text",
            "_clean_target",
            "_target_missing"
        }
    ]

    prepared = prepared.remove_columns(columns_to_remove)

    prepared = prepared.rename_columns({
        "_clean_text": "text",
        "_clean_target": "raw_target",
        "_target_missing": "target_missing"
    })

    if args.max_samples is not None:
        sample_count = min(args.max_samples, len(prepared))
        prepared = prepared.select(range(sample_count))

    LOGGER.info("Prepared dataset: kept %d/%d rows.", len(prepared), original_count)

    if len(prepared) == 0:
        raise ValueError("No valid rows remain after cleaning.")

    return prepared


def resolve_task(args: argparse.Namespace, config: Any) -> str:
    if args.task:
        return args.task

    architectures = getattr(config, "architectures", None) or []

    if any(name.endswith("ForSequenceClassification") for name in architectures):
        LOGGER.info("Task inferred from model architectures %s: classification", architectures)
        return "classification"

    if any(name.endswith(("ForCausalLM", "LMHeadModel")) for name in architectures):
        LOGGER.info("Task inferred from model architectures %s: generation", architectures)
        return "generation"

    raise ValueError(
        f"Could not infer the task from model architectures {architectures}. "
        "Provide --task explicitly."
    )


def resolve_dtype(dtype: str) -> Any:
    mapping = {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16
    }

    return mapping[dtype]


def label_sort_key(label: Any) -> tuple[str, str]:
    return type(label).__name__, str(label)


def resolve_label_mapping(args: argparse.Namespace, config: Any) -> dict[int, str] | None:
    """
    Resolve the id -> label mapping, in priority order:
    1. --label-mapping-file (label_mapping.json produced by the training script).
    2. config.id2label, unless it only contains generic 'LABEL_<n>' placeholders.
    3. None: raw class IDs are reported and metrics require integer labels.
    """
    if args.label_mapping_file:
        mapping_path = Path(args.label_mapping_file)

        LOGGER.info("Loading label mapping from %s", mapping_path)
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

        if "id_to_label" not in mapping:
            raise ValueError(f"'{mapping_path}' does not contain an 'id_to_label' entry.")

        return {
            int(label_id): str(label)
            for label_id, label in mapping["id_to_label"].items()
        }

    id2label = getattr(config, "id2label", None)

    if id2label:
        labels = [str(label) for label in id2label.values()]

        if all(GENERIC_LABEL_PATTERN.match(label) for label in labels):
            LOGGER.warning(
                "Model config only defines generic labels (%s). "
                "Predictions are reported as raw class IDs; pass --label-mapping-file for names.",
                labels
            )
            return None

        return {
            int(label_id): str(label)
            for label_id, label in id2label.items()
        }

    return None


def encode_ground_truth_labels(dataset: Dataset, id_to_label: dict[int, str] | None, num_labels: int) -> Dataset:
    """
    Map the (optional) ground-truth column to integer class IDs matching the model head.

    Accepted label values are the label names from the resolved mapping, or integer
    IDs within the model's label range. Unseen labels raise an error, mirroring the
    training-time check.
    """
    label_to_id = (
        {label: label_id for label_id, label in id_to_label.items()}
        if id_to_label
        else {}
    )

    def to_label_id(raw_target: Any) -> int:
        if str(raw_target) in label_to_id:
            return label_to_id[str(raw_target)]

        if isinstance(raw_target, (int, np.integer)) and 0 <= int(raw_target) < num_labels:
            return int(raw_target)

        if isinstance(raw_target, str) and raw_target.isdigit() and 0 <= int(raw_target) < num_labels:
            return int(raw_target)

        raise ValueError(
            f"Ground-truth label '{raw_target}' is neither a known label name "
            f"{sorted(label_to_id, key=label_sort_key)} nor a class ID in [0, {num_labels})."
        )

    return dataset.map(
        lambda example: {"labels": to_label_id(example["raw_target"])},
        desc="Encoding ground-truth labels."
    )


def compute_metrics(eval_prediction: Any) -> dict[str, float]:
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)

    f1_macro = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted)
    }


def convert_numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(
            value,
            (int, float, np.integer, np.floating)
        )
    }


def save_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def save_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)

    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def label_name(label_id: int, id_to_label: dict[int, str] | None) -> str:
    if id_to_label and label_id in id_to_label:
        return id_to_label[label_id]

    return str(label_id)


def run_classification(args: argparse.Namespace, dataset: Dataset, directories: dict[str, Path]) -> dict[str, float]:
    results_dir = directories["results"]
    logs_dir = directories["logs"]

    if args.device_map:
        LOGGER.warning("--device-map is ignored for classification; the Trainer handles device placement.")

    has_labels = args.label_column and not any(dataset["target_missing"])

    if args.label_column and not has_labels:
        LOGGER.info(
            "Column '%s' is absent or incomplete; running without ground-truth metrics.",
            args.label_column
        )

    LOGGER.info("Loading the tokenizer: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    LOGGER.info("Loading the classification model: %s", args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        torch_dtype=resolve_dtype(args.dtype)
    )
    model.eval()

    num_labels = model.config.num_labels
    id_to_label = resolve_label_mapping(args, model.config)

    if has_labels:
        dataset = encode_ground_truth_labels(dataset, id_to_label, num_labels)

    texts = list(dataset["text"])

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length
        )

    LOGGER.info("Tokenizing dataset with max_length=%d", args.max_length)

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=[
            column
            for column in dataset.column_names
            if column != "labels"
        ],
        desc="Tokenizing"
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=(8 if torch.cuda.is_available() else None)
    )

    use_cuda = torch.cuda.is_available()
    supports_bf16 = use_cuda and torch.cuda.is_bf16_supported()

    prediction_args = TrainingArguments(
        output_dir=str(logs_dir / "trainer"),
        per_device_eval_batch_size=args.batch_size,
        dataloader_num_workers=args.num_workers,
        report_to="none",
        seed=args.seed,
        bf16_full_eval=(args.dtype == "auto" and supports_bf16),
        fp16_full_eval=(args.dtype == "auto" and use_cuda and not supports_bf16)
    )

    trainer = Trainer(
        model=model,
        args=prediction_args,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=(compute_metrics if has_labels else None)
    )

    LOGGER.info("Running classification inference on %d examples.", len(tokenized))
    prediction_output = trainer.predict(tokenized, metric_key_prefix="test")

    logits = np.asarray(prediction_output.predictions, dtype=np.float32)
    predictions = np.argmax(logits, axis=-1)
    probabilities = softmax(logits) if args.save_probabilities else None

    rows = []

    for index, (text, predicted_id) in enumerate(zip(texts, predictions)):
        row: dict[str, Any] = {
            "text": text,
            "predicted_label_id": int(predicted_id),
            "predicted_label": label_name(int(predicted_id), id_to_label)
        }

        if has_labels:
            true_id = int(prediction_output.label_ids[index])
            row["true_label_id"] = true_id
            row["true_label"] = label_name(true_id, id_to_label)

        if probabilities is not None:
            row["probabilities"] = {
                label_name(label_id, id_to_label): float(probability)
                for label_id, probability in enumerate(probabilities[index])
            }

        rows.append(row)

    predictions_path = results_dir / "predictions.jsonl"
    save_jsonl(rows, predictions_path)
    LOGGER.info("Predictions saved to %s", predictions_path)

    if not has_labels:
        return {}

    labels = prediction_output.label_ids
    label_ids = sorted(set(map(int, labels)) | set(map(int, predictions)))
    target_names = [label_name(label_id, id_to_label) for label_id in label_ids]

    metrics = convert_numeric_metrics(prediction_output.metrics)
    metrics_path = results_dir / "test_metrics.json"
    save_json(metrics, metrics_path)

    report = classification_report(
        labels,
        predictions,
        labels=label_ids,
        target_names=target_names,
        digits=4,
        zero_division=0,
        output_dict=True
    )
    report_path = results_dir / "classification_report.json"
    save_json(report, report_path)

    matrix = confusion_matrix(labels, predictions, labels=label_ids)
    matrix_path = results_dir / "confusion_matrix.csv"
    np.savetxt(
        matrix_path,
        matrix,
        delimiter=",",
        fmt="%d",
        header=",".join(target_names),
        comments=""
    )

    LOGGER.info("Test metrics:\n%s", json.dumps(metrics, indent=2))
    LOGGER.info("Test metrics saved to %s", metrics_path)
    LOGGER.info("Classification report saved to %s", report_path)
    LOGGER.info("Confusion matrix saved to %s", matrix_path)

    return metrics


def normalize_for_exact_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def compute_generation_metrics(generations: list[str], references: list[str]) -> dict[str, float]:
    try:
        from rouge_score import rouge_scorer
    except ImportError as error:
        raise ImportError(
            "Computing generation metrics requires the 'rouge-score' package. "
            "Install it with: pip install rouge-score"
        ) from error

    exact_matches = [
        float(generation.strip() == reference.strip())
        for generation, reference in zip(generations, references)
    ]

    normalized_matches = [
        float(normalize_for_exact_match(generation) == normalize_for_exact_match(reference))
        for generation, reference in zip(generations, references)
    ]

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    rouge_scores: dict[str, list[float]] = {
        "rouge1": [],
        "rouge2": [],
        "rougeL": []
    }

    for generation, reference in zip(generations, references):
        scores = scorer.score(reference, generation)

        for rouge_name, values in rouge_scores.items():
            values.append(scores[rouge_name].fmeasure)

    return {
        "exact_match": float(np.mean(exact_matches)),
        "exact_match_normalized": float(np.mean(normalized_matches)),
        **{
            rouge_name: float(np.mean(values))
            for rouge_name, values in rouge_scores.items()
        }
    }


def build_prompts(texts: list[str], tokenizer: Any, args: argparse.Namespace) -> list[str]:
    if args.prompt_template:
        prompts = [args.prompt_template.format(text=text) for text in texts]
    else:
        prompts = list(texts)

    if args.use_chat_template:
        if tokenizer.chat_template is None:
            raise ValueError(
                "--use-chat-template was set, but the tokenizer does not define a chat template."
            )

        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False
            )
            for prompt in prompts
        ]

    return prompts


def run_generation(args: argparse.Namespace, dataset: Dataset, directories: dict[str, Path]) -> dict[str, float]:
    results_dir = directories["results"]

    has_references = args.reference_column and not any(dataset["target_missing"])

    if args.reference_column and not has_references:
        LOGGER.info(
            "Column '%s' is absent or incomplete; running without reference metrics.",
            args.reference_column
        )

    LOGGER.info("Loading the tokenizer: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, padding_side="left")

    if tokenizer.pad_token is None:
        LOGGER.info("Tokenizer has no pad token; falling back to the EOS token.")
        tokenizer.pad_token = tokenizer.eos_token

    LOGGER.info("Loading the causal language model: %s", args.model_name)

    model_kwargs: dict[str, Any] = {
        "torch_dtype": resolve_dtype(args.dtype)
    }

    if args.device_map:
        model_kwargs["device_map"] = args.device_map

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.eval()

    if not args.device_map:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
    else:
        device = model.device

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "pad_token_id": tokenizer.pad_token_id
    }

    if args.do_sample:
        generation_kwargs["temperature"] = args.temperature
        generation_kwargs["top_p"] = args.top_p

    if args.num_beams > 1:
        generation_kwargs["num_beams"] = args.num_beams

    texts = list(dataset["text"])
    references = list(dataset["raw_target"]) if has_references else None
    prompts = build_prompts(texts, tokenizer, args)

    LOGGER.info("Running generation on %d examples with %s", len(prompts), generation_kwargs)

    generations: list[str] = []

    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start:start + args.batch_size]

        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length
        ).to(device)

        with torch.inference_mode():
            output_ids = model.generate(**encoded, **generation_kwargs)

        new_token_ids = output_ids[:, encoded["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(new_token_ids, skip_special_tokens=True)

        generations.extend(text.strip() for text in decoded)

        LOGGER.info("Generated %d/%d examples.", min(start + args.batch_size, len(prompts)), len(prompts))

    rows = []

    for index, (text, prompt, generation) in enumerate(zip(texts, prompts, generations)):
        row: dict[str, Any] = {
            "text": text,
            "prompt": prompt,
            "generation": generation
        }

        if references is not None:
            row["reference"] = str(references[index])

        rows.append(row)

    generations_path = results_dir / "generations.jsonl"
    save_jsonl(rows, generations_path)
    LOGGER.info("Generations saved to %s", generations_path)

    if references is None:
        return {}

    metrics = compute_generation_metrics(
        generations,
        [str(reference) for reference in references]
    )

    metrics_path = results_dir / "generation_metrics.json"
    save_json(metrics, metrics_path)

    LOGGER.info("Generation metrics:\n%s", json.dumps(metrics, indent=2))
    LOGGER.info("Generation metrics saved to %s", metrics_path)

    return metrics


def save_run_summary(directories: dict[str, Path], task: str, example_count: int, metrics: dict[str, float]) -> None:
    summary = {
        "task": task,
        "examples": example_count,
        "metrics": metrics,
        "directories": {
            name: str(path)
            for name, path in directories.items()
        }
    }

    summary_path = directories["results"] / "run_summary.json"
    save_json(summary, summary_path)
    LOGGER.info("Run summary saved to %s", summary_path)


def main() -> None:
    # Parsing input args
    args = parse_args()

    # Creating the output directories
    directories = create_output_directories(args.output_dir)

    run_dir = directories["run"]
    results_dir = directories["results"]
    logs_dir = directories["logs"]

    # Configuring logging
    configure_logging(logs_dir)

    LOGGER.info("Run directory: %s", run_dir)
    LOGGER.info("Results directory: %s", results_dir)
    LOGGER.info("Logs directory: %s", logs_dir)

    # Fixing seeds for reproducibility
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Logging environment details (library versions, GPU support)
    log_environment(args)

    # Persisting run configuration from input arguments
    run_config_path = results_dir / "run_config.json"
    save_json(vars(args), run_config_path)
    LOGGER.info("Run configuration saved to %s", run_config_path)

    # Resolving the task from --task or the model configuration
    LOGGER.info("Loading the model configuration: %s", args.model_name)
    config = AutoConfig.from_pretrained(args.model_name)

    task = resolve_task(args, config)
    LOGGER.info("Task: %s", task)

    # Selecting the optional target column (ground-truth labels or references)
    target_column = args.label_column if task == "classification" else args.reference_column

    # Loading a single dataset split from Hugging Face or a local path
    raw_dataset = load_raw_dataset(args)
    LOGGER.info("Raw dataset: %d examples, columns=%s", len(raw_dataset), raw_dataset.column_names)

    if target_column and target_column not in raw_dataset.column_names:
        LOGGER.info("Target column '%s' not found in the dataset.", target_column)
        target_column = None

    # Cleaning the dataset
    prepared_dataset = prepare_dataset(raw_dataset, args, target_column=target_column)

    # Running the task-specific inference
    if task == "classification":
        metrics = run_classification(args, prepared_dataset, directories)
    else:
        metrics = run_generation(args, prepared_dataset, directories)

    # Saving the run summary
    save_run_summary(
        directories=directories,
        task=task,
        example_count=len(prepared_dataset),
        metrics=metrics
    )

    LOGGER.info("Run finished successfully.")
    LOGGER.info(
        "Artifacts:\n"
        "  results: %s\n"
        "  logs: %s",
        results_dir,
        logs_dir
    )


if __name__ == "__main__":
    main()