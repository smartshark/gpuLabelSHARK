import logging
import re
import tempfile
import time

import numpy as np
import torch
from datasets import Dataset
from datetime import datetime, timezone
from pycoshark.mongomodels import Issue, Commit, VCSSystem, IssueSystem, GpuLabelResult
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from gpulabelshark.core import GpuLabelSHARK, BaseLabelApproach


GENERIC_LABEL_PATTERN = re.compile(r"^LABEL_\d+$")


def softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def label_name(label_id, id_to_label):
    if id_to_label and label_id in id_to_label:
        return id_to_label[label_id]
    return str(label_id)


def resolve_label_mapping(config):
    id2label = getattr(config, "id2label", None)
    if id2label:
        labels = [str(label) for label in id2label.values()]
        if all(GENERIC_LABEL_PATTERN.match(label) for label in labels):
            return None
        return {
            int(label_id): str(label)
            for label_id, label in id2label.items()
        }
    return None


@GpuLabelSHARK.approach
class IssueClassifier(BaseLabelApproach):
    """
    This labels commits as bugfix based on issue links and predicts if the issues are bugs with the HuggingFace
    classifier (aieng-lab/CodeLlama-7b-hf_bug-issue).

    Approach/model: Fabian C. Peña and Steffen Herbold (2025), "Evaluating Large Language Models on Non-Code Software Engineering Tasks" (https://huggingface.co/aieng-lab/CodeLlama-7b-hf_bug-issue).
    Inference logic adapted from: https://git.fim.uni-passau.de/aie/guides/faith-slurm-llm-inference/
    """

    def __init__(self):
        self._log = logging.getLogger('gpuLabelSHARK.' + self.__class__.__name__)
        self._labels = []
        self._batch_processed = False
        self._issue_cache = {}

    def _run_batch_inference(self, vcs_system_ids):
        self._log.info("First commit detected. Starting one-time batch inference for all linked issues...")

        linked_issue_ids = set()
        for commit in Commit.objects(vcs_system_ids__in=vcs_system_ids, linked_issue_ids__exists=True).only('linked_issue_ids'):
            if commit.linked_issue_ids:
                linked_issue_ids.update(commit.linked_issue_ids)

        vcs = VCSSystem.objects(id__in=vcs_system_ids).only('project_id').first()
        issue_system_ids = [its.id for its in IssueSystem.objects(project_id=vcs.project_id).only('id')] if vcs else []
        all_issues = Issue.objects(issue_system_ids__in=issue_system_ids, id__in=list(linked_issue_ids)) if linked_issue_ids and issue_system_ids else []
        texts = []
        issues_in_order = []

        for issue in all_issues:
            desc = issue.desc or ''
            title = issue.title or ''
            combined_text = "Title: {} \n Description: {}".format(title.replace('\n', ' '), desc.replace('\n', ' '))
            texts.append(re.sub(r"\s+", " ", combined_text).strip())
            issues_in_order.append(issue)

        if not texts:
            self._log.info("No issues found in the database. Skipping inference.")
            self._batch_processed = True
            return

        classification_start_time = time.time()
        self._log.info(f"Running local GPU batch inference on {len(texts)} issues...")

        model_name = "aieng-lab/CodeLlama-7b-hf_bug-issue"
        max_length = 512
        batch_size = 1
        dtype = "auto"

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype="auto"
        )
        model.eval()

        id_to_label = resolve_label_mapping(model.config)
        dataset = Dataset.from_dict({"text": texts})

        def tokenize_batch(batch):
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=max_length
            )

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

        with tempfile.TemporaryDirectory() as tmpdir:
            prediction_args = TrainingArguments(
                output_dir=tmpdir,
                per_device_eval_batch_size=batch_size,
                dataloader_num_workers=0,
                report_to="none",
                seed=42,
                bf16_full_eval=(dtype == "auto" and supports_bf16),
                fp16_full_eval=(dtype == "auto" and use_cuda and not supports_bf16)
            )

            trainer = Trainer(
                model=model,
                args=prediction_args,
                processing_class=tokenizer,
                data_collator=data_collator
            )

            prediction_output = trainer.predict(tokenized, metric_key_prefix="test")

        logits = np.asarray(prediction_output.predictions, dtype=np.float32)
        predictions = np.argmax(logits, axis=-1)
        probabilities = softmax(logits)

        for index, predicted_id in enumerate(predictions):
            if index < len(issues_in_order):
                issue = issues_in_order[index]
                predicted_label = label_name(int(predicted_id), id_to_label)
                is_bug = str(predicted_label).lower() in ["bug", "bugfix", "1"]
                self._issue_cache[str(issue.id)] = is_bug

                GpuLabelResult.objects(issue_id=issue.id, model=model_name).update_one(
                    set__issue_system_id=issue.issue_system_ids[0],
                    set__vcs_system_id=vcs.id,
                    set__predicted_label_id=int(predicted_id),
                    set__predicted_label=predicted_label,
                    set__probabilities={
                        label_name(label_id, id_to_label): float(probability)
                        for label_id, probability in enumerate(probabilities[index])
                    },
                    set__is_bugfix=is_bug,
                    set__max_length=max_length,
                    set__batch_size=batch_size,
                    set__created_at=datetime.now(timezone.utc),
                    upsert=True,
                )
        total_duration = time.time() - classification_start_time
        self._log.info(f"Successfully cached {len(self._issue_cache)} classifications in {total_duration:.2f} seconds.")
        self._batch_processed = True

    def set_commit(self, commit):
        self._labels = []
        isbugfix = False

        # Run the batch inference on the very first commit only
        if not self._batch_processed:
            self._run_batch_inference(commit.vcs_system_ids)

        # Instantly check the cache for this commit's linked issues
        if commit.linked_issue_ids is not None and len(commit.linked_issue_ids) > 0:
            for issue_id in commit.linked_issue_ids:
                # If the issue ID is in the cache and evaluated to True (bug)
                if self._issue_cache.get(str(issue_id), False):
                    isbugfix = True
                    break

        self._labels.append(('bugfix', isbugfix))
        self._log.debug(f"Final assigned label for commit: bugfix = {isbugfix}")

    def get_labels(self):
        return self._labels