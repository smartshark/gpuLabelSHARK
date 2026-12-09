import logging
import pathlib
import json
import time
import subprocess
import os
import tempfile

from pycoshark.mongomodels import Issue, Commit
from labelSHARK.core import LabelSHARK, BaseLabelApproach



@LabelSHARK.approach
class IssueClassifier(BaseLabelApproach):
    """
    This labels commits as bugfix based on issue links and predictions is the issues are bugs with the HuggingFace
    classifier
    """

    def __init__(self):
        self._log = logging.getLogger('labelSHARK.' + self.__class__.__name__)
        self._labels = []
        self._plugin_dir = pathlib.Path(os.path.dirname(os.path.abspath(__file__))).parent
        self._batch_processed = False
        self._issue_cache = {}


    def _run_batch_inference(self):
        self._log.info("First commit detected. Starting one-time batch inference for all linked issues...")

        linked_issue_ids = set()
        for commit in Commit.objects(linked_issue_ids__exists=True).only('linked_issue_ids'):
            if commit.linked_issue_ids:
                linked_issue_ids.update(commit.linked_issue_ids)

        all_issues = Issue.objects(id__in=list(linked_issue_ids))
        issues_to_process = []
        issue_ids_in_order = []

        for issue in all_issues:
            desc = issue.desc or ''
            title = issue.title or ''
            combined_text = "Title: {} \n Description: {}".format(title.replace('\n', ' '), desc.replace('\n', ' '))
            
            issues_to_process.append({
                "id": str(issue.id),
                "text": combined_text
            })
            # Map exact text back to ID for parsing later
            issue_ids_in_order.append(str(issue.id))

        if not issues_to_process:
            self._log.info("No issues found in the database. Skipping inference.")
            self._batch_processed = True
            return
        
        infer_script = self._plugin_dir / "infer.py"
        if not infer_script.exists():
            infer_script = self._plugin_dir.parent / "infer.py"

        classification_start_time = time.time()
        self._log.info(f"Running local GPU batch inference on {len(issues_to_process)} issues...")

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = pathlib.Path(tmpdir) / "issues_to_classify.json"
            output_dir = pathlib.Path(tmpdir) / "output"
            with open(input_path, "w", encoding="utf-8") as f:
                json.dump(issues_to_process, f, indent=4)
            subprocess.run(
                [
                    "python3", "-u", str(infer_script),
                    "--task", "classification",
                    "--model-name", "aieng-lab/CodeLlama-7b-hf_bug-issue",
                    "--data-file", str(input_path),
                    "--text-column", "text",
                    "--output-dir", str(output_dir),
                    "--save-probabilities",
                    "--batch-size", "1",
                ],
                check=True,
            )

            predictions_file = output_dir / "results" / "predictions.jsonl"
            if not predictions_file.exists():
                raise RuntimeError(f"Inference finished but missing {predictions_file}")
            
            self._log.info(f"Reading batch prediction results from {predictions_file}...")
            with open(predictions_file, "r", encoding="utf-8") as f:
                for index, line in enumerate(f):
                    res = json.loads(line)
                    if index < len(issue_ids_in_order):
                        issue_id = issue_ids_in_order[index]
                        is_bug = str(res.get("predicted_label", "")).lower() in ["bug", "bugfix", "1"]
                        self._issue_cache[issue_id] = is_bug
        total_duration = time.time() - classification_start_time
        self._log.info(f"Successfully cached {len(self._issue_cache)} classifications in {total_duration:.2f} seconds.")
        self._batch_processed = True

    def set_commit(self, commit):
        self._labels = []
        isbugfix = False

        # Run the batch inference on the very first commit only
        if not self._batch_processed:
            self._run_batch_inference()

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