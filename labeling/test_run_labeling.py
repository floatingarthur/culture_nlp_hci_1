"""Exercise the inference wrapper and restart behavior with fabricated data."""

import csv
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import run_labeling as labeling


class LabelingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.inputs = self.folder / "full_inputs.csv"
        self.gold = self.folder / "gold_labels.csv"
        self.folds = self.folder / "fold_assignments.csv"
        self.targets = self.folder / "targets.csv"
        self.output = self.folder / "output"
        self.rows = [{
            "comment_id": f"fixture-{n:03}",
            "video_id": f"video-{n // 6:02}",
            "category": f"domain-{n // 30}",
            "video_title": "Synthetic title",
            "comment_raw": "Synthetic comment",
            "comment_ko": "가상 댓글",
            "language": "en",
        } for n in range(153)]
        self.scores = {field: i for i, field in enumerate(labeling.SCORES)}
        labeling.write_csv(self.inputs, self.rows, labeling.INPUT_FIELDS)
        labeling.write_csv(self.gold, [
            {"comment_id": row["comment_id"], **self.scores} for row in self.rows[:150]
        ], ("comment_id", *labeling.SCORES))
        labeling.write_csv(self.folds, [
            {"comment_id": row["comment_id"], "fold": (n // 6) % 5 + 1}
            for n, row in enumerate(self.rows[:150])
        ], ("comment_id", "fold"))
        labeling.write_csv(self.targets, [dict(comment_id="fixture-151")], ("comment_id",))

    def arguments(self, mode="final", targets=None):
        return Namespace(
            inputs=self.inputs, gold=self.gold, folds=self.folds, target_csv=targets,
            mode=mode, transport="compact", batch_size=2, limit_batches=None, model="gpt-6.2-sol",
            effort="xhigh", codex="codex", workers=2, attempts=2, timeout=420,
            output=self.output, execute=True,
        )

    def test_selection_and_fold_isolation(self):
        for mode in labeling.MODES:
            for _, heldout, examples in labeling.study_groups(self.arguments(mode)):
                self.assertEqual(len(heldout), 30)
                self.assertEqual(len(examples), 0 if mode == "zero_shot" else 30)
                self.assertFalse({r["video_id"] for r in heldout} & {r["video_id"] for r in examples})
                self.assertTrue(all("ai_evaluation" not in row for row in examples))
        _, targets, examples = next(labeling.study_groups(self.arguments(targets=self.targets)))
        self.assertEqual([row["comment_id"] for row in targets], ["fixture-151"])
        self.assertEqual(len({row["comment_id"] for row in examples}), 30)

    def test_compact_validation(self):
        request = self.rows[-2:]
        payload = {"predictions": [
            {"i": i, "s": list(range(5)), "e": "없음", "a": "해당 없음"} for i in (1, 2)
        ]}
        decoded = labeling.decode_response(payload, request, "compact")
        self.assertEqual([p["comment_id"] for p in decoded], [row["comment_id"] for row in request])
        payload["predictions"][1]["i"] = 1
        with self.assertRaises(ValueError):
            labeling.decode_response(payload, request, "compact")

    def test_prompt_uses_only_translated_text_in_compact_batches(self):
        row = {**self.rows[-1], "comment_raw": "ORIGINAL_ONLY", "comment_ko": labeling.TARGET_MARKER}
        prompt = labeling.render_prompt([row], [], "compact")
        self.assertNotIn("ORIGINAL_ONLY", prompt)
        self.assertEqual(prompt.count(labeling.TARGET_MARKER), 1)
        self.assertIn("ORIGINAL_ONLY", labeling.render_prompt([row], [], "standard"))

    def test_execute_and_resume_with_mocked_inference(self):
        args = self.arguments()

        def mock_prediction(_args, _codex, _prompt, rows):
            return [{
                "comment_id": row["comment_id"], **self.scores,
                "ai_evaluation": "없음", "ai_stance": "해당 없음",
            } for row in rows]

        with patch.object(labeling.shutil, "which", return_value="fake-codex"), patch.object(
            labeling.subprocess, "run", return_value=Namespace(stdout="codex-cli fixture")
        ), patch.object(labeling, "codex_predict", side_effect=mock_prediction) as predict:
            args.limit_batches = 1
            self.assertEqual(labeling.run(args), 0)
            self.assertEqual(predict.call_count, 1)
            args.limit_batches = None
            self.assertEqual(labeling.run(args), 0)
            self.assertEqual(predict.call_count, 2)
        with (self.output / "acceptance_predictions.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertEqual(set(rows[0]), {"comment_id", *labeling.SCORES})
        progress = json.loads((self.output / "progress.json").read_text(encoding="utf-8"))
        self.assertEqual(progress["completed"], 3)
        self.assertFalse((self.output / "run.lock").exists())


if __name__ == "__main__":
    unittest.main()
