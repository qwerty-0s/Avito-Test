import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ensemble import combine_predictions, load_predictions, write_answer


class EnsembleTest(unittest.TestCase):
    def test_exact_agreement_and_buyer_spans(self):
        messages = [{"side": False, "text": "Отдам 12,5к, могу 12к"}, {"side": True, "text": "15к"}]
        rows = [{"chat_id": key, "payload": json.dumps(messages)} for key in ("007", "008", "009")]
        large = {"007": "12к", "008": "12,5к", "009": "12,5к"}
        qwen4 = {"007": "12,5к", "008": "12к", "009": "15к"}
        qwen8 = {"007": "12,5к", "008": "NONE", "009": "15к"}
        answers, overrides, invalid = combine_predictions(rows, large, qwen4, qwen8)
        self.assertEqual(answers, {"007": "12,5к", "008": "12,5к", "009": "NONE"})
        self.assertEqual((overrides, invalid), (2, 1))

        with TemporaryDirectory() as directory:
            output = Path(directory) / "answer.csv"
            write_answer(output, answers)
            self.assertEqual(load_predictions(output, answers.keys()), answers)
            self.assertIn('007,"12,5к"', output.read_text(encoding="utf-8"))

    def test_rejects_missing_price_cell(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "broken.csv"
            path.write_text("chat_id,target_price\n007\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty field"):
                load_predictions(path, {"007"})
