import unittest
from unittest.mock import Mock

import torch

from rubert_data import Window, collate_dialogues, collate_windows
from rubert_model import classification_metrics, dialogue_logits, predict, price_loss, score_dialogues


def window(chat_id, text, target=0):
    return Window(chat_id, text, [1, 2], [(0, 0), (0, len(text))], [-1, 0], 0, target, target)


class DialogueClassificationTest(unittest.TestCase):
    def setUp(self):
        self.first = window("a", "Торг?")
        self.last = window("a", "500", target=1)
        self.other = window("b", "10 соток")

    def test_one_label_per_dialogue_and_gradients(self):
        batch = collate_dialogues([[self.first, self.last], [self.other]], pad_token_id=0)
        self.assertEqual(batch["has_price"].tolist(), [1.0, 0.0])
        self.assertEqual(batch["start"].tolist(), [0, 1, 0])
        logits = torch.tensor([-3.0, 2.0, -1.0], requires_grad=True)
        counts = batch["window_counts"]
        self.assertEqual(dialogue_logits(logits, counts).tolist(), [2.0, -1.0])
        start = torch.zeros(3, 2, requires_grad=True)
        end = torch.zeros(3, 2, requires_grad=True)
        price_loss(start, end, logits, batch, counts).backward()
        self.assertGreater(start.grad.norm().item(), 0)
        self.assertGreater(end.grad.norm().item(), 0)
        self.assertLess(logits.grad[1].item(), 0)
        self.assertGreater(logits.grad[2].item(), 0)

    def test_dialogue_split_across_batches(self):
        batches = [collate_windows([self.first, self.other], 0), collate_windows([self.last], 0)]
        model = Mock(side_effect=[
            (torch.tensor([[0., -1.], [0., 1.]]), torch.zeros(2, 2), torch.tensor([-4., -3.])),
            (torch.tensor([[0., 0.]]), torch.zeros(1, 2), torch.tensor([2.])),
        ])
        ranked, logits = score_dialogues(model, batches, torch.device("cpu"))
        self.assertEqual(logits, {"a": 2.0, "b": -3.0})
        self.assertEqual(ranked, {"a": ("500", 2.0), "b": ("10 соток", -2.0)})
        rows = [{"chat_id": "a", "target": "500"}, {"chat_id": "b", "target": "NONE"}]
        self.assertEqual(predict(rows, ranked, 0), {"a": "500", "b": "NONE"})
        self.assertEqual(classification_metrics(rows, logits)["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
