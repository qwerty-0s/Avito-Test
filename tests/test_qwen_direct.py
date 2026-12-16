import json
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from qwen_direct import prompt_tokens
from train_qwen_direct import answer_loss, batches, collate, training_examples


class DirectQwenTest(unittest.TestCase):
    def test_only_response_tokens_and_eos_contribute(self):
        examples = [([1, 2, 3], [4, 5, 6]), ([7, 8], [9, 6])]
        ids, mask, labels = collate(examples, 0, "cpu")
        self.assertEqual(ids.tolist(), [[1, 2, 3, 4, 5], [0, 0, 7, 8, 9]])
        self.assertEqual(mask.tolist(), [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
        self.assertEqual(labels.tolist(), [[4, 5, 6], [-100, 9, 6]])
        logits = torch.randn(2, 5, 10, requires_grad=True)
        loss = answer_loss(logits[:, -3:], labels)
        expected = (F.cross_entropy(logits[0, 2:], labels[0]) +
                    F.cross_entropy(logits[1, 3:], labels[1, 1:])) / 2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(logits.grad[1, :3].abs().sum().item(), 0)
        self.assertGreater(logits.grad[1, 3:].abs().sum().item(), 0)

    def test_prompt_has_no_label_and_seller_is_not_a_source(self):
        tokenizer = Mock(eos_token_id=6)
        tokenizer.apply_chat_template.return_value = [1, 2]
        tokenizer.encode.return_value = [4]
        tokenizer.decode.return_value = "NONE"
        row = dict(chat_id="1", vertical="Goods", target="100", payload=json.dumps([
            dict(side=False, text="Сколько?"), dict(side=True, text="100")
        ]))
        prompt_tokens(tokenizer, row, 2048)
        first = tokenizer.apply_chat_template.call_args
        other = dict(row, target="NONE")
        prompt_tokens(tokenizer, other, 2048)
        self.assertEqual(first, tokenizer.apply_chat_template.call_args)
        examples, counts = training_examples([row, other], tokenizer, 2048)
        self.assertEqual(counts["not_in_buyer"], 1)
        self.assertEqual(examples, [([1, 2], [4, 6])])

    def test_complete_even_batches_on_four_devices(self):
        items = [([i], [1, 2]) for i in range(531)]
        groups = batches(items, 16, 42)
        self.assertEqual(groups, batches(items, 16, 42))
        self.assertEqual({prompt[0] for group in groups for prompt, _ in group}, set(range(531)))
        self.assertTrue(all(len(group[rank::4]) == 4 for group in groups for rank in range(4)))


if __name__ == "__main__":
    unittest.main()
