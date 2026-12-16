import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel

from metric import NONE


MAX_ANSWER_TOKENS = 16
CLASSIFICATION_WEIGHT = 0.5


class PriceRuBERT(nn.Module):
    def __init__(self, encoder, use_classifier=True):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, 2)
        self.classifier = nn.Linear(encoder.config.hidden_size, 1) if use_classifier else None

    def forward(self, input_ids, attention_mask, buyer_ids, cls):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        start, end = self.head(states).unbind(dim=-1)
        price_logits = None
        if self.classifier is not None:
            cls_states = states[torch.arange(states.size(0), device=states.device), cls]
            price_logits = self.classifier(cls_states).squeeze(-1)
        allowed = buyer_ids >= 0
        allowed.scatter_(1, cls[:, None], True)
        return start.masked_fill(~allowed, -1e4), end.masked_fill(~allowed, -1e4), price_logits


def load_price_model(directory, device):
    state = torch.load(directory / "rubert_price.pt", map_location="cpu", weights_only=True, mmap=True)
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(directory))
    model = PriceRuBERT(encoder, use_classifier="classifier.weight" in state)
    model.load_state_dict(state)
    return model.to(device)


def load_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items() if isinstance(value, torch.Tensor)}


def forward_batch(model, batch):
    return model(batch["input_ids"], batch["attention_mask"], batch["buyer_ids"], batch["cls"])


def dialogue_logits(window_logits, window_counts):
    if len(window_counts) == window_logits.size(0):
        return window_logits
    return torch.stack([group.max() for group in window_logits.split(window_counts)])


def price_loss(start, end, window_logits, targets, window_counts):
    span_loss = (F.cross_entropy(start, targets["start"]) + F.cross_entropy(end, targets["end"])) / 2
    logits = dialogue_logits(window_logits, window_counts)
    classification_loss = F.binary_cross_entropy_with_logits(logits, targets["has_price"])
    return span_loss + CLASSIFICATION_WEIGHT * classification_loss


def span_scores(start, end, buyer_ids, cls, max_answer_tokens=MAX_ANSWER_TOKENS):
    length = start.size(1)
    starts = torch.arange(length, device=start.device)[:, None]
    ends = starts + torch.arange(max_answer_tokens, device=start.device)
    safe_ends = ends.clamp_max(length - 1)
    end_buyers = buyer_ids[:, safe_ends]
    valid = (buyer_ids[:, :, None] >= 0) & (buyer_ids[:, :, None] == end_buyers) & (ends < length)
    scores = start.float()[:, :, None] + end.float()[:, safe_ends]
    null_score = start.gather(1, cls[:, None]).float() + end.gather(1, cls[:, None]).float()
    return scores.masked_fill(~valid, -torch.inf), null_score.squeeze(1)


def best_spans(start, end, buyer_ids, cls):
    scores, null_score = span_scores(start, end, buyer_ids, cls)
    score, position = scores.flatten(1).max(dim=1)
    left = position // MAX_ANSWER_TOKENS
    right = left + position % MAX_ANSWER_TOKENS
    return left.tolist(), right.tolist(), (score - null_score).tolist()


def update_price_logits(by_chat, windows, window_logits):
    if window_logits is None:
        return
    for window, logit in zip(windows, window_logits.float().tolist()):
        by_chat[window.chat_id] = max(by_chat.get(window.chat_id, -math.inf), logit)


@torch.inference_mode()
def score_dialogues(model, loader, device):
    model.eval()
    ranked = {}
    price_logits = {}
    for batch in loader:
        tensors = load_batch(batch, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            start, end, window_logits = forward_batch(model, tensors)
        update_price_logits(price_logits, batch["windows"], window_logits)
        left, right, scores = best_spans(start, end, tensors["buyer_ids"], tensors["cls"])
        for window, first, last, score in zip(batch["windows"], left, right, scores):
            if math.isfinite(score) and (window.chat_id not in ranked or score > ranked[window.chat_id][1]):
                answer = window.text[window.offsets[first][0]:window.offsets[last][1]]
                ranked[window.chat_id] = (answer, score)
    combined = {cid: (answer, score + price_logits.get(cid, 0.0)) for cid, (answer, score) in ranked.items()}
    return combined, price_logits


def classification_metrics(rows, price_logits):
    tp = fp = fn = 0
    for row in rows:
        expected = row["target"] != NONE
        predicted = price_logits[row["chat_id"]] >= 0
        tp += expected and predicted
        fp += not expected and predicted
        fn += expected and not predicted
    return {"f1": 2 * tp / max(1, 2 * tp + fp + fn), "false_prices": fp, "missed_prices": fn}


def predict(rows, ranked, threshold):
    predictions = {}
    for row in rows:
        chat_id = row["chat_id"]
        answer, score = ranked.get(chat_id, (NONE, -math.inf))
        predictions[chat_id] = answer if score >= threshold else NONE
    return predictions
