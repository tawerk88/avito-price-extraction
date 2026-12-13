"""Historical QA preprocessing and decoding; extracted from the training notebook.

Set tokenizer, MAX_LENGTH, STRIDE, MAX_ANSWER_TOKENS before prepare_dataset().
Evaluation is sequential to keep logits aligned with window metadata.
"""
import json
import numpy as np
import pandas as pd
from datasets import Dataset
from tqdm.auto import tqdm
from transformers import Trainer

MAX_LENGTH = 512
STRIDE = 128
MAX_ANSWER_TOKENS = 32
tokenizer = None

class OrderedQATrainer(Trainer):
    def _get_eval_sampler(self, eval_dataset):
        from torch.utils.data import SequentialSampler
        if self.args.world_size != 1:
            raise ValueError("Этот QA-декодер рассчитан на один процесс; T4 x2 через DataParallel поддерживается")
        return SequentialSampler(eval_dataset)


def build_dialogue(payload: str) -> dict:
    messages = json.loads(payload)
    parts = []
    buyer_ranges = []
    current_position = 0

    for message in messages:
        role = "Продавец" if message["side"] else "Покупатель"
        prefix = f"{role}: "
        message_text = message["text"]
        message_start = current_position + len(prefix)
        message_end = message_start + len(message_text)

        if message["side"] is False:
            buyer_ranges.append((message_start, message_end))

        parts.append(prefix + message_text + "\n")
        current_position = message_end + 1

    return {"text": "".join(parts), "buyer_ranges": buyer_ranges}


def find_answer_spans(dialogue: dict, target: str) -> list:
    if target == "NONE":
        return []

    answer_spans = []
    for message_start, message_end in dialogue["buyer_ranges"]:
        position = dialogue["text"].find(target, message_start, message_end)
        while position != -1:
            answer_spans.append((position, position + len(target)))
            position = dialogue["text"].find(target, position + 1, message_end)

    return answer_spans


def get_buyer_message_ids(offsets: list, sequence_ids: list, buyer_ranges: list) -> list:
    message_ids = []

    for (token_start, token_end), sequence_id in zip(offsets, sequence_ids):
        message_id = -1
        # sequence_id == 0 — вопрос; 1 — диалог; None — служебный токен.
        if sequence_id == 1 and token_end > token_start:
            for index, (message_start, message_end) in enumerate(buyer_ranges):
                if message_start <= token_start and token_end <= message_end:
                    message_id = index
                    break
        message_ids.append(message_id)

    return message_ids


def align_answer_to_tokens(offsets: list, message_ids: list, answer_spans: list):
    start_tokens = {}
    end_tokens = {}

    for token_index, (start, end) in enumerate(offsets):
        if message_ids[token_index] >= 0:
            start_tokens.setdefault(start, token_index)
            end_tokens[end] = token_index

    for answer_start, answer_end in answer_spans:
        if answer_start not in start_tokens or answer_end not in end_tokens:
            continue
        start = start_tokens[answer_start]
        end = end_tokens[answer_end]
        if start <= end and message_ids[start] == message_ids[end]:
            return start, end

    return None


def tokenize_dialogue(dialogue: dict, vertical: str, answer_spans: list) -> list:
    question = f"Максимальная приемлемая цена покупателя. Категория: {vertical}"
    encoded = tokenizer(
        question,
        dialogue["text"],
        truncation="only_second",
        max_length=MAX_LENGTH,
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
        return_token_type_ids=False,
    )

    windows = []
    for window_index, input_ids in enumerate(encoded["input_ids"]):
        offsets = encoded["offset_mapping"][window_index]
        sequence_ids = encoded.sequence_ids(window_index)
        message_ids = get_buyer_message_ids(offsets, sequence_ids, dialogue["buyer_ranges"])
        cls_index = input_ids.index(tokenizer.cls_token_id)
        answer_tokens = align_answer_to_tokens(offsets, message_ids, answer_spans)

        model_inputs = {
            name: encoded[name][window_index]
            for name in ["input_ids", "attention_mask"]
            if name in encoded
        }
        start, end = answer_tokens if answer_tokens is not None else (cls_index, cls_index)
        model_inputs["start_positions"] = start
        model_inputs["end_positions"] = end

        windows.append({
            "model_inputs": model_inputs,
            "offsets": offsets,
            "message_ids": message_ids,
            "cls_index": cls_index,
            "has_answer": answer_tokens is not None,
        })

    return windows


def prepare_dataset(frame: pd.DataFrame, training: bool = False):
    features = []
    metadata = []
    dialogues = []
    skipped_chats = []

    for row_index, row in enumerate(tqdm(frame.itertuples(index=False), total=len(frame))):
        dialogue = build_dialogue(row.payload)
        dialogues.append(dialogue)
        target = getattr(row, "target", "NONE")
        answer_spans = find_answer_spans(dialogue, target)

        if training and target != "NONE" and not answer_spans:
            skipped_chats.append(row.chat_id)
            continue

        windows = tokenize_dialogue(dialogue, row.vertical, answer_spans)
        has_aligned_answer = any(window["has_answer"] for window in windows)
        if training and target != "NONE" and not has_aligned_answer:
            skipped_chats.append(row.chat_id)
            continue

        for window in windows:
            features.append(window["model_inputs"])
            metadata.append({
                "row_index": row_index,
                "offsets": window["offsets"],
                "message_ids": window["message_ids"],
                "cls_index": window["cls_index"],
            })

    print(f"Диалогов: {len(frame)}, окон: {len(features)}, пропущено: {len(skipped_chats)}")
    return Dataset.from_list(features), metadata, dialogues, skipped_chats


def decode_predictions(start_logits, end_logits, metadata, dialogues):
    prices = np.full(len(dialogues), "NONE", dtype=object)
    scores = np.full(len(dialogues), -np.inf)

    for window_index, window in enumerate(metadata):
        row_index = window["row_index"]
        message_ids = window["message_ids"]
        offsets = window["offsets"]
        start_scores = start_logits[window_index]
        end_scores = end_logits[window_index]
        cls_index = window["cls_index"]
        none_score = start_scores[cls_index] + end_scores[cls_index]

        for start_token, message_id in enumerate(message_ids):
            if message_id < 0:
                continue

            last_token = min(len(message_ids), start_token + MAX_ANSWER_TOKENS)
            end_tokens = []
            for end_token in range(start_token, last_token):
                if message_ids[end_token] != message_id:
                    break
                end_tokens.append(end_token)

            candidate_scores = start_scores[start_token] + end_scores[end_tokens] - none_score
            best_position = int(np.argmax(candidate_scores))
            candidate_score = float(candidate_scores[best_position])
            if candidate_score <= scores[row_index]:
                continue

            end_token = end_tokens[best_position]
            start_char = offsets[start_token][0]
            end_char = offsets[end_token][1]
            candidate = dialogues[row_index]["text"][start_char:end_char].strip()
            if candidate:
                prices[row_index] = candidate
                scores[row_index] = candidate_score

    return prices, scores
