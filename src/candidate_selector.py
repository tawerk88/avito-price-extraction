"""Conservative Services-only routing; no dataset-specific IDs."""
import json
import re

NUMBER = re.compile(r"\d")
CUE = re.compile(r"руб|₽|тыс|бюджет|цен[ауые]|стоим|оплат|запла|плачу|готов|предлож|максимум|дороже|дешевле|за\s+\d|до\s+\d|\d\s*[ткр]\b", re.I)


def parse_messages(payload):
    messages = json.loads(payload)
    if not isinstance(messages, list):
        raise ValueError("Expected a list of messages")
    for message in messages:
        if not isinstance(message, dict) or type(message.get("side")) is not bool or not isinstance(message.get("text"), str):
            raise ValueError("Invalid message schema")
    return [{"side": m["side"], "text": m["text"]} for m in messages]


def buyer_texts(messages):
    return [m["text"] for m in messages if m["side"] is False]


def should_review(vertical, baseline, messages):
    if vertical != "Services":
        return False
    if baseline != "NONE":
        return True  # Review positives too: false positives and wrong spans matter.
    return any(NUMBER.search(t) and CUE.search(t) for t in buyer_texts(messages))
