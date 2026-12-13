"""Refine a saved QA CSV with DeepSeek for Services only."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution import read_csv, validate, write_answer
from src.deepseek_client import DeepSeekClient
from src.hybrid_pipeline import refine_predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="test.csv or val.csv")
    p.add_argument("--baseline", type=Path, required=True, help="QA predictions for the same data")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--allow-external-api", action="store_true", help="Confirm permission to transmit selected Services chats to Together")
    p.add_argument("--max-reviews", type=int, default=None, help="Optional cap on reviewed dialogues (up to two logical requests each, plus retries)")
    a = p.parse_args()
    if not a.allow_external_api:
        p.error("External API sends selected dialogue text. Confirm data permission with --allow-external-api.")
    if a.max_reviews is not None and a.max_reviews < 0:
        p.error("--max-reviews must be nonnegative")
    if a.output.resolve() in {a.baseline.resolve(), a.data.resolve(), a.config.resolve()}:
        p.error("Output must not overwrite an input")
    _, rows = read_csv(a.data, ("chat_id", "vertical", "payload"))
    columns, baseline = read_csv(a.baseline, ("chat_id", "target_price"))
    validate(rows, columns, baseline)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    options = {"timeout": cfg.get("timeout_seconds", 60), "retries": cfg.get("retries", 2)}
    extractor = DeepSeekClient(cfg["extractor_model"], **options)
    verifier = DeepSeekClient(cfg["verifier_model"], **options)
    answer, counts = refine_predictions(rows, baseline, extractor, verifier, a.max_reviews)
    validate(rows, ["chat_id", "target_price"], answer)
    write_answer(answer, a.output)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
