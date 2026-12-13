"""CLI: reproduce the submitted answer, validate CSV, or evaluate exact price F1.

Uses only Python's standard library. Original conversations must stay outside Git.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERTICALS = ("Goods", "Realty", "Services", "Transport")


def read_csv(path, required=()):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        if not set(required).issubset(columns):
            raise ValueError(f"{path}: expected columns {list(required)}, got {columns}")
        rows = list(reader)
    seen = set()
    for row in rows:
        chat_id = row.get("chat_id")
        if not isinstance(chat_id, str) or not chat_id or chat_id in seen:
            raise ValueError(f"{path}: empty or duplicate chat_id")
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{path}: malformed CSV row")
        seen.add(chat_id)
    return columns, rows


def write_answer(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["chat_id", "target_price"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def content_hash(rows):
    # Independent of CSV line endings and row order; exact strings still matter.
    pairs = sorted((row["chat_id"], row["target_price"]) for row in rows)
    encoded = json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate(test_rows, columns, answer_rows):
    if columns != ["chat_id", "target_price"]:
        raise ValueError("Answer header must be exactly chat_id,target_price")
    test_ids = {row["chat_id"] for row in test_rows}
    answer_ids = {row["chat_id"] for row in answer_rows}
    if len(test_rows) != len(answer_rows) or test_ids != answer_ids:
        raise ValueError("Answer must have exactly one row for every test chat_id")
    if any(not row["target_price"].strip() for row in answer_rows):
        raise ValueError("Empty target_price is not allowed")
    if any(row["target_price"] != row["target_price"].strip() for row in answer_rows):
        raise ValueError("Leading/trailing price whitespace is not allowed")


def reproduce(test_path, baseline_path, overrides_path, output_path):
    _, test_rows = read_csv(test_path, required=("chat_id", "vertical", "payload"))
    columns, baseline = read_csv(baseline_path, required=("chat_id", "target_price"))
    validate(test_rows, columns, baseline)
    test_by_id = {row["chat_id"]: row for row in test_rows}
    answer = {row["chat_id"]: dict(row) for row in baseline}
    manifest = json.loads(Path(overrides_path).read_text(encoding="utf-8"))
    expected_hash = manifest.get("baseline_content_sha256")
    if expected_hash and content_hash(baseline) != expected_hash:
        raise ValueError("This historical override manifest requires its matching baseline snapshot")
    changed = set()
    for edit in manifest["overrides"]:
        chat_id = edit["chat_id"]
        if chat_id in changed or chat_id not in answer:
            raise ValueError("Duplicate override or unknown chat_id")
        row = test_by_id[chat_id]
        if row["vertical"] != "Services":
            raise ValueError("Historical overrides may modify Services only")
        if answer[chat_id]["target_price"] != edit["expected_price"]:
            raise ValueError(f"Baseline does not match expected value for {chat_id}")
        price = edit["new_price"]
        if not isinstance(price, str) or not price or price != price.strip():
            raise ValueError("Invalid override price")
        if price != "NONE":
            messages = json.loads(row["payload"])
            if not any(message["side"] is False and price in message["text"] for message in messages):
                raise ValueError(f"Override is not an exact buyer substring for {chat_id}")
        answer[chat_id]["target_price"] = price
        changed.add(chat_id)
    result = [answer[row["chat_id"]] for row in baseline]
    validate(test_rows, columns, result)
    for before, after in zip(baseline, result):
        if before["chat_id"] not in changed and before != after:
            raise AssertionError("An unrelated prediction changed")
    final_hash = manifest.get("final_content_sha256")
    if final_hash and content_hash(result) != final_hash:
        raise ValueError("Final content does not match the recorded submission")
    write_answer(result, output_path)
    print(f"Saved {output_path}: {len(result)} rows; {len(changed)} Services overrides")
    print(f"Content SHA256: {content_hash(result)}")
    return result


def exact_metrics(targets, predictions):
    if len(targets) != len(predictions):
        raise ValueError("Different lengths")
    p = sum(price != "NONE" for price in predictions)
    t = sum(price != "NONE" for price in targets)
    c = sum(pred == gold and gold != "NONE" for gold, pred in zip(targets, predictions))
    return dict(P=p, T=t, C=c, precision=c / p if p else 0., recall=c / t if t else 0.,
                f1=2 * c / (p + t) if p + t else 0.)


def evaluate(labels_path, predictions_path, prediction_column=None, vertical=None):
    _, labels = read_csv(labels_path, required=("chat_id", "vertical", "target"))
    columns, predictions = read_csv(predictions_path, required=("chat_id",))
    if prediction_column is None:
        available = [column for column in ("prediction", "target_price") if column in columns]
        if len(available) != 1:
            raise ValueError("Set --prediction-column explicitly: expected prediction or target_price")
        prediction_column = available[0]
    if prediction_column not in columns or prediction_column == "target":
        raise ValueError("Invalid prediction column; ground truth cannot serve as prediction")
    prediction_by_id = {row["chat_id"]: row[prediction_column] for row in predictions}
    if any(not price.strip() for price in prediction_by_id.values()):
        raise ValueError("Empty prediction")
    label_ids = {row["chat_id"] for row in labels}
    if set(prediction_by_id) - label_ids:
        raise ValueError("Predictions contain IDs outside this labeled dataset")
    selected = [row for row in labels if vertical is None or row["vertical"] == vertical]
    if not selected or any(row["chat_id"] not in prediction_by_id for row in selected):
        raise ValueError("Predictions do not cover the selected labeled dialogues")
    result = {}
    for category in VERTICALS:
        rows = [row for row in selected if row["vertical"] == category]
        if rows:
            result[category] = exact_metrics([row["target"] for row in rows],
                                             [prediction_by_id[row["chat_id"]] for row in rows])
    result["macro_f1"] = sum(row["f1"] for row in result.values()) / len(result)
    result["evaluated_dialogues"] = len(selected)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    restore = commands.add_parser("reproduce", help="Rebuild the exact historical submission")
    restore.add_argument("--test", type=Path, required=True)
    restore.add_argument("--baseline", type=Path, default=ROOT / "artifacts/baseline_predictions.csv")
    restore.add_argument("--overrides", type=Path, default=ROOT / "configs/final_overrides.json")
    restore.add_argument("--output", type=Path, default=Path("answer.csv"))
    check = commands.add_parser("validate", help="Check answer format and complete test IDs")
    check.add_argument("--test", type=Path, required=True)
    check.add_argument("--answer", type=Path, required=True)
    score = commands.add_parser("evaluate", help="Exact-match price F1, by category")
    score.add_argument("--labels", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--prediction-column")
    score.add_argument("--vertical", choices=VERTICALS)
    score.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "reproduce":
        reproduce(args.test, args.baseline, args.overrides, args.output)
    elif args.command == "validate":
        _, rows = read_csv(args.test, ("chat_id", "vertical"))
        columns, answer = read_csv(args.answer, ("chat_id", "target_price"))
        validate(rows, columns, answer)
        print(f"Valid answer: {len(answer)} unique string IDs; no empty prices")
    else:
        result = evaluate(args.labels, args.predictions, args.prediction_column, args.vertical)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        print(text)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
