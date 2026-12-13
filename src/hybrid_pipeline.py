"""Automatic postprocessing of QA predictions; no historical overrides."""
from collections import Counter
from .candidate_selector import parse_messages, should_review
from .deepseek_client import LLMError
from .llm_validator import extract_candidate, verify_candidate


def refine_row(row, baseline, extractor, verifier):
    if row["vertical"] != "Services":
        return baseline, "other_category"
    try:
        messages = parse_messages(row["payload"])
    except (ValueError, TypeError):
        return baseline, "invalid_payload"
    if not should_review(row["vertical"], baseline, messages):
        return baseline, "not_selected"
    try:
        candidate = extract_candidate(extractor, messages, baseline)
        if candidate is None:
            return baseline, "invalid_candidate"
        if candidate == baseline:
            return baseline, "unchanged"
        if verify_candidate(verifier, messages, baseline, candidate):
            return candidate, "accepted"
        return baseline, "rejected"
    except LLMError:
        return baseline, "api_or_response_error"


def refine_predictions(rows, baseline_rows, extractor, verifier, max_reviews=None):
    if max_reviews is not None and max_reviews < 0:
        raise ValueError("max_reviews must be nonnegative")
    by_id = {r["chat_id"]: r["target_price"] for r in baseline_rows}
    if (len(by_id) != len(baseline_rows) or len({r["chat_id"] for r in rows}) != len(rows)
            or set(by_id) != {r["chat_id"] for r in rows}):
        raise ValueError("Baseline must cover exactly the input IDs")
    output, counts = [], Counter()
    reviews = 0
    for row in rows:
        old = by_id[row["chat_id"]]
        if row["vertical"] == "Services" and max_reviews is not None and reviews >= max_reviews:
            price, status = old, "review_limit"
        else:
            price, status = refine_row(row, old, extractor, verifier)
            if status not in {"other_category", "invalid_payload", "not_selected"}:
                reviews += 1
        counts[status] += 1
        output.append({"chat_id": row["chat_id"], "target_price": price})
    return output, dict(counts)
