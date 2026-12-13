import json
import unittest
from src.deepseek_client import LLMError, parse_json_object
from src.hybrid_pipeline import refine_row, refine_predictions


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def complete(self, system, data):
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def row(vertical="Services", buyer="Готов заплатить 2500", seller="Цена 3000"):
    return {"chat_id": "007", "vertical": vertical, "payload": json.dumps([
        {"side": True, "text": seller}, {"side": False, "text": buyer}])}


class HybridTests(unittest.TestCase):
    def check(self, baseline, proposal, accept, expected, status, item=None):
        e, v = FakeClient(proposal), FakeClient(accept)
        self.assertEqual(refine_row(item or row(), baseline, e, v), (expected, status))
        return e.calls, v.calls

    def test_only_services(self):
        for category in ("Goods", "Realty", "Transport"):
            self.assertEqual(self.check("NONE", {"price": "2500"}, {"accept": True}, "NONE", "other_category", row(category)), (0, 0))

    def test_recover_price(self):
        self.assertEqual(self.check("NONE", {"price": "2500"}, {"accept": True}, "2500", "accepted"), (1, 1))

    def test_remove_false_positive(self):
        self.check("80", {"price": "NONE"}, {"accept": True}, "NONE", "accepted", row(buyer="Ширина 80 см"))

    def test_reject_seller_price(self):
        self.assertEqual(self.check("NONE", {"price": "3000"}, {"accept": True}, "NONE", "invalid_candidate"), (1, 0))

    def test_reject_normalization(self):
        self.check("NONE", {"price": "2 500"}, {"accept": True}, "NONE", "invalid_candidate")

    def test_semantic_rejection(self):
        self.check("NONE", {"price": "2500"}, {"accept": False}, "NONE", "rejected")

    def test_non_boolean_rejection(self):
        self.check("NONE", {"price": "2500"}, {"accept": "true"}, "NONE", "rejected")

    def test_api_fallback(self):
        self.check("NONE", LLMError("network"), {"accept": True}, "NONE", "api_or_response_error")
        self.check("NONE", {"price": "2500"}, LLMError("network"), "NONE", "api_or_response_error")

    def test_none_without_signal(self):
        self.assertEqual(self.check("NONE", {"price": "NONE"}, {"accept": True}, "NONE", "not_selected", row(buyer="Здравствуйте")), (0, 0))

    def test_limit_and_id(self):
        e, v = FakeClient({"price": "2500"}), FakeClient({"accept": True})
        result, counts = refine_predictions([row()], [{"chat_id": "007", "target_price": "NONE"}], e, v, 0)
        self.assertEqual(result, [{"chat_id": "007", "target_price": "NONE"}])
        self.assertEqual(counts, {"review_limit": 1})
        self.assertEqual(e.calls, 0)

    def test_strict_json(self):
        for value in ('{"price":"1","price":"2"}', '```json\n{}\n```', '[]'):
            with self.assertRaises(LLMError):
                parse_json_object(value)


if __name__ == "__main__":
    unittest.main()
