"""Minimal Together chat-completions client; never logs prompts or keys."""
import json
import os
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


class LLMError(RuntimeError):
    pass


def parse_json_object(text):
    def unique_pairs(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Duplicate JSON key")
            result[k] = v
        return result
    try:
        value = json.loads(text, object_pairs_hook=unique_pairs)
    except (ValueError, TypeError) as exc:
        raise LLMError("Invalid model JSON") from exc
    if not isinstance(value, dict):
        raise LLMError("Expected JSON object")
    return value


class DeepSeekClient:
    def __init__(self, model, timeout=60, retries=2):
        self.key = os.environ.get("TOGETHER_API_KEY")
        if not self.key:
            raise ValueError("Set TOGETHER_API_KEY")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Specify the available DeepSeek model ID")
        if timeout <= 0 or retries < 0:
            raise ValueError("Invalid timeout/retries")
        self.model, self.timeout, self.retries = model, timeout, retries

    def complete(self, system, data):
        body = json.dumps({
            "model": self.model, "temperature": 0, "max_tokens": 512,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
        }, ensure_ascii=False).encode("utf-8")
        request = Request("https://api.together.xyz/v1/chat/completions", data=body,
                          headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        for attempt in range(self.retries + 1):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
                choice = result["choices"][0]
                if choice.get("finish_reason") not in (None, "stop"):
                    raise LLMError("Incomplete model response")
                return parse_json_object(choice["message"]["content"])
            except HTTPError as exc:
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == self.retries:
                    raise LLMError(f"API HTTP {exc.code}") from None
            except (URLError, TimeoutError, OSError):
                if attempt == self.retries:
                    raise LLMError("API transport failure") from None
            except (KeyError, IndexError, TypeError, ValueError):
                raise LLMError("Invalid API response") from None
            time.sleep(min(2 ** attempt, 8))
        raise LLMError("API unavailable")
