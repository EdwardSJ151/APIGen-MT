"""Chat client for the local Qwen teacher (OpenAI-compatible server). Never falls back to another model."""

from __future__ import annotations

import hashlib
import json
import random
import time

import requests

RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class TeacherUnavailable(RuntimeError):
    pass


class Chat:
    def __init__(self, base_url, model=None, api_key=None, timeout=900, extra_body=None):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
        self.timeout = timeout
        self.extra_body = extra_body or {}
        self.model = model or self.discover()
        self.calls = 0
        self.completion_tokens = 0
        self.prompt_tokens = 0

    def discover(self):
        try:
            response = requests.get(f"{self.base_url}/models", headers=self.headers, timeout=15)
            response.raise_for_status()
            models = response.json().get("data", [])
        except (requests.RequestException, ValueError) as error:
            raise TeacherUnavailable(f"No teacher server at {self.base_url}: {error}") from error
        if not models:
            raise TeacherUnavailable(f"The server at {self.base_url} lists no model")
        return models[0]["id"]

    def __call__(self, messages, tools=None, **options):
        body = {"model": self.model, "messages": messages, **self.extra_body, **options}
        if tools:
            body["tools"] = tools
        for attempt in range(4):
            try:
                response = requests.post(f"{self.base_url}/chat/completions", headers=self.headers, json=body, timeout=self.timeout)
            except requests.RequestException as error:
                if attempt == 3:
                    raise TeacherUnavailable(f"Chat request failed: {error}") from error
                time.sleep(2 ** attempt + random.random())
                continue
            if response.status_code == 200:
                data = response.json()
                usage = data.get("usage") or {}
                self.calls += 1
                self.prompt_tokens += usage.get("prompt_tokens", 0)
                self.completion_tokens += usage.get("completion_tokens", 0)
                return data["choices"][0]["message"]
            if response.status_code not in RETRY_STATUS or attempt == 3:
                raise RuntimeError(f"Chat completion returned HTTP {response.status_code}: {response.text[:300]}")
            time.sleep(2 ** attempt + random.random())
        raise RuntimeError("unreachable")


def prompt_hash(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]
