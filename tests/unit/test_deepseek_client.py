"""Unit tests for DeepSeek 4.1 API compatibility."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from pydantic import BaseModel

_ = sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from generate_step_by_step import main
from llm_local_openai_client import LocalOpenAILLMClient
from llm_remote_client import LLMClient
from llm_request_helpers import (
    build_json_messages,
    build_response_format,
    extract_message_and_reasoning,
    is_deepseek_endpoint,
)


class _PersonSchema(BaseModel):
    name: str
    age: int


class TestDeepSeekHelpers:
    def test_is_deepseek_endpoint(self):
        assert is_deepseek_endpoint("https://api.deepseek.com")
        assert is_deepseek_endpoint("https://api.deepseek.com/v1")
        assert not is_deepseek_endpoint("https://openrouter.ai/api/v1")

    def test_extract_message_and_reasoning_native(self):
        response = {
            "choices": [
                {
                    "message": {
                        "content": '{"name": "Ada", "age": 36}',
                        "reasoning_content": "Step-by-step check",
                    }
                }
            ]
        }
        content, reasoning = extract_message_and_reasoning(response)
        assert content == '{"name": "Ada", "age": 36}'
        assert reasoning == "Step-by-step check"

    def test_extract_message_and_reasoning_inline_think(self):
        response = {
            "choices": [
                {
                    "message": {
                        "content": "<think>internal</think>final answer",
                    }
                }
            ]
        }
        content, reasoning = extract_message_and_reasoning(response)
        assert content == "final answer"
        assert reasoning == "internal"

    def test_build_json_messages_mentions_json(self):
        messages = build_json_messages(
            prompt="John Doe, 30",
            system_prompt="Extract fields.",
            schema=_PersonSchema,
        )
        combined = " ".join(m["content"] for m in messages).lower()
        assert "json" in combined

    def test_build_response_format_json_object_only(self):
        fmt = build_response_format(
            schema=_PersonSchema,
            strict=False,
            json_object_only=True,
        )
        assert fmt == {"type": "json_object"}


class TestDeepSeekClients:
    def test_remote_client_defaults_to_deepseek_v4_1(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-ds-test"}, clear=True):
            client = LLMClient()
        assert client.url == "https://api.deepseek.com/v1"
        assert client.api_model == "deepseek-flash"
        assert client.tokenizer is None
        assert client.headers["Authorization"] == "Bearer sk-ds-test"
        assert client.enable_thinking is False

    def test_local_openai_client_json_output_deepseek_payload(self):
        client = LocalOpenAILLMClient(
            url="https://api.deepseek.com/v1/",
            api_key="sk-ds-test",
            api_model="deepseek-flash",
            enable_thinking=False,
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_body = {
            "choices": [
                {
                    "message": {
                        "content": '{"name": "Ada", "age": 36}',
                        "reasoning_content": "",
                    }
                }
            ]
        }

        with patch(
            "llm_local_retry.request_json_response",
            return_value=(mock_response, mock_body),
        ) as mock_req:
            parsed, reasoning = client.json_output(
                prompt="Ada is 36",
                schema=_PersonSchema,
                reasoning=True,
            )

        assert parsed == {"name": "Ada", "age": 36}
        assert reasoning == ""
        assert mock_req.call_count == 1
        call_url, _headers, payload, _timeout = mock_req.call_args.args
        assert call_url == "https://api.deepseek.com/v1/chat/completions"
        assert payload["model"] == "deepseek-flash"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["thinking"] == {"type": "disabled"}
        # Ensure no Friendli assistant-prefill message is appended
        assert payload["messages"][-1]["role"] == "user"

    def test_local_openai_client_thinking_enabled_payload(self):
        client = LocalOpenAILLMClient(
            url="https://api.deepseek.com/v1",
            api_key="sk-ds-test",
            api_model="deepseek-flash",
            enable_thinking=True,
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_body = {
            "choices": [
                {
                    "message": {
                        "content": "hello",
                        "reasoning_content": "thought process",
                    }
                }
            ]
        }

        with patch(
            "llm_local_retry.request_json_response",
            return_value=(mock_response, mock_body),
        ) as mock_req:
            content, reasoning = client.chat(
                messages=[{"role": "user", "content": "hi"}],
                kwargs={},
            )

        assert content == "hello"
        assert reasoning == "thought process"
        _, _, payload, _ = mock_req.call_args.args
        assert payload["thinking"] == {"type": "enabled"}

    def test_main_accepts_deepseek_api_key_without_openai_base(self, tmp_path: Path):
        tool_pool = tmp_path / "tools.jsonl"
        invocation_examples = tmp_path / "invocations.jsonl"
        _ = tool_pool.write_text(
            '{"api_name": "test_tool", "category": "Test"}\n',
            encoding="utf-8",
        )
        _ = invocation_examples.write_text("", encoding="utf-8")
        captured: dict[str, object] = {}

        def capture_multi_turn(**kwargs: object) -> list[object]:
            captured.update(kwargs)
            return []

        test_args = [
            "generate_step_by_step.py",
            "--mode",
            "multi-turn",
            "-n",
            "0",
            "--tool-pool",
            str(tool_pool),
            "--invocation-examples",
            str(invocation_examples),
        ]
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-ds-test"}, clear=True),
            patch.object(sys, "argv", test_args),
            patch(
                "generate_step_by_step.run_multi_turn",
                side_effect=capture_multi_turn,
            ),
        ):
            main()

        llm_client = captured["llm_client"]
        assert isinstance(llm_client, LocalOpenAILLMClient)
        assert llm_client.url == "https://api.deepseek.com/v1"
        assert llm_client.api_model == "deepseek-flash"
        assert llm_client.enable_thinking is False
