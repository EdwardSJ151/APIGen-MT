import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
pytest.importorskip("transformers")
import v1_sft  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_user", "description": "Get a user", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(v1_sft.MODEL, local_files_only=True)
    except OSError:
        pytest.skip("the Qwen3.5 tokenizer is not in the local cache")


def call(i, name, arguments, reasoning=None):
    message = {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": arguments}}]}
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


def row(messages, supervise):
    return {"id": "r", "messages": messages, "tools": TOOLS, "supervise": supervise}


def trained_text(tokenizer, ids, labels):
    spans, run = [], []
    for token, label in zip(ids, labels):
        if label != -100:
            run.append(token)
        elif run:
            spans.append(tokenizer.decode(run))
            run = []
    return spans + ([tokenizer.decode(run)] if run else [])


TURN_ONE = [{"role": "user", "content": "find user 7"}, call(1, "get_user", json.dumps({"id": "7"}), "think one"),
            {"role": "tool", "tool_call_id": "c1", "content": "{\"name\": \"Ann\"}"}, {"role": "assistant", "content": "It is Ann.", "reasoning_content": "think two"}]
TURN_TWO = [{"role": "user", "content": "and user 9"}, call(2, "get_user", json.dumps({"id": "9"})),
            {"role": "tool", "tool_call_id": "c2", "content": "{\"name\": \"Bob\"}"}, {"role": "assistant", "content": "It is Bob."}]


def test_only_what_the_model_generates_is_trained_and_reasoning_is_left_out(tokenizer):
    ids, labels, why = v1_sft.tokenized_row(tokenizer, row(TURN_ONE + TURN_TWO, [5, 7]), 4096)
    assert why is None
    first, second = trained_text(tokenizer, ids, labels)
    assert first == "<tool_call>\n<function=get_user>\n<parameter=id>\n9\n</parameter>\n</function>\n</tool_call><|im_end|>"
    assert second == "It is Bob.<|im_end|>"
    text = tokenizer.decode(ids)
    assert "think one" not in text and "think two" not in text
    assert tokenizer.decode(ids[-3:]).endswith("<|im_end|>")


def test_the_trained_span_starts_where_the_inference_prompt_ends(tokenizer):
    messages = TURN_ONE + TURN_TWO
    ids, labels, _ = v1_sft.tokenized_row(tokenizer, row(messages, [5]), 4096)
    prompt = tokenizer(tokenizer.apply_chat_template(v1_sft.prepared(messages)[:5], tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                       add_special_tokens=False)["input_ids"]
    first = next(i for i, label in enumerate(labels) if label != -100)
    assert ids[:first] == prompt


def test_a_row_over_the_budget_is_dropped_and_a_user_target_is_refused(tokenizer):
    assert v1_sft.tokenized_row(tokenizer, row(TURN_ONE, [3]), 10)[2] == "too_long"
    assert v1_sft.tokenized_row(tokenizer, row(TURN_ONE, [0]), 4096)[2] == "no_assistant_target"
    assert v1_sft.tokenized_row(tokenizer, row(TURN_ONE, []), 4096)[2] == "no_assistant_target"


def test_string_arguments_become_objects_and_none_content_becomes_empty():
    out = v1_sft.prepared(TURN_ONE)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"id": "7"}
    assert out[1]["content"] == "" and "reasoning_content" not in out[1]
    assert TURN_ONE[1]["tool_calls"][0]["function"]["arguments"] == '{"id": "7"}'


def test_the_envelope_of_the_env_sessions_is_taken_off_the_tool_results_and_nothing_else():
    assert v1_sft.tool_body('{"ok": true, "result": {"id": 3}}') == '{"id": 3}'
    assert v1_sft.tool_body('{"ok": true, "result": {}}') == "{}"
    assert json.loads(v1_sft.tool_body('{"ok": false, "error": {"type": "not_found", "message": "no such id"}}')) == {"error": {"type": "not_found", "message": "no such id"}}
    for body in ('{"ok": true}', '{"ok": true, "channel": "c1"}', '{"current_directory_content": ["a"]}', "plain text", '{"error": "cd: no such file"}'):
        assert v1_sft.tool_body(body) == body
