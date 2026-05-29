from __future__ import annotations

from llm_ft import chat_backend


def test_instruction_prompt_matches_reference_template(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_PROMPT_FORMAT", "instruction")

    prompt = chat_backend._messages_to_prompt([
        {"role": "user", "content": "hello"},
    ])

    assert prompt == "### Instruction:\nhello\n\n### Response:\n"


def test_instruction_prompt_preserves_context_as_input(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_PROMPT_FORMAT", "instruction")

    prompt = chat_backend._messages_to_prompt([
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
    ])

    assert prompt.startswith("### Instruction:\nsecond question\n\n### Input:\n")
    assert "System:\nAnswer briefly." in prompt
    assert "User:\nfirst question" in prompt
    assert "Assistant:\nfirst answer" in prompt
    assert prompt.endswith("### Response:\n")


def test_chat_prompt_mode_preserves_legacy_format(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_PROMPT_FORMAT", "chat")

    prompt = chat_backend._messages_to_prompt([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ])

    assert prompt == "System: sys\nUser: hi\nAssistant: "



def test_instruction_mode_uses_default_stop_markers(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_PROMPT_FORMAT", "instruction")

    stops = chat_backend._stop_sequences()

    assert "<|im_start|>" in stops
    assert "### Response:" in stops



def test_stream_stop_filter_trims_split_chat_markers() -> None:
    stop_filter = chat_backend._StreamStopFilter(["<|im_start|>"])

    emitted = []
    for chunk in ["Hello! How can I help you today?<|im_", "start|>user", "ignored"]:
        text, should_stop = stop_filter.push(chunk)
        if text:
            emitted.append(text)
        if should_stop:
            break

    tail = stop_filter.flush()
    if tail:
        emitted.append(tail)

    assert "".join(emitted) == "Hello! How can I help you today?"
