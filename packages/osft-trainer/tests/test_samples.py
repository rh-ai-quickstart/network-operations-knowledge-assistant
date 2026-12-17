"""Training-data parsing: every accepted row shape and the failure modes."""

import json

import pytest
from noka_osft.samples import ChatSample, SampleError, parse_samples, sample_from_row, write_samples


def jsonl(*rows) -> str:
    return "\n".join(json.dumps(row) for row in rows) + "\n"


def test_instruction_response_pairs():
    sample = sample_from_row({"instruction": "Triage SITE_DOWN", "response": "Check the site."})
    assert sample == ChatSample(user="Triage SITE_DOWN", assistant="Check the site.")


def test_question_answer_pairs():
    sample = sample_from_row({"question": "Q?", "answer": "A."})
    assert sample.user == "Q?"
    assert sample.assistant == "A."


def test_question_response_pairs():
    # The SDG-generated column pair (sdg_run converts it to messages before
    # upload; accepted directly so a hand-staged dataset also trains Q→A).
    sample = sample_from_row({"question": "Q?", "response": "A."})
    assert sample.user == "Q?"
    assert sample.assistant == "A."


def test_document_response_rows_are_rejected():
    # The legacy silent fallback (audit S-01): a raw knowledge-infusion row
    # used to train the model on the document chunk as the user prompt with
    # the generated question dropped. It must hard-fail instead.
    with pytest.raises(SampleError, match="no known schema"):
        sample_from_row({"document": "Runbook text", "response": "Summary of it"})


def test_document_rows_with_question_still_prefer_the_question():
    # Even when a row carries all three SDG columns, the (question,
    # response) pair wins over any document-based interpretation.
    sample = sample_from_row({"document": "Runbook text", "question": "Q?", "response": "A."})
    assert sample.user == "Q?"
    assert sample.assistant == "A."


def test_messages_rows_keep_system_prompt():
    row = {
        "messages": [
            {"role": "system", "content": "You are a NOC assistant."},
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "A."},
        ]
    }
    sample = sample_from_row(row)
    assert sample.system == "You are a NOC assistant."
    assert sample.user == "Q?"
    assert sample.assistant == "A."


def test_messages_without_system_get_none():
    row = {"messages": [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]}
    assert sample_from_row(row).system is None


def test_write_samples_round_trips_sdg_messages(tmp_path):
    row = {
        "messages": [
            {"role": "user", "content": "Which interface reported ‘link down’?"},
            {"role": "assistant", "content": "Check the interface alarm.\nThen verify the link."},
        ]
    }
    output_path = tmp_path / "training.jsonl"
    write_samples(parse_samples(jsonl(row).splitlines()), output_path)

    assert [json.loads(line) for line in output_path.read_text().splitlines()] == [row]


def test_write_samples_normalizes_legacy_pair_and_keeps_system_turn(tmp_path):
    legacy_row = {"instruction": "Check the link", "response": "Open the interface status."}
    system_row = {
        "messages": [
            {"role": "system", "content": "You are a NOC assistant."},
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "A."},
        ]
    }
    output_path = tmp_path / "training.jsonl"
    write_samples(parse_samples(jsonl(legacy_row, system_row).splitlines()), output_path)

    assert [json.loads(line) for line in output_path.read_text().splitlines()] == [
        {
            "messages": [
                {"role": "user", "content": legacy_row["instruction"]},
                {"role": "assistant", "content": legacy_row["response"]},
            ]
        },
        system_row,
    ]


def test_multi_turn_messages_are_rejected():
    # Keying content by role would silently keep only the last exchange
    # (a multi-turn array without tool turns is not a supported shape —
    # only the serving-shaped tool conversation is).
    row = {
        "messages": [
            {"role": "user", "content": "Q1?"},
            {"role": "assistant", "content": "A1."},
            {"role": "user", "content": "Q2?"},
            {"role": "assistant", "content": "A2."},
        ]
    }
    with pytest.raises(SampleError, match="exactly one user and one assistant turn"):
        sample_from_row(row)


def test_messages_with_duplicate_assistant_turn_is_rejected():
    row = {
        "messages": [
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "A1."},
            {"role": "assistant", "content": "A2."},
        ]
    }
    with pytest.raises(SampleError, match="exactly one user and one assistant turn"):
        sample_from_row(row)


def test_messages_with_duplicate_system_turn_is_rejected():
    row = {
        "messages": [
            {"role": "system", "content": "First persona."},
            {"role": "system", "content": "Second persona."},
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "A."},
        ]
    }
    with pytest.raises(SampleError, match="more than one system turn"):
        sample_from_row(row)


def test_empty_fields_do_not_match():
    with pytest.raises(SampleError, match="no known schema"):
        sample_from_row({"instruction": "only user side"})


def test_unknown_row_shape_is_rejected():
    with pytest.raises(SampleError, match="no known schema"):
        sample_from_row({"foo": "bar"})


def test_parse_samples_skips_blank_lines():
    text = jsonl({"instruction": "u1", "response": "a1"}) + "\n   \n"
    assert len(parse_samples(text.splitlines())) == 1


def test_parse_samples_empty_input_is_an_error():
    with pytest.raises(SampleError, match="no training samples"):
        parse_samples(["", "  "])


def test_parse_samples_invalid_json_reports_line_number():
    with pytest.raises(SampleError, match="line 2"):
        parse_samples([json.dumps({"instruction": "u", "response": "a"}), "{not json"])


def test_parse_samples_bad_row_reports_line_number():
    with pytest.raises(SampleError, match="line 1"):
        parse_samples(["{}"])


def test_messages_with_empty_user_content_is_rejected():
    row = {
        "messages": [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "A."},
        ]
    }
    with pytest.raises(SampleError, match="empty user or assistant"):
        sample_from_row(row)


def test_messages_with_empty_assistant_content_is_rejected():
    row = {
        "messages": [
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": ""},
        ]
    }
    with pytest.raises(SampleError, match="empty user or assistant"):
        sample_from_row(row)


def test_chat_sample_rejects_empty_content():
    # The invariant lives on the dataclass, covering every construction site.
    with pytest.raises(ValueError, match="user content"):
        ChatSample(user="", assistant="A.")
    with pytest.raises(ValueError, match="assistant content"):
        ChatSample(user="Q?", assistant="")


def tool_conversation_row(arguments) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "You are a NOC assistant."},
            {"role": "user", "content": "Which cell reported an outage?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "file_search",
                            "arguments": arguments,
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "Cell B12 is down."},
            {"role": "assistant", "content": "Cell B12 reported the outage."},
        ]
    }


def test_tool_conversation_arguments_are_normalized_to_dict():
    # The SDG rows carry the OpenAI wire-format string; the chat template's
    # |tojson would double-encode it, so the sample must store the parsed dict.
    sample = sample_from_row(tool_conversation_row('{"query": "cell outage"}'))
    call = sample.messages[2]["tool_calls"][0]
    assert call["function"]["arguments"] == {"query": "cell outage"}


def test_tool_conversation_string_arguments_are_rejected():
    # A JSON string of a JSON string (the double-encoded form) must not train.
    with pytest.raises(SampleError, match="non-empty JSON object"):
        sample_from_row(tool_conversation_row('"{\\"query\\": \\"cell outage\\"}"'))


def test_tool_conversation_list_arguments_are_rejected():
    with pytest.raises(SampleError, match="non-empty JSON object"):
        sample_from_row(tool_conversation_row("[]"))


def test_tool_conversation_invalid_json_arguments_are_rejected():
    with pytest.raises(SampleError, match="not valid JSON"):
        sample_from_row(tool_conversation_row("{query}"))


def test_write_samples_writes_normalized_tool_arguments(tmp_path):
    output_path = tmp_path / "training.jsonl"
    write_samples(
        parse_samples(jsonl(tool_conversation_row('{"query": "x"}')).splitlines()), output_path
    )

    row = json.loads(output_path.read_text())
    assert row["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"query": "x"}
