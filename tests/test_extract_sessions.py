import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from extract_sessions import parse_session

FIXTURES = Path(__file__).parent / "fixtures"


def test_fixtures_exist():
    assert (FIXTURES / "project_alpha" / "session_recent.jsonl").exists()
    assert (FIXTURES / "project_alpha" / "session_old.jsonl").exists()
    assert (FIXTURES / "project_beta" / "session_vscode.jsonl").exists()


def test_parse_session_basic_fields():
    session = parse_session(FIXTURES / "project_alpha" / "session_recent.jsonl")
    assert session is not None
    assert session["session_id"] == "session-recent"
    assert session["ai_title"] == "Code analysis task"
    assert session["entrypoint"] == "cli"
    assert session["model"] == "claude-sonnet-4-6"
    assert session["started_at"] == "2026-04-18T10:00:00.000Z"
    assert len(session["turns"]) == 2


def test_parse_session_first_turn_tokens():
    session = parse_session(FIXTURES / "project_alpha" / "session_recent.jsonl")
    t0 = session["turns"][0]
    assert t0["turn_index"] == 0
    assert t0["input_tokens"] == 100
    assert t0["cache_creation_input_tokens"] == 5000
    assert t0["cache_read_input_tokens"] == 0
    assert t0["output_tokens"] == 200
    assert t0["tool_call_count"] == 1
    assert t0["has_thinking"] is False
    assert t0["user_chars"] == len("Hello, analyze this code")


def test_parse_session_second_turn_thinking():
    session = parse_session(FIXTURES / "project_alpha" / "session_recent.jsonl")
    t1 = session["turns"][1]
    assert t1["turn_index"] == 1
    assert t1["has_thinking"] is True
    assert t1["tool_call_count"] == 0
    assert t1["user_chars"] == len("Thanks, now fix it")
    assert t1["cache_read_input_tokens"] == 4800


def test_parse_session_returns_none_for_no_assistant_turns(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text(
        '{"type":"queue-operation","operation":"enqueue","timestamp":"2026-04-18T10:00:00.000Z","sessionId":"x"}\n'
    )
    assert parse_session(empty) is None


def test_parse_session_skips_malformed_lines(tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text(
        '{"type":"user","message":{"role":"user","content":[{"type":"text","text":"Hi"}]},'
        '"uuid":"u1","timestamp":"2026-04-18T10:00:00.000Z","sessionId":"s1","entrypoint":"cli","cwd":"/"}\n'
        'NOT VALID JSON\n'
        '{"type":"assistant","message":{"model":"claude-sonnet-4-6","id":"m1","type":"message",'
        '"role":"assistant","content":[],"usage":{"input_tokens":10,"cache_creation_input_tokens":0,'
        '"cache_read_input_tokens":0,"output_tokens":5}},"uuid":"a1",'
        '"timestamp":"2026-04-18T10:00:05.000Z","sessionId":"s1"}\n'
    )
    session = parse_session(f)
    assert session is not None
    assert len(session["turns"]) == 1
    assert session["_warnings"] == 1
