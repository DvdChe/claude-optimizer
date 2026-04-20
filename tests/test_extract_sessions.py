import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from extract_sessions import parse_session

FIXTURES = Path(__file__).parent / "fixtures"
SCRIPT = Path(__file__).parent.parent / "extract_sessions.py"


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


from datetime import datetime, timezone
from extract_sessions import is_session_in_range

_FROM = datetime(2026, 4, 15, tzinfo=timezone.utc)
_TO   = datetime(2026, 4, 20, tzinfo=timezone.utc)


def test_session_in_range():
    assert is_session_in_range({"started_at": "2026-04-18T10:00:00.000Z"}, _FROM, _TO) is True


def test_session_before_range():
    assert is_session_in_range({"started_at": "2026-04-01T09:00:00.000Z"}, _FROM, _TO) is False


def test_session_after_range():
    assert is_session_in_range({"started_at": "2026-04-21T09:00:00.000Z"}, _FROM, _TO) is False


def test_session_on_lower_boundary():
    assert is_session_in_range({"started_at": "2026-04-15T00:00:00.000Z"}, _FROM, _TO) is True


def test_session_missing_timestamp():
    assert is_session_in_range({"started_at": None}, _FROM, _TO) is False


from extract_sessions import compute_totals, compute_session_metrics

_TURNS = [
    {
        "turn_index": 0, "timestamp": "", "model": "",
        "input_tokens": 100, "cache_creation_input_tokens": 5000,
        "cache_read_input_tokens": 0, "output_tokens": 200,
        "user_chars": 24, "tool_call_count": 1, "has_thinking": False,
    },
    {
        "turn_index": 1, "timestamp": "", "model": "",
        "input_tokens": 50, "cache_creation_input_tokens": 200,
        "cache_read_input_tokens": 4800, "output_tokens": 150,
        "user_chars": 18, "tool_call_count": 0, "has_thinking": True,
    },
]


def test_compute_totals_sums():
    t = compute_totals(_TURNS)
    assert t["input_tokens"] == 150
    assert t["cache_creation_input_tokens"] == 5200
    assert t["cache_read_input_tokens"] == 4800
    assert t["output_tokens"] == 350
    assert t["turns"] == 2


def test_compute_metrics_cache_hit_rate():
    m = compute_session_metrics(_TURNS)
    # cache_read=4800, total denom=(100+5000+0)+(50+200+4800)=10150
    assert m["cache_hit_rate"] == round(4800 / 10150, 4)


def test_compute_metrics_context_growth():
    m = compute_session_metrics(_TURNS)
    # total context: (input+cache_read): first=(100+0)=100, last=(50+4800)=4850
    assert m["context_growth_ratio"] == round(4850 / 100, 2)


def test_compute_metrics_avg_tool_calls():
    m = compute_session_metrics(_TURNS)
    assert m["avg_tool_calls_per_turn"] == 0.5


def test_compute_metrics_thinking_turns():
    m = compute_session_metrics(_TURNS)
    assert m["thinking_turns"] == 1


def test_compute_metrics_zero_division():
    turns = [{
        "turn_index": 0, "timestamp": "", "model": "",
        "input_tokens": 0, "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0, "output_tokens": 0,
        "user_chars": 0, "tool_call_count": 0, "has_thinking": False,
    }]
    m = compute_session_metrics(turns)
    assert m["cache_hit_rate"] == 0.0
    assert m["context_growth_ratio"] == 1.0


def test_compute_metrics_empty_turns():
    m = compute_session_metrics([])
    assert m == {
        "cache_hit_rate": 0.0,
        "context_growth_ratio": 1.0,
        "avg_tool_calls_per_turn": 0.0,
        "thinking_turns": 0,
    }


from extract_sessions import walk_projects


def test_walk_projects_finds_all():
    results = walk_projects(FIXTURES, project_filter=None)
    names = [r[0] for r in results]
    assert "project_alpha" in names
    assert "project_beta" in names


def test_walk_projects_finds_jsonl_files():
    results = walk_projects(FIXTURES, project_filter=None)
    alpha = next(r for r in results if r[0] == "project_alpha")
    file_names = [f.name for f in alpha[2]]
    assert "session_recent.jsonl" in file_names
    assert "session_old.jsonl" in file_names


def test_walk_projects_filter_by_name():
    results = walk_projects(FIXTURES, project_filter="beta")
    assert len(results) == 1
    assert results[0][0] == "project_beta"


def test_walk_projects_filter_no_match():
    results = walk_projects(FIXTURES, project_filter="nonexistent")
    assert results == []


def test_walk_projects_nonexistent_dir(tmp_path):
    results = walk_projects(tmp_path / "does_not_exist", project_filter=None)
    assert results == []


from extract_sessions import build_output, parse_session

_PERIOD = {"from": "2026-04-15", "to": "2026-04-20"}


def _alpha_project_sessions():
    session = parse_session(FIXTURES / "project_alpha" / "session_recent.jsonl")
    return [("project_alpha", FIXTURES / "project_alpha", [session])]


def test_build_output_top_level_structure():
    out, _ = build_output(_alpha_project_sessions(), _PERIOD, summary_only=False)
    assert "generated_at" in out
    assert out["period"] == _PERIOD
    assert "totals" in out
    assert "projects" in out
    assert len(out["projects"]) == 1


def test_build_output_global_totals():
    out, _ = build_output(_alpha_project_sessions(), _PERIOD, summary_only=False)
    t = out["totals"]
    assert t["input_tokens"] == 150
    assert t["cache_creation_input_tokens"] == 5200
    assert t["cache_read_input_tokens"] == 4800
    assert t["output_tokens"] == 350
    assert t["turns"] == 2
    assert t["sessions"] == 1
    assert "cache_hit_rate" in t
    assert "avg_turns_per_session" in t


def test_build_output_includes_turns_by_default():
    out, _ = build_output(_alpha_project_sessions(), _PERIOD, summary_only=False)
    session = out["projects"][0]["sessions"][0]
    assert "turns" in session
    assert len(session["turns"]) == 2


def test_build_output_summary_only_omits_turns():
    out, _ = build_output(_alpha_project_sessions(), _PERIOD, summary_only=True)
    session = out["projects"][0]["sessions"][0]
    assert "turns" not in session


def test_build_output_session_has_metrics():
    out, _ = build_output(_alpha_project_sessions(), _PERIOD, summary_only=False)
    session = out["projects"][0]["sessions"][0]
    assert "metrics" in session
    m = session["metrics"]
    assert "cache_hit_rate" in m
    assert "context_growth_ratio" in m
    assert "avg_tool_calls_per_turn" in m
    assert "thinking_turns" in m


import subprocess
import json as json_mod


def test_cli_filters_by_date_and_project(tmp_path):
    result = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--base-dir", str(FIXTURES),
            "--since", "2026-04-15",
            "--project", "alpha",
            "--out", str(tmp_path / "out.json"),
        ],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    out = json_mod.loads((tmp_path / "out.json").read_text())
    assert len(out["projects"]) == 1
    assert out["projects"][0]["name"] == "project_alpha"
    sessions = out["projects"][0]["sessions"]
    assert len(sessions) == 1  # session_old (Apr 1) filtered out
    assert sessions[0]["session_id"] == "session-recent"
    assert "turns" in sessions[0]  # full detail by default


def test_cli_summary_only_omits_turns(tmp_path):
    result = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--base-dir", str(FIXTURES),
            "--since", "2026-04-15",
            "--summary-only",
            "--out", str(tmp_path / "out.json"),
        ],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    out = json_mod.loads((tmp_path / "out.json").read_text())
    for project in out["projects"]:
        for session in project["sessions"]:
            assert "turns" not in session


def test_cli_stdout_output():
    result = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--base-dir", str(FIXTURES),
            "--days", "5",
        ],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    out = json_mod.loads(result.stdout)
    assert "totals" in out
    assert "projects" in out
    assert "generated_at" in out
