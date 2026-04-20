#!/usr/bin/env python3
import argparse
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

PROJECTS_DIR = Path.home() / ".claude" / "projects"


def _parse_ts(ts):
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def parse_session(filepath):
    turns = []
    ai_title = None
    session_id = None
    entrypoint = "unknown"
    first_user_ts = None
    pending_user_chars = 0
    warnings = 0

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                warnings += 1
                continue

            record_type = obj.get("type")

            if record_type == "user":
                if session_id is None:
                    session_id = obj.get("sessionId") or Path(filepath).stem
                    entrypoint = obj.get("entrypoint", "unknown")
                    first_user_ts = obj.get("timestamp", "")
                content = (obj.get("message") or {}).get("content", [])
                if isinstance(content, list):
                    pending_user_chars += sum(
                        len(c.get("text", ""))
                        for c in content
                        if isinstance(c, dict) and c.get("type") == "text"
                    )
                elif isinstance(content, str):
                    pending_user_chars += len(content)

            elif record_type == "assistant":
                msg = obj.get("message") or {}
                usage = msg.get("usage", {})
                content = msg.get("content", [])
                if not isinstance(content, list):
                    content = []

                tool_call_count = sum(
                    1 for c in content
                    if isinstance(c, dict) and c.get("type") == "tool_use"
                )
                has_thinking = any(
                    c.get("type") == "thinking"
                    for c in content
                    if isinstance(c, dict)
                )

                turns.append({
                    "turn_index": len(turns),
                    "timestamp": obj.get("timestamp", ""),
                    "model": msg.get("model", "unknown"),
                    "input_tokens": usage.get("input_tokens", 0),
                    "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
                    "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "user_chars": pending_user_chars,
                    "tool_call_count": tool_call_count,
                    "has_thinking": has_thinking,
                })
                pending_user_chars = 0

            elif record_type == "ai-title":
                ai_title = obj.get("aiTitle")

    if not turns:
        return None

    return {
        "session_id": session_id or Path(filepath).stem,
        "ai_title": ai_title,
        "started_at": first_user_ts,
        "entrypoint": entrypoint,
        "model": turns[-1]["model"],  # last turn wins if model changed mid-session
        "_warnings": warnings,
        "turns": turns,
    }


def is_session_in_range(session, from_dt, to_dt):
    ts = _parse_ts(session.get("started_at") or "")
    if ts is None:
        return False
    return from_dt <= ts <= to_dt


def compute_totals(turns):
    return {
        "input_tokens": sum(t["input_tokens"] for t in turns),
        "cache_creation_input_tokens": sum(t["cache_creation_input_tokens"] for t in turns),
        "cache_read_input_tokens": sum(t["cache_read_input_tokens"] for t in turns),
        "output_tokens": sum(t["output_tokens"] for t in turns),
        "turns": len(turns),
    }


def compute_session_metrics(turns):
    if not turns:
        return {
            "cache_hit_rate": 0.0,
            "context_growth_ratio": 1.0,
            "avg_tool_calls_per_turn": 0.0,
            "thinking_turns": 0,
        }

    total_denom = sum(
        t["input_tokens"] + t["cache_creation_input_tokens"] + t["cache_read_input_tokens"]
        for t in turns
    )
    total_cache_read = sum(t["cache_read_input_tokens"] for t in turns)
    cache_hit_rate = total_cache_read / total_denom if total_denom > 0 else 0.0

    first_total = turns[0]["input_tokens"] + turns[0]["cache_read_input_tokens"]
    last_total = turns[-1]["input_tokens"] + turns[-1]["cache_read_input_tokens"]
    context_growth_ratio = (last_total / first_total) if first_total > 0 else 1.0

    avg_tool_calls = sum(t["tool_call_count"] for t in turns) / len(turns)
    thinking_turns = sum(1 for t in turns if t["has_thinking"])

    return {
        "cache_hit_rate": round(cache_hit_rate, 4),
        "context_growth_ratio": round(context_growth_ratio, 2),
        "avg_tool_calls_per_turn": round(avg_tool_calls, 2),
        "thinking_turns": thinking_turns,
    }


def walk_projects(base_dir, project_filter):
    base = Path(base_dir)
    if not base.is_dir():
        return []
    results = []
    for project_dir in sorted(base.iterdir()):
        if not project_dir.is_dir():
            continue
        if project_filter and project_filter not in project_dir.name:
            continue
        jsonl_files = sorted(project_dir.glob("*.jsonl"))
        if jsonl_files:
            results.append((project_dir.name, project_dir, jsonl_files))
    return results


def build_output(project_sessions, period, summary_only):
    global_totals = {k: 0 for k in (
        "input_tokens", "cache_creation_input_tokens",
        "cache_read_input_tokens", "output_tokens", "turns", "sessions"
    )}
    projects_out = []
    total_warnings = 0

    for project_name, project_path, sessions in project_sessions:
        proj_totals = {k: 0 for k in (
            "input_tokens", "cache_creation_input_tokens",
            "cache_read_input_tokens", "output_tokens", "turns", "sessions"
        )}
        sessions_out = []

        for session in sessions:
            turns = session["turns"]
            totals = compute_totals(turns)
            metrics = compute_session_metrics(turns)
            total_warnings += session.get("_warnings", 0)

            session_out = {
                "session_id": session["session_id"],
                "ai_title": session["ai_title"],
                "started_at": session["started_at"],
                "entrypoint": session["entrypoint"],
                "model": session["model"],
                "totals": totals,
                "metrics": metrics,
            }
            if not summary_only:
                session_out["turns"] = turns
            sessions_out.append(session_out)

            for k in ("input_tokens", "cache_creation_input_tokens",
                      "cache_read_input_tokens", "output_tokens"):
                proj_totals[k] += totals[k]
            proj_totals["turns"] += totals["turns"]
            proj_totals["sessions"] += 1

        proj_denom = (proj_totals["input_tokens"]
                      + proj_totals["cache_creation_input_tokens"]
                      + proj_totals["cache_read_input_tokens"])
        proj_totals["cache_hit_rate"] = (
            round(proj_totals["cache_read_input_tokens"] / proj_denom, 4)
            if proj_denom > 0 else 0.0
        )
        proj_totals["avg_turns_per_session"] = (
            round(proj_totals["turns"] / proj_totals["sessions"], 2)
            if proj_totals["sessions"] > 0 else 0.0
        )

        projects_out.append({
            "name": project_name,
            "path": str(project_path),
            "totals": proj_totals,
            "sessions": sessions_out,
        })

        for k in ("input_tokens", "cache_creation_input_tokens",
                  "cache_read_input_tokens", "output_tokens", "turns", "sessions"):
            global_totals[k] += proj_totals[k]

    g_denom = (global_totals["input_tokens"]
               + global_totals["cache_creation_input_tokens"]
               + global_totals["cache_read_input_tokens"])
    global_totals["cache_hit_rate"] = (
        round(global_totals["cache_read_input_tokens"] / g_denom, 4)
        if g_denom > 0 else 0.0
    )
    global_totals["avg_turns_per_session"] = (
        round(global_totals["turns"] / global_totals["sessions"], 2)
        if global_totals["sessions"] > 0 else 0.0
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "period": period,
        "totals": global_totals,
        "projects": projects_out,
        "_warnings": total_warnings,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract Claude Code session history for token usage audit"
    )
    parser.add_argument(
        "--days", type=int, default=7,
        help="Sessions from last N days (default: 7)"
    )
    parser.add_argument(
        "--since", metavar="DATE",
        help="Sessions since YYYY-MM-DD (overrides --days)"
    )
    parser.add_argument(
        "--project", metavar="NAME",
        help="Filter by project name (substring match)"
    )
    parser.add_argument(
        "--summary-only", action="store_true",
        help="Omit per-turn detail"
    )
    parser.add_argument(
        "--out", metavar="FILE",
        help="Write JSON to file instead of stdout"
    )
    parser.add_argument(
        "--base-dir", type=Path, default=PROJECTS_DIR,
        help="Override ~/.claude/projects/ path (default: %(default)s)"
    )
    args = parser.parse_args()

    to_dt = datetime.now(timezone.utc)
    if args.since:
        from_dt = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc)
    else:
        from_dt = to_dt - timedelta(days=args.days)

    period = {"from": from_dt.strftime("%Y-%m-%d"), "to": to_dt.strftime("%Y-%m-%d")}

    projects = walk_projects(args.base_dir, args.project)
    project_sessions = []

    for project_name, project_path, jsonl_files in projects:
        sessions = []
        for filepath in jsonl_files:
            session = parse_session(filepath)
            if session is None:
                continue
            if not is_session_in_range(session, from_dt, to_dt):
                continue
            sessions.append(session)
        if sessions:
            project_sessions.append((project_name, project_path, sessions))

    output = build_output(project_sessions, period, args.summary_only)

    warnings = output.pop("_warnings", 0)
    if warnings:
        print(f"Warning: {warnings} malformed JSONL lines skipped", file=sys.stderr)

    result = json.dumps(output, indent=2, default=str)

    if args.out:
        Path(args.out).write_text(result, encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
