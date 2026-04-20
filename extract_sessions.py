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
