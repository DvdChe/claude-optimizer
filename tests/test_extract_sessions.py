import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

FIXTURES = Path(__file__).parent / "fixtures"


def test_fixtures_exist():
    assert (FIXTURES / "project_alpha" / "session_recent.jsonl").exists()
    assert (FIXTURES / "project_alpha" / "session_old.jsonl").exists()
    assert (FIXTURES / "project_beta" / "session_vscode.jsonl").exists()
