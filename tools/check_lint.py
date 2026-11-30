"""Offline AST syntax and style linter enforcing <= 100 char lines."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "tests", "experiments", "tools")
MAX_LEN = 100


def main() -> int:
    errors: list[str] = []
    checked = 0

    for rel in SCAN_DIRS:
        base = REPO_ROOT / rel
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            checked += 1
            text = py_file.read_text(encoding="utf-8")
            try:
                ast.parse(text, filename=str(py_file))
            except SyntaxError as exc:
                errors.append(f"{py_file}: syntax error: {exc}")
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if len(line) > MAX_LEN:
                    errors.append(
                        f"{py_file.relative_to(REPO_ROOT)}:{idx}: "
                        f"line length {len(line)} > {MAX_LEN}"
                    )
                if line.endswith(" ") or line.endswith("\t"):
                    errors.append(
                        f"{py_file.relative_to(REPO_ROOT)}:{idx}: trailing whitespace"
                    )

    if errors:
        for err in errors:
            print(f"[check_lint] FAIL: {err}", file=sys.stderr)
        return 1

    print(f"[check_lint] OK: {checked} Python files passed lint checks (<= {MAX_LEN} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
