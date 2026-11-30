"""Offline stdlib unittest runner with trace line coverage and JUnit XML output."""

from __future__ import annotations

import ast
import json
import sys
import time
import trace
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "fulfillment_delay_triage"


def _executable_lines(py_file: Path) -> set[int]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, str):
                    continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                lines.add(node.lineno)
                continue
            lines.add(node.lineno)
    return lines


def _write_junit(result: unittest.TestResult, elapsed: float, out_path: Path) -> None:
    suite = ET.Element(
        "testsuite",
        attrib={
            "name": "fulfillment-delay-triage",
            "tests": str(result.testsRun),
            "failures": str(len(result.failures)),
            "errors": str(len(result.errors)),
            "time": f"{elapsed:.3f}",
        },
    )
    ET.ElementTree(suite).write(out_path, encoding="utf-8", xml_declaration=True)


def main() -> int:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    tracer = trace.Trace(count=True, trace=False)
    t0 = time.perf_counter()

    def _run_all() -> unittest.TestResult:
        loader = unittest.TestLoader()
        suite = loader.discover(str(REPO_ROOT / "tests"), pattern="test_*.py")
        runner = unittest.TextTestRunner(verbosity=1)
        return runner.run(suite)

    result = tracer.runfunc(_run_all)
    elapsed = time.perf_counter() - t0
    counts = tracer.results().counts

    hit_by_file: dict[Path, set[int]] = {}
    for (fname, lineno), count in counts.items():
        if count > 0:
            p = Path(fname).resolve()
            hit_by_file.setdefault(p, set()).add(lineno)

    total_exec = 0
    total_hit = 0
    file_cov: dict[str, dict[str, object]] = {}
    for py_file in sorted(SRC_ROOT.glob("*.py")):
        if py_file.name == "__main__.py":
            continue
        exec_lines = _executable_lines(py_file)
        hits = exec_lines & hit_by_file.get(py_file.resolve(), set())
        total_exec += len(exec_lines)
        total_hit += len(hits)
        pct = (100.0 * len(hits) / len(exec_lines)) if exec_lines else 100.0
        file_cov[py_file.name] = {
            "covered": len(hits),
            "total": len(exec_lines),
            "percent_covered": round(pct, 2),
        }

    overall = (100.0 * total_hit / total_exec) if total_exec else 100.0
    cov_payload = {
        "totals": {
            "covered_lines": total_hit,
            "num_statements": total_exec,
            "percent_covered": round(overall, 2),
        },
        "files": file_cov,
    }
    (REPO_ROOT / "coverage.json").write_text(json.dumps(cov_payload, indent=2), encoding="utf-8")
    _write_junit(result, elapsed, REPO_ROOT / "junit.xml")

    print(
        f"\n[run_tests] {result.testsRun} tests executed | "
        f"failures={len(result.failures)} errors={len(result.errors)} | "
        f"line_coverage={overall:.2f}% ({total_hit}/{total_exec})"
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
