"""Command-line interface for fulfillment-delay-triage."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from .config import load_policy
from .triage import RegimeAuditResult, audit_seasonal_policies


def _format_table(results: list[RegimeAuditResult]) -> str:
    lines = [
        "=== Fulfillment Delay Triage Audit ===",
        "",
        f"{'Regime':<10} {'Base%':>6} {'ROC':>6} {'Policy':<22} "
        f"{'Prec%':>6} {'Rec%':>6} {'FP/TP':>6} {'Ovf':>5} {'TotalCost($)':>13}",
        "-" * 88,
    ]
    for reg in results:
        for pm in reg.policies:
            lines.append(
                f"{reg.regime:<10} {reg.realized_base_rate_pct:>6.2f} {reg.roc_auc:>6.4f} "
                f"{pm.policy_name:<22} {pm.precision_pct:>6.2f} {pm.recall_pct:>6.2f} "
                f"{pm.false_escalations_per_true:>6.2f} {pm.overflow_dropped:>5d} "
                f"{pm.total_cost_usd:>13,.2f}"
            )
    return "\n".join(lines)


def _cmd_audit(args: argparse.Namespace) -> int:
    policy = load_policy(Path(args.config))
    _, results = audit_seasonal_policies(policy)
    if args.regime:
        results = [r for r in results if r.regime == args.regime]
        if not results:
            print(f"Unknown regime: {args.regime}", file=sys.stderr)
            return 2

    if args.json:
        payload = [dataclasses.asdict(r) for r in results]
        print(json.dumps(payload, indent=2))
    else:
        print(_format_table(results))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fulfillment-delay-triage",
        description="Audit binary delay classifiers under seasonal base-rate and capacity shifts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_audit = sub.add_parser("audit", help="Run seasonal triage policy audit")
    p_audit.add_argument(
        "--config",
        default="config/default_policy.yaml",
        help="Path to triage policy YAML",
    )
    p_audit.add_argument(
        "--regime",
        default=None,
        help="Optional single regime filter (off_peak, shoulder, peak)",
    )
    p_audit.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output",
    )
    p_audit.set_defaults(func=_cmd_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
