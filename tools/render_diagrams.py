"""Render committed SVG banner, architecture SVG, social preview PNG, and overview chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
TPL_DIR = REPO_ROOT / "tools" / "templates"
EXP_DIR = REPO_ROOT / "docs" / "experiments"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def render_svgs(metrics: dict) -> None:
    banner = (TPL_DIR / "banner.svg").read_text(encoding="utf-8")
    repl = {
        "__FP_2__": f"{metrics['fp_per_tp_at_2pct']:.2f}",
        "__SAVINGS__": f"${metrics['savings_vs_static_050_usd']:,.0f}",
        "__SAVINGS_PCT__": f"{metrics['savings_vs_static_050_pct']:.1f}",
        "__PEAK_REC__": f"{metrics['peak_offpeak_tuned_recall_pct']:.2f}",
        "__TESTS__": str(metrics["tests_total"]),
        "__COV__": f"{metrics['coverage_line_pct']:.1f}",
    }
    for k, v in repl.items():
        banner = banner.replace(k, v)
    (REPO_ROOT / "docs" / "banner.svg").write_text(banner, encoding="utf-8")

    arch = (TPL_DIR / "architecture.svg").read_text(encoding="utf-8")
    (REPO_ROOT / "docs" / "architecture.svg").write_text(arch, encoding="utf-8")


def render_social_preview(metrics: dict) -> None:
    img = Image.new("RGB", (1280, 640), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 14, 640], fill=(234, 88, 12))

    f_tag = _font(22, bold=True)
    f_title = _font(64, bold=True)
    f_sub = _font(26, bold=False)
    f_lbl = _font(18, bold=True)
    f_val = _font(36, bold=True)

    draw.text((64, 70), "SUPPLY CHAIN ML RISK TRIAGE", fill=(251, 146, 60), font=f_tag)
    draw.text((64, 118), "fulfillment-delay-triage", fill=(248, 250, 252), font=f_title)
    draw.text(
        (64, 212),
        "ROC-AUC stays flat (~0.87 to 0.90) while false escalations swing 13.3x.",
        fill=(203, 213, 225),
        font=f_sub,
    )

    cards = [
        ("OFF-PEAK FALSE ESCALATIONS", f"{metrics['fp_per_tp_at_2pct']:.2f} FP/TP", (251, 146, 60)),
        ("90-DAY BAYES SAVINGS", f"${metrics['savings_vs_static_050_usd']:,.0f}", (52, 211, 153)),
        (
            "PEAK RECALL COLLAPSE",
            f"{metrics['peak_offpeak_tuned_recall_pct']:.2f}%",
            (248, 113, 113),
        ),
    ]
    for idx, (label, val, color) in enumerate(cards):
        x0 = 64 + idx * 392
        y0 = 330
        draw.rounded_rectangle(
            [x0, y0, x0 + 364, y0 + 180], radius=14, fill=(30, 41, 59), outline=(71, 85, 105)
        )
        draw.text((x0 + 26, y0 + 32), label, fill=(148, 163, 184), font=f_lbl)
        draw.text((x0 + 26, y0 + 88), val, fill=color, font=f_val)

    draw.text(
        (64, 565),
        f"jayanthkodamachili/fulfillment-delay-triage  |  "
        f"{metrics['tests_total']} tests  |  {metrics['coverage_line_pct']:.2f}% line coverage",
        fill=(148, 163, 184),
        font=f_lbl,
    )
    out = REPO_ROOT / "assets" / "social-preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


def render_chart(e1: dict, e2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    rates = [r["target_base_rate_pct"] for r in e1["sweep"]]
    rocs = [r["roc_auc"] for r in e1["sweep"]]
    fptp = [r["false_escalations_per_true"] for r in e1["sweep"]]

    ax1.plot(rates, fptp, marker="o", color="#ea580c", linewidth=2.5, label="FP / TP (left)")
    ax1.set_title("ROC-AUC Flat vs. FP/TP Storm", fontweight="bold")
    ax1.set_xlabel("Delay Base Rate (%)")
    ax1.set_ylabel("False Escalations per True Late", color="#ea580c")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax1b = ax1.twinx()
    ax1b.plot(rates, rocs, marker="s", color="#0284c7", linewidth=2.2, label="ROC-AUC (right)")
    ax1b.set_ylim(0.75, 1.0)
    ax1b.set_ylabel("ROC-AUC", color="#0284c7")

    pol_names = ["static_050", "static_offpeak_tuned", "static_peak_tuned", "bayes_cost_capacity"]
    labels = ["Static 0.50", "Off-Peak Tuned", "Peak Tuned", "Bayes + Cap"]
    costs = [e2["policy_totals_90d"][k]["total_cost_usd"] / 1000.0 for k in pol_names]
    colors = ["#64748b", "#94a3b8", "#ef4444", "#16a34a"]
    bars = ax2.bar(labels, costs, color=colors, width=0.56)
    ax2.set_title("90-Day Total Triage Cost ($K)", fontweight="bold")
    ax2.set_ylabel("Total Cost ($ Thousands)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, costs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 14.0,
            f"${val:,.0f}K",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_ylim(0, max(costs) * 1.18)

    plt.tight_layout()
    out = REPO_ROOT / "docs" / "screenshots" / "triage_overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=140)
    plt.close(fig)

    manifest = {"screenshots": ["docs/screenshots/triage_overview.png"]}
    (out.parent / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    metrics = _load(REPO_ROOT / "docs" / "metrics.json")["metrics"]
    e1 = _load(EXP_DIR / "exp1_roc_invariance_vs_false_escalations.json")
    e2 = _load(EXP_DIR / "exp2_policy_cost_and_capacity_audit.json")
    render_svgs(metrics)
    render_social_preview(metrics)
    render_chart(e1, e2)
    print("[render_diagrams] Generated banner, architecture, social-preview, and triage chart")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
