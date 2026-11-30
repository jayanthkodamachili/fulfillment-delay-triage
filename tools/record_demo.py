"""Render deterministic offline CLI terminal replay to docs/video/demo.gif and demo.mp4."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "video"


def _mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    p = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    if p.exists():
        return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def _render_frame(lines: list[str], width: int = 980, height: int = 440) -> Image.Image:
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 34], fill=(30, 41, 59))
    for i, col in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        draw.ellipse([16 + i * 20, 11, 28 + i * 20, 23], fill=col)
    font = _mono_font(14)
    title = "fulfillment-delay-triage  |  offline CLI audit"
    draw.text((88, 9), title, fill=(203, 213, 225), font=font)
    y = 48
    for line in lines[:20]:
        col = (56, 189, 248) if line.startswith("$ ") else (226, 232, 240)
        if "bayes_cost_capacity" in line:
            col = (52, 211, 153)
        elif "static_peak_tuned" in line and "off_peak" in line:
            col = (251, 146, 60)
        draw.text((18, y), line[:112], fill=col, font=font)
        y += 19
    return img


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "fulfillment_delay_triage",
        "audit",
        "--config",
        str(REPO_ROOT / "config" / "default_policy.yaml"),
    ]
    res = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    out_lines = [
        "$ python3 -m fulfillment_delay_triage audit --config config/default_policy.yaml",
        "",
    ] + res.stdout.splitlines()

    frames: list[Image.Image] = []
    for end in range(1, len(out_lines) + 1):
        frames.append(_render_frame(out_lines[:end]))
    for _ in range(10):
        frames.append(frames[-1])

    gif_path = OUT_DIR / "demo.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=180,
        loop=0,
        optimize=True,
    )

    mp4_path = OUT_DIR / "demo.mp4"
    with tempfile.TemporaryDirectory() as td:
        for idx, frame in enumerate(frames):
            frame.save(Path(td) / f"frame_{idx:03d}.png")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                "6",
                "-i",
                str(Path(td) / "frame_%03d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-loglevel",
                "error",
                str(mp4_path),
            ],
            check=True,
        )

    manifest = {"gif": "docs/video/demo.gif", "mp4": "docs/video/demo.mp4", "frames": len(frames)}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[record_demo] Wrote demo.gif ({gif_path.stat().st_size // 1024} KB) and demo.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
