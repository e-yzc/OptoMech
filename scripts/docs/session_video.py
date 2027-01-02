"""Render a recorded agent session (optomech.view.recording) to an MP4 by driving its viewer in Chrome.

    uv run --no-project --with playwright --with pillow python scripts/docs/session_video.py examples/sessions/michelson_dark

It starts `optomech view --session DIR` on a free port, steps through the session in headless Chrome (the
installed one: Playwright's `channel="chrome"`, so nothing is downloaded) and writes, by default,
examples/sessions/videos/<session>.mp4 (git-ignored): a title card with the person's request, one shot per tool call
held long enough to read the agent's narration (captioned on the bench, a refused call in red), a slow orbit of the
finished bench, and a card with the agent's final message. Needs ffmpeg on PATH. Each render uses its own temporary
directory for frames and removes it on exit. The session folder is only read.

Playwright and Pillow are not dependencies of the package (`--with` brings them for this run only), which is why this
lives in scripts/ and not in optomech/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
W, H = 1600, 900
FPS_ORBIT = 15
FONTS = ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
BOLDS = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
BG, FG, MUTED, ACCENT, BAD = (17, 21, 27), (230, 234, 240), (140, 150, 165), (255, 140, 60), (235, 90, 90)


def font(size: int, bold: bool = False):
    for path in BOLDS if bold else FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def card(path: Path, kicker: str, title: str, body: str, footer: str) -> None:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((120, 150), kicker, font=font(28, True), fill=ACCENT)
    y = 205
    for line in textwrap.wrap(title, 48):
        d.text((120, y), line, font=font(58, True), fill=FG)
        y += 72
    y += 30
    size = 34 if len(body) < 420 else 27 if len(body) < 900 else 22
    width = 78 if size == 34 else 100 if size == 27 else 124
    for para in body.split("\n"):
        for line in textwrap.wrap(para, width):
            d.text((120, y), line, font=font(size), fill=FG)
            y += int(size * 1.45)
        y += 8
    d.text((120, H - 90), footer, font=font(24), fill=MUTED)
    im.save(path)


def caption(path: Path, k: int, n: int, tool: str, ok: bool | None, say: str, bench_right: int) -> None:
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    lines = textwrap.wrap(say, 92)[:4]
    h = 58 + 34 * len(lines)
    x0, y0, x1 = 20, H - h - 110, bench_right - 20
    d.rounded_rectangle((x0, y0, x1, y0 + h), 12, fill=(12, 15, 20, 225))
    refused = ok is False
    d.text((x0 + 20, y0 + 14), f"STEP {k}/{n} · {tool}" + (" · REFUSED" if refused else ""), font=font(20, True),
           fill=BAD if refused else ACCENT)
    for i, line in enumerate(lines):
        d.text((x0 + 20, y0 + 46 + 34 * i), line, font=font(26), fill=FG)
    im.save(path)


def hold(say: str) -> float:
    """Seconds to show a step: enough to read its narration."""
    return max(3.5, min(10.0, 2.0 + len(say.split()) / 3.2))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def viewer(session_dir: Path, port: int) -> subprocess.Popen:
    proc = subprocess.Popen(["uv", "run", "optomech", "view", "--session", str(session_dir), "--port", str(port)],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"the viewer did not start: {proc.stderr.read().decode()[-500:]}")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return proc
        time.sleep(0.3)
    proc.terminate()
    raise SystemExit(f"the viewer did not open port {port} in 120 s")


def shoot(session_dir: Path, meta: dict, work: Path, port: int) -> list[tuple[str, float]]:
    from playwright.sync_api import sync_playwright

    frames: list[tuple[str, float]] = []
    n = meta["steps"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu"])
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        page.goto(f"http://localhost:{port}/")
        page.wait_for_function("() => { const b = document.querySelector('#epbar');"
                               " return b && getComputedStyle(b).display !== 'none'; }", timeout=120000)
        page.add_style_tag(content="#toggles, #hint, #epbar label { display: none !important; }")
        bench_right = int(page.evaluate("document.querySelector('aside').getBoundingClientRect().left"))
        fitted = False
        for k in range(n + 1):
            page.evaluate(f"window.__viewer.goStep({k})")
            page.wait_for_function("() => getComputedStyle(document.getElementById('busy')).display === 'none'",
                                   timeout=600000)
            page.wait_for_timeout(1500)  # vendor meshes and labels
            if not fitted and page.evaluate("document.querySelectorAll('#tree .tree-i').length") > 0:
                page.keyboard.press("f")  # frame the first bench there is
                page.wait_for_timeout(400)
                fitted = True
            name = f"{k + 1:03d}_step.png"
            page.screenshot(path=str(work / name))
            if k == 0:
                say = (f"The person hands over {meta['scene_file']}." if meta.get("scene_file")
                       else "The request arrives; the bench is empty.")
                tool, ok = "start", True
            else:
                step = json.loads((session_dir / "steps" / f"{k}.json").read_text(encoding="utf-8"))
                say, tool, ok = step.get("say") or "", step["tool"], step["ok"]
            caption(work / name, k, n, tool, ok, say, bench_right)
            frames.append((name, hold(say)))
        page.keyboard.press("1")  # perspective, for a slow orbit of the finished bench
        page.wait_for_timeout(500)
        cx, cy = bench_right // 2, H // 2 - 60
        page.mouse.move(cx, cy)
        page.mouse.down()
        for i in range(FPS_ORBIT * 6):
            page.mouse.move(cx + 6 * (i + 1), cy, steps=1)
            page.wait_for_timeout(30)
            name = f"orbit_{i:03d}.png"
            page.screenshot(path=str(work / name))
            frames.append((name, 1 / FPS_ORBIT))
        page.mouse.up()
        browser.close()
    return frames


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("session", type=Path, help="a session folder written by optomech.view.recording")
    p.add_argument("-o", "--out", type=Path, help="the MP4 to write (default examples/sessions/videos/<session>.mp4)")
    a = p.parse_args(argv)
    session_dir = a.session.resolve()
    meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    out = (a.out or ROOT / "examples" / "sessions" / "videos" / f"{session_dir.name}.mp4").resolve()
    if out.is_relative_to(session_dir):
        raise SystemExit(f"write the video outside the session folder, not to {out}")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not on PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="optomech-video-") as work:
        return _render(session_dir, meta, out, Path(work))


def _render(session_dir: Path, meta: dict, out: Path, work: Path) -> int:
    frames = [("000_title.png", 7.0)]
    card(work / frames[0][0], "OPTOMECH · AN AGENT AT THE BENCH", meta["title"], f"“{meta['instruction']}”",
         f"{meta.get('agent') or ''}  ·  {meta['steps']} tool calls, recorded {meta['started'][:10]}")
    port = free_port()
    proc = viewer(session_dir, port)
    try:
        frames += shoot(session_dir, meta, work, port)
    finally:
        proc.terminate()
        proc.wait(10)
    final = meta.get("final") or "(the agent did not finish)"
    card(work / "zzz_final.png", "THE AGENT'S ANSWER", meta["title"], final,
         "OptoMech: real vendor parts, 3D ray tracing, wave optics, mounts on breadboard holes, all through MCP tools")
    frames.append(("zzz_final.png", max(8.0, min(20.0, len(final.split()) / 3.0))))

    listing = work / "list.txt"
    listing.write_text("".join(f"file '{name}'\nduration {sec:.3f}\n" for name, sec in frames)
                       + f"file '{frames[-1][0]}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-vf", f"fps=30,scale={W}:{H}:flags=lanczos,format=yuv420p", "-c:v", "libx264", "-crf", "20",
                    "-movflags", "+faststart", str(out)], check=True)
    print(json.dumps({"video": str(out), "seconds": round(sum(s for _, s in frames), 1), "steps": meta["steps"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
