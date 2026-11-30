"""Export a trace as a GIF, an MP4 or a PNG still (``natureswarm render``).

    natureswarm render trace.json -o episode.gif
    natureswarm render coordinator.json natureswarm.json -o pair.mp4 --titles "coordinator|NatureSwarm, neighbour sharing"
    natureswarm render trace.json -o still.png --at 0.5

The frames are drawn by the player of the viewer in a headless Chromium (``viewer/tools/render.js``), so a rendered
file shows what the viewer shows. This is an optional tool: it needs Node.js with the package ``playwright`` (and its
Chromium), and ffmpeg for GIF and MP4. Without them the command says what is missing; the viewer itself
(``natureswarm view``) needs only a browser.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

INSTALL = ("natureswarm render is an optional tool. It needs:\n"
           "  Node.js             https://nodejs.org\n"
           "  the playwright package with Chromium    npm install playwright && npx playwright install chromium\n"
           "  ffmpeg (for GIF and MP4)                https://ffmpeg.org\n"
           "The viewer itself needs none of them: natureswarm view TRACE.json")


def missing(need_ffmpeg: bool, tools_dir: Path) -> list:
    """Names of the tools that are not installed."""
    out = []
    if not shutil.which("node"):
        return ["Node.js"] + (["ffmpeg"] if need_ffmpeg and not shutil.which("ffmpeg") else [])
    probe = subprocess.run(["node", "-e", "require.resolve('playwright')"], cwd=tools_dir, capture_output=True)
    if probe.returncode:
        out.append("the Node package playwright")
    if need_ffmpeg and not shutil.which("ffmpeg"):
        out.append("ffmpeg")
    return out


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("traces", nargs="+", help="one trace, or two or three traces of the same world for side by side")
    ap.add_argument("-o", "--out", required=True, help="output file: .gif, .mp4 or .png")
    ap.add_argument("--titles", default="", help='panel titles separated by "|", for example "coordinator|NatureSwarm"')
    ap.add_argument("--width", type=int, default=720, help="width of the output in pixels (default 720)")
    ap.add_argument("--fps", type=int, default=12, help="frames per second (default 12)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (2 halves the length; default 1)")
    ap.add_argument("--at", type=float, default=0.6, help=".png only: the moment shown, as a fraction of the episode")
    ap.add_argument("--viewer-dir", default="", help="folder that holds the viewer (default: next to the package)")


def run(a) -> int:
    from ..cli import viewer_dir
    kind = Path(a.out).suffix.lower().lstrip(".")
    if kind not in ("gif", "mp4", "png"):
        print("natureswarm render: the output file must end in .gif, .mp4 or .png")
        return 2
    if len(a.traces) > 3:
        print("natureswarm render: give one trace, or two or three to show side by side")
        return 2
    for t in a.traces:
        if not Path(t).is_file():
            print(f"natureswarm render: no such trace: {t}")
            return 2
    try:
        tools = viewer_dir(a.viewer_dir) / "tools"
    except FileNotFoundError as e:
        print(f"natureswarm render: {e}")
        return 2
    lacking = missing(kind != "png", tools)
    if lacking:
        print(f"natureswarm render: not installed: {', '.join(lacking)}.\n{INSTALL}")
        return 3
    cmd = ["node", str(tools / "render.js"), "--traces", ",".join(str(Path(t).resolve()) for t in a.traces),
           f"--{kind}", str(Path(a.out).resolve()), "--width", str(a.width), "--fps", str(a.fps),
           "--speed", str(a.speed), "--at", str(a.at)]
    if a.titles:
        cmd += ["--titles", a.titles]
    return subprocess.run(cmd, cwd=tools).returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="natureswarm render", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
