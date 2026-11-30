#!/usr/bin/env python3
"""Fig. 5 of the Nature Machine Intelligence version: panels a and b stacked on the bottom row (c, genomes by
generation; d, what evolution found with 64 drones).

From v32 on, panels a and b are drawn by scripts/nmi_fig5_ab.py (paper_nc/figures/nat_v49_fig5_ab_nmi.pdf, the whole
page). From v28 to v31 they were the top 306 pt of the v27 drawing (paper_nc/figures/nat_v49_fig5_episode_v27_nmi.pdf,
kept for the record). The bottom row is drawn by
  NATURE_FIG_STYLE=nmi python3 scripts/nature_v49_fig5.py --bottom
Both parts are 180 mm wide; tectonic stacks them into one PDF, and pdftoppm draws the PNG at 300 dpi.

Usage: python3 scripts/nmi_fig5_compose.py
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = paper_root()
FIG = fig_out()
TOP = FIG / "nat_v49_fig5_ab_nmi.pdf"
BOTTOM = FIG / "nat_v49_fig5_bottom_nmi.pdf"
OUT = FIG / "nat_v49_fig5_episode_nmi"
KEEP_PT = None             # v32: the whole page of the a and b drawing (v28 to v31: 306 pt of the v27 drawing)


def page_size(pdf):
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    w, h = info.split("Page size:")[1].split("pts")[0].split("x")
    return float(w), float(h)


def main():
    wt, ht = page_size(TOP)
    wb, hb = page_size(BOTTOM)
    assert abs(wt - wb) < 0.5, (wt, wb)
    keep = KEEP_PT or ht
    trim = ht - keep
    height = keep + hb
    tex = (r"\documentclass{article}" "\n"
           rf"\usepackage[paperwidth={wt:.3f}bp,paperheight={height:.3f}bp,margin=0bp]{{geometry}}" "\n"
           r"\usepackage{graphicx}\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\lineskip}{0pt}"
           r"\setlength{\baselineskip}{0pt}" "\n"
           r"\begin{document}" "\n"
           rf"\vbox to {height:.3f}bp{{\hbox{{\includegraphics[trim=0 {trim:.3f}bp 0 0,clip]{{top.pdf}}}}"
           rf"\hbox{{\includegraphics{{bottom.pdf}}}}\vss}}" "\n"
           r"\end{document}" "\n")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        shutil.copy(TOP, t / "top.pdf")
        shutil.copy(BOTTOM, t / "bottom.pdf")
        (t / "fig.tex").write_text(tex)
        subprocess.run(["tectonic", "-X", "compile", "fig.tex"], cwd=t, check=True, capture_output=True)
        shutil.copy(t / "fig.pdf", OUT.with_suffix(".pdf"))
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(OUT.with_suffix(".pdf")), str(OUT)], check=True)
    w, h = page_size(OUT.with_suffix(".pdf"))
    print(f"wrote {OUT}.pdf and .png: {w / 72 * 25.4:.1f} x {h / 72 * 25.4:.1f} mm")


if __name__ == "__main__":
    main()
