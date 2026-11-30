"""Where the paper scripts find the stored results and where the figure scripts write.

The scripts in runners/, analysis/ and figures/ were written in the research repository, where they read
``ROOT / "experiments/..."``, ``ROOT / "paper_nc/..."`` and ``ROOT / "paper_nmi/..."`` with ROOT the repository
root. Here ROOT is paper_root(): the folder that holds the deposited results in that same layout.

paper_root()    $NATURESWARM_PAPER_ROOT if set, else the folder data/ next to this file
package_root()  the checkout of the NatureSwarm package (the folder that holds natureswarm/ and paper/)
enter()         change into the data root, if it exists: the research scripts ran from the repository root and some
                read or write paths relative to the working directory (``experiments/...``), so every script here
                starts in the data root; relative paths given to a runner (``--out experiments/...``) are therefore
                taken from the data root, as in the scripts' own usage lines
fig_out(dir)    the folder figure scripts write to: dir if given, else the --outdir of the command line, else
                $NATURESWARM_FIG_OUT, else paper/out. A relative path is taken from the working directory at start
                (the scripts change into the data root). A folder inside the data root is refused, so figures never
                overwrite the deposit; the folder is created.

Written by scripts/release_paper_scripts.py of the research repository.
"""
import os
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
_START = Path.cwd()


def _abs(p) -> Path:
    p = Path(p).expanduser()
    return (p if p.is_absolute() else _START / p).resolve()


def paper_root() -> Path:
    v = os.environ.get("NATURESWARM_PAPER_ROOT")
    return _abs(v) if v else PAPER / "data"


def package_root() -> Path:
    return PAPER.parent


def enter() -> None:
    if paper_root().is_dir():
        os.chdir(paper_root())


def _inside(p: Path, d: Path) -> bool:
    return p == d or d in p.parents


def _argv_outdir():
    """the --outdir of the command line, so that modules which fix their output folder on import follow it"""
    for i, x in enumerate(sys.argv):
        if x == "--outdir" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if x.startswith("--outdir="):
            return x.split("=", 1)[1]
    return None


def fig_out(outdir=None) -> Path:
    v = outdir or _argv_outdir() or os.environ.get("NATURESWARM_FIG_OUT")
    p = _abs(v) if v else PAPER / "out"
    root = paper_root().resolve()
    # inside the data root is refused, except inside paper/ when the package checkout itself sits in the data root
    # (as in the research repository); paper/data is the default data root and is refused too
    if _inside(p, root) and not (_inside(PAPER, root) and _inside(p, PAPER) and not _inside(p, PAPER / "data")):
        raise SystemExit(f"figure output {p} is inside the data root {root}: choose another --outdir or "
                         "NATURESWARM_FIG_OUT")
    p.mkdir(parents=True, exist_ok=True)
    return p
