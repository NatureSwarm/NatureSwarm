"""Type sizes for the v30 main figures (Figs 2 to 5): at most three sizes of the one sans-serif face per figure, set
after a figure is drawn and before it is saved.

    8 pt bold    panel letters (left as drawn)
    6.5 pt       panel titles and axis labels (any text drawn at 6.2 pt or more)
    5.6 pt       everything else: tick labels, legends, direct labels, notes and numbers in cells

Verbatim prompt and reply excerpts, set in a monospace face so that their highlights line up, keep the size their card
was laid out for. Nothing about the data changes: only the sizes of text objects.

    import nature_typeset as nt
    ...
    nt.harmonize(fig)
    ns.lint(fig); ns.save(fig, name)

It also holds the v30 excerpt card (verbatim prompt and reply lines on a white card, without a header strip) and the
wrapper that turns verbatim pieces into its highlighted lines (flow).
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import matplotlib.text as mtext

import nature_picto as P

LETTER, TITLE, BODY = 8.0, 6.5, 5.6


def is_mono(t):
    return any("mono" in f.lower() for f in t.get_fontfamily())


def harmonize(fig, title=TITLE, body=BODY, split=6.2, keep=()):
    """snap every sans text of fig to title or body size (letters and monospace excerpts kept); keep: texts to
    leave alone. Returns the number of texts changed."""
    for ax in fig.axes:
        ax.tick_params(which="both", labelsize=body)
    keep = {id(t) for t in keep}
    n = 0
    for t in fig.findobj(mtext.Text):
        if id(t) in keep or not t.get_text().strip() or is_mono(t):
            continue
        s = t.get_fontsize()
        if abs(s - LETTER) < 1e-6 and t.get_fontweight() in ("bold", 700):
            continue
        new = title if s >= split - 1e-9 else body
        if abs(new - s) > 1e-9:
            t.set_fontsize(new)
            n += 1
    return n


def flow(segs: list, maxc: int) -> list:
    """lines of at most maxc characters from segments (text, highlight colour or None, bold), wrapped at spaces; a
    highlighted segment keeps its tint across line breaks; returns trace-style runs (text, 'bg:colour' or None, bold)"""
    words = [(w, bg, b) for t, bg, b in segs for w in t.split(" ") if w]
    rows, cur, n = [], [], 0
    for w in words:
        add = len(w[0]) + (1 if cur else 0)
        if cur and n + add > maxc:
            rows.append(cur)
            cur, n, add = [], 0, len(w[0])
        cur.append(w)
        n += add
    if cur:
        rows.append(cur)
    out = []
    for row in rows:
        chunks = []
        for j, (w, bg, b) in enumerate(row):
            if j:
                pb = row[j - 1][1:]
                chunks.append((" ",) + ((bg, b) if pb == (bg, b) else (None, False)))
            chunks.append((w, bg, b))
        runs = []
        for t, bg, b in chunks:
            if runs and runs[-1][1:] == (bg, b):
                runs[-1] = (runs[-1][0] + t, bg, b)
            else:
                runs.append((t, bg, b))
        out.append([(t, ("bg:" + bg) if bg else None, b) for t, bg, b in runs])
    return out


def excerpt_card(cv, x, y, w, lines, size=5.6, lsp=1.3, pad=1.3, foot=None, edge="#C9CED6"):
    """a verbatim excerpt on a white card without a header strip: sans section labels (muted, bold), monospace runs
    with tinted highlights, and an optional sans note under the excerpt. Returns the card's height (mm)."""
    em = size / cv.mm2pt
    lh = em * lsp
    cw = em * P.CHAR_W
    fh = (size / cv.mm2pt * 1.3 * (foot.count("\n") + 1) + 0.8) if foot else 0.0
    h = pad + lh * len(lines) + fh + pad * 0.7
    P.rrect(cv, x, y, w, h, 1.0, fill="white", edge=edge, lw=0.5, z=10)
    for k, ln in enumerate(lines):
        ly = y + pad + lh * (k + 0.5)
        if isinstance(ln, dict):
            P.text(cv, x + pad, ly + lh * 0.06, ln["label"], size, P.MUTED, va="center", bold=True, z=10.3)
            continue
        cx = x + pad
        for t, col, b in ln:
            if col and col.startswith("bg:"):
                P.rect(cv, cx - 0.1, ly - lh * 0.45, cw * len(t) + 0.2, lh * 0.9, fill=col[3:], z=10.15)
                col = None
            cv.text(cx, ly, t, fontsize=size, family=P.MONO, color=col or P.INK, va="center", ha="left",
                    zorder=10.3, fontweight="bold" if b else "normal")
            cx += cw * len(t)
    if foot:
        # check round 1: the note under the excerpt is ours, so it is set in the muted grey of the card's other labels
        # and set off from the verbatim lines by a hairline
        ry = y + h - pad * 0.7 - fh - 0.1
        P.line(cv, [(x + pad, ry), (x + w - pad, ry)], P.RULE, 0.4, z=10.2)
        P.text(cv, x + pad, y + h - pad * 0.7 - fh / 2 + 0.2, foot, size, P.MUTED, va="center", z=10.3, ls=1.25)
    return h
