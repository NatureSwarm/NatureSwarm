"""Message board for every county (round 39; a reviewer asked for a comparison in which all agents communicate through
one message board with no central organizer). Plan: registrations/plan_r39_message_board.md.

board-all  each county that decides (the activity rule of the registered `board` design in designs.py, so that the two
           boards make the same calls) reads every post on the region's message board: yesterday's report and short
           message of every county that decided yesterday. It moves its teams and raises or lifts its alert as the
           other county designs do, and posts its own report and a message. Nothing else is shared: no calls to
           partners, no response thresholds, no shared map of tests, no fading beyond one day.
"""
from __future__ import annotations

import re

from . import designs as G

MSG = re.compile(r"MESSAGE\s*:?\s*(.+)", flags=re.I)


class GlobalBoard(G._County):
    name = "board-all"

    def __init__(self, calls):
        super().__init__(calls)
        self.posts = {}                 # county -> (day, report, message)
        self.log = []                   # (day, posts read, counties deciding)

    def decide(self, task, t):
        views = G._views(task)
        posts = sorted(((c, p) for c, p in self.posts.items() if p[0] == t - 1), key=lambda cp: cp[0])
        if posts:
            board = [f"Message board (yesterday's posts of the {len(posts)} counties that decided; every county reads "
                     f"the same board):"]
            board += [f"- {G._cname(c)} ({task.region.pop[c]:,.0f} people): {rep}. Message: {msg}" for c, (_, rep, msg) in posts]
        else:
            board = ["Message board: no posts from yesterday."]
        jobs = []
        for c in range(task.n):
            v = views[c]
            near_var = any(views[p]["var7"] or views[p]["seq_confirmed"] for p in v["partners"])
            if not self.active(task, v, c, near_var):
                continue
            lines = self.own_block(task, v, t) + board
            ask = (self.instructions(v).replace("Reply with these lines:\n", "Reply with these lines:\n", 1)
                   + "\nThen one more line: MESSAGE: <one short sentence for the message board, which every county reads>")
            jobs.append((c, "\n".join(lines) + "\n\n" + ask))
        self.log.append((t, len(posts), len(jobs)))
        return self._ask_and_post(task, t, jobs, views)

    def _ask_and_post(self, task, t, jobs_info, views):
        jobs = [(t, c, G.SYSTEM_COUNTY.format(me=G._cname(c), n=task.n, days=task.days), u, 300) for c, u in jobs_info]
        replies = self.calls.run(jobs)
        moves, raise_, lift = {}, [], []
        for (c, _), text in zip(jobs_info, replies):
            v_teams = [m for m in range(task.n_teams) if task.team_loc[m] == c]
            mv, act = G._parse_county(text, set(v_teams), set(int(x) for x in task.region.partners[c]))
            moves.update(mv)
            if act == "RAISE":
                raise_.append(c)
            elif act == "LIFT":
                lift.append(c)
            m = MSG.findall(text or "")
            msg = m[-1].strip().strip('"')[:160] if m else ""
            self.posts[c] = (t, G._fmt_view(views[c]), msg or "(no text)")
        return moves, raise_, lift
