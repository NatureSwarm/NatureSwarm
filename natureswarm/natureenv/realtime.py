"""[In the paper: simulated call time and the mesh radio (the realistic constraints). Names: docs/name_mapping.md]

Realistic-constraint layer shared by both worlds (pre-registered in registrations/prereg_realistic.md).

The standard missions give every design idealized conditions: communication is free, instantaneous, global and
lossless, and the world waits for every language-model call. This module adds the two constraints that real
distributed systems (drone swarms, robot teams, distributed software agents) cannot avoid, applied identically to
every design:

decision latency   a call occupies simulated time: overhead + prompt tokens / prefill rate + output tokens (thinking
                   included) / decode rate, measured from the call's own token counts and converted to ticks with one
                   fixed conversion (TICK_S seconds per tick) by unbiased stochastic rounding (the expected delay in
                   ticks equals the latency in ticks). An agent waiting for its decision, or for orders, does not act;
                   the world keeps evolving. Calls of different agents overlap; a coordinator is one process that
                   makes one call at a time, and every agent waiting for its orders waits for that call.
communication      a mesh radio (Mesh): messages travel only between nodes within radio range, one hop per tick;
                   each node transmits at most K messages per tick (each transmission is heard by every neighbour) and
                   receives at most K per tick (a random subset when more arrive); each reception is lost with
                   probability LOSS (unicast hops are retried, floods are not). Queues send the newest messages first,
                   keep only the latest version of a message with the same key, and drop messages older than
                   QUEUE_TTL ticks. Agents at a docking point (the base pad) exchange everything by contact.

Every existing mission and design is unchanged; the realistic missions are subclasses in natureenv/realtime.py
(migration) and rescueenv/realtime.py, behind new names.
"""
from __future__ import annotations

import dataclasses
import math
import random
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional

from .common import (Decision, DecisionEngine, compass16, dist, parse_decision, stable_seed)

# ----------------------------------------------------------------------------- the constraint model
TICK_S = 10.0          # simulated seconds per tick (RescueEnv: 3 cells of flight per tick at about 6 m/s with cells of
                       # about 20 m; battery swap 30 s; fire spreading 10-25 m per minute; see the pre-registration)
# measured on our own uncached API calls (median regression of latency on prompt and output tokens over the call
# logs of the robustness and scaling studies): (overhead s, prefill tokens/s, decode tokens/s)
SPEEDS = {
    "gemini-2.5-flash-lite": (0.47, 18300.0, 324.0),
    "gemini-3.1-flash-lite": (0.79, 18300.0, 358.0),
    "or/openai/gpt-oss-20b": (0.53, 18300.0, 113.0),
}
DEFAULT_SPEED = SPEEDS["gemini-2.5-flash-lite"]
EDGE_SPEED = (0.2, 600.0, 30.0)   # sensitivity: an 8-billion-parameter model quantized to 4 bits on an embedded GPU
K = 4                  # messages a node transmits, and receives, per tick (LoRa-class mesh: about 0.19 s of airtime per
                       # 100-byte message at SF7/125 kHz, 10% duty cycle -> about 5 per 10 s)
HOP_TICKS = 1          # ticks per radio hop (airtime, contention window and duty-cycle wait of the relay, rounded up)
LOSS = 0.1             # probability that one reception is lost
RETRIES = 3            # link-layer retries of a unicast hop
QUEUE_TTL = 20         # ticks a message may wait in queues before it is dropped
ORDERS_PER_MSG = 8     # coordinator orders carried by one message
SUPPRESS = 3           # counter-based flooding (Ni et al. 1999): a node does not relay a flood it has heard this often


@dataclass(frozen=True)
class Constraints:
    name: str
    latency: bool = True           # calls occupy simulated time
    network: bool = True           # mesh radio (False = the idealized channels of the standard missions)
    tick_s: float = TICK_S
    speed: tuple = ()              # (overhead, prefill, decode); () = the measured speed of the model (SPEEDS)
    k: int = K
    loss: float = LOSS
    retries: int = RETRIES
    ttl: int = QUEUE_TTL
    radio: float = 0.0             # range in world units (0 = the mission's own radio range)


IDEAL = Constraints("ideal", latency=False, network=False)
REALISTIC = Constraints("realistic")
LATENCY_ONLY = Constraints("latency", latency=True, network=False)            # sensitivity (decomposition)
EDGE = Constraints("edge", speed=EDGE_SPEED)                                   # sensitivity (slow inference)
CONDITIONS = {c.name: c for c in (IDEAL, REALISTIC, LATENCY_ONLY, EDGE)}


def speed_of(c: Constraints, model: str) -> tuple:
    if c.speed:
        return c.speed
    for k, v in SPEEDS.items():
        if model == k or model.endswith(k):
            return v
    return DEFAULT_SPEED


def call_seconds(c: Constraints, model: str, prompt_tokens: int, output_tokens: int) -> float:
    o, pre, dec = speed_of(c, model)
    return o + prompt_tokens / pre + output_tokens / dec


def to_ticks(seconds: float, c: Constraints, *key) -> int:
    """Unbiased stochastic rounding of seconds / tick_s, drawn from a seed that depends only on the key."""
    x = seconds / c.tick_s
    lo = math.floor(x)
    u = random.Random(stable_seed("latency", *key)).random()
    return int(lo + (1 if u < x - lo else 0))


def est_tokens(text: str) -> int:
    """Token estimate for rule-based policies (about four characters per token)."""
    return max(1, len(text) // 4)


class TimedEngine(DecisionEngine):
    """DecisionEngine that keeps each decision's own token counts (d.tokens = (prompt, output with thinking)) and its
    simulated latency in seconds (d.seconds). The calls themselves are exactly those of DecisionEngine, so a realistic
    episode reuses the response cache wherever its prompts equal an idealized episode's."""

    def __init__(self, *a, constraints: Constraints = REALISTIC, **k):
        super().__init__(*a, **k)
        self.c = constraints
        self.timing: list = []        # [tick, agent, prompt tokens, output tokens, seconds]

    def run(self, decisions: list) -> list:
        if not decisions:
            return []

        def one(d: Decision):
            rng = random.Random(stable_seed(self.base_seed, d.agent, d.tick, "parse"))
            if self.policy is not None:
                out = self.policy(d, rng)
                out.setdefault("parsed", True)
                d.out = out
                d.tokens = (est_tokens(d.system + d.prompt), 60)
                return d, None
            seed = stable_seed(self.base_seed, d.agent, d.tick) % (2 ** 31)
            model = self.model_for(d.agent)
            r = self.client.generate(model, d.prompt, d.system, temperature=self.temperature, seed=seed,
                                     max_output_tokens=self.max_output_tokens,
                                     thinking=("low" if "gpt-oss" in model else self.thinking), tag="agent")
            d.out = parse_decision(r.text, d, rng)
            d.raw = r.text
            d.tokens = (int(r.prompt_tokens), int(r.output_tokens + r.thought_tokens))
            return d, r

        with ThreadPoolExecutor(max_workers=min(self.workers, len(decisions))) as ex:
            results = list(ex.map(one, decisions))
        with self._lock:
            for d, r in results:
                self.calls += 1
                if not d.out.get("parsed", True):
                    self.parse_failures += 1
                if d.out.get("fallback"):
                    self.fallback_parses += 1
                d.seconds = call_seconds(self.c, self.model_for(d.agent), *d.tokens)
                self.timing.append([d.tick, d.agent, d.tokens[0], d.tokens[1], round(d.seconds, 3)])
                if r is not None:
                    self.prompt_tokens += r.prompt_tokens
                    self.output_tokens += r.output_tokens + r.thought_tokens
                    self.cost += r.cost_usd
                    self.log.append({"agent": d.agent, "tick": d.tick, "out": {k: v for k, v in d.out.items()},
                                     "text": r.text[-600:]})
        return [d for d, _ in results]


def batch_seconds(decs: list) -> float:
    """Parallel calls overlap: a batch takes as long as its longest call."""
    return max((getattr(d, "seconds", 0.0) for d in decs), default=0.0)


# ----------------------------------------------------------------------------- the mesh radio
@dataclass
class Msg:
    key: tuple                  # identity: a newer version replaces an older one with the same key
    ver: float                  # version (creation tick, or the tick of the observation it carries)
    kind: str                   # "up" (to one node, hop by hop), "flood" (relayed by every node), "local" (one hop)
    payload: object
    origin: int = 0
    dest: Optional[int] = None  # "up": the destination node
    born: int = 0
    hops: int = 0
    tries: int = 0


class Mesh:
    """A multi-hop radio with range, hop delay, per-node bandwidth and loss (see the module docstring).

    step(t, pos, on_recv) moves every queued message one hop; on_recv(node, msg) is called once per node for every
    message delivered to it (an "up" message only at its destination; a flood or local message at every node that
    receives a version newer than the one it holds). contact(group, on_recv) delivers everything held by any node of a
    group of co-located nodes (a docking point) to every other node of the group, without limits."""

    def __init__(self, c: Constraints, seed: int, name: str, radio: float):
        self.c, self.seed, self.name, self.radio = c, seed, name, radio
        self.queue: dict = defaultdict(dict)        # node -> {key: Msg} waiting to be sent
        self.held: dict = defaultdict(dict)         # node -> {key: Msg} latest flood/local version it has
        self.dup: dict = defaultdict(dict)          # node -> {key: (version, times heard)} of floods
        self.stats = Counter()
        self._order = 0

    def post(self, node: int, msg: Msg, t: int):
        """Queue a message at a node (its origin or a relay); the node holds it from now on."""
        msg.born = msg.born if msg.hops else t
        if msg.kind in ("flood", "local"):
            h = self.held[node].get(msg.key)
            if h is not None and h.ver >= msg.ver:
                return
            self.held[node][msg.key] = msg
        q = self.queue[node]
        old = q.get(msg.key)
        if old is None or msg.ver >= old.ver:
            q[msg.key] = msg
            self.stats["posted"] += int(msg.hops == 0)

    def _neighbours(self, pos: dict) -> dict:
        nodes = sorted(pos)
        nb = {n: [] for n in nodes}
        r2 = self.radio ** 2
        for i, a in enumerate(nodes):
            pa = pos[a]
            for b in nodes[i + 1:]:
                pb = pos[b]
                if (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 <= r2:
                    nb[a].append(b)
                    nb[b].append(a)
        return nb

    @staticmethod
    def hops_to(nb: dict, dest: int) -> dict:
        if dest not in nb:
            return {}
        d = {dest: 0}
        dq = deque([dest])
        while dq:
            x = dq.popleft()
            for y in nb[x]:
                if y not in d:
                    d[y] = d[x] + 1
                    dq.append(y)
        return d

    def step(self, t: int, pos: dict, on_recv: Callable):
        c = self.c
        nb = self._neighbours(pos)
        self.nb = nb
        dists = {}
        sends = []                                  # (sender, msg, receivers)
        for n in sorted(self.queue):
            q = self.queue[n]
            if n not in pos:                        # a lost agent's queue goes with it
                q.clear()
                continue
            for key in [k for k, m in q.items() if t - m.born > c.ttl]:
                del q[key]
                self.stats["expired"] += 1
            if not q:
                continue
            ranked = sorted(q.values(), key=lambda m: (-m.ver, -m.born, str(m.key)))
            sent = 0
            for m in ranked:
                if sent >= c.k:
                    break
                if m.kind == "flood" and m.hops > 0:
                    h = self.dup[n].get(m.key)
                    if h is not None and h[0] == m.ver and h[1] >= SUPPRESS:
                        del q[m.key]                # enough neighbours have relayed it already
                        self.stats["suppressed"] += 1
                        continue
                if m.kind == "up":
                    if m.dest not in dists:
                        dists[m.dest] = self.hops_to(nb, m.dest)
                    dd = dists[m.dest]
                    here = dd.get(n)
                    if here is None or here == 0:
                        continue                    # no route now: the message waits (store and forward)
                    nxt = min((y for y in nb[n] if dd.get(y, 10 ** 9) < here), key=lambda y: (dd[y], y), default=None)
                    if nxt is None:
                        continue
                    sends.append((n, m, [nxt]))
                else:
                    sends.append((n, m, list(nb[n])))
                    del q[m.key]                    # a flood or local message is transmitted once by each node
                sent += 1
            self.stats["transmissions"] += sent
        incoming = defaultdict(list)
        for i, (n, m, rs) in enumerate(sends):
            for r in rs:
                incoming[r].append(i)
        got = defaultdict(set)                      # transmission index -> receivers that got it
        for r, lst in incoming.items():
            if len(lst) > c.k:
                rng = random.Random(stable_seed(self.seed, self.name, t, r, "rx"))
                keep = set(rng.sample(lst, c.k))
                self.stats["rx_dropped"] += len(lst) - c.k
            else:
                keep = set(lst)
            for i in keep:
                if c.loss > 0 and random.Random(stable_seed(self.seed, self.name, t, r, i, "loss")).random() < c.loss:
                    self.stats["lost"] += 1
                    continue
                got[i].add(r)
        for i, (n, m, rs) in enumerate(sends):
            if m.kind == "up":
                r = rs[0]
                if r in got[i]:
                    self.queue[n].pop(m.key, None)
                    fwd = dataclasses.replace(m, hops=m.hops + 1, tries=0)
                    if r == m.dest:
                        self.stats["delivered_up"] += 1
                        on_recv(r, fwd)
                    else:
                        self.post(r, fwd, t)
                else:
                    m.tries += 1
                    if m.tries > c.retries:
                        self.queue[n].pop(m.key, None)
                        self.stats["dropped_up"] += 1
                continue
            for r in sorted(got[i]):
                fwd = dataclasses.replace(m, hops=m.hops + 1)
                if m.kind == "flood":
                    dv = self.dup[r].get(m.key)
                    if dv is not None and dv[0] == m.ver:
                        self.dup[r][m.key] = (m.ver, dv[1] + 1)
                    elif dv is None or dv[0] < m.ver:
                        self.dup[r][m.key] = (m.ver, 1)
                h = self.held[r].get(m.key)
                if h is not None and h.ver >= m.ver:
                    continue
                self.stats["delivered_" + m.kind] += 1
                if m.kind == "flood":
                    self.post(r, fwd, t)            # held, and queued for relaying
                else:
                    self.held[r][m.key] = fwd
                on_recv(r, fwd)

    def contact(self, group: list, on_recv: Callable, t: int):
        """Co-located nodes (a docking point) exchange everything they hold or queue, without limits."""
        if len(group) < 2:
            return
        members = set(group)
        for n in group:                             # "up" messages to a member are delivered at once
            q = self.queue.get(n, {})
            for key in [k for k, m in q.items() if m.kind == "up" and m.dest in members and m.dest != n]:
                m = q.pop(key)
                self.stats["delivered_contact"] += 1
                on_recv(m.dest, dataclasses.replace(m, hops=m.hops + 1))
        best = {}
        for n in group:
            for key, m in self.held.get(n, {}).items():
                if m.kind == "flood" and (key not in best or m.ver > best[key].ver):
                    best[key] = m
        for n in group:
            for key, m in best.items():
                h = self.held[n].get(key)
                if h is None or h.ver < m.ver:
                    self.post(n, dataclasses.replace(m, hops=m.hops + 1), t)
                    self.stats["delivered_contact"] += 1
                    on_recv(n, m)


# ============================================================================= NatureEnv: migration
MIGRATE_RADIO = 20.0   # radio range in migration (world units; the distance within which ant marks are sensed)
NE_DESIGNS = ["solitary", "bee", "ant", "flock", "hierarchy-wide", "hierarchy2", "board", "roost-v3", "broadcast"]
# realistic NatureEnv missions: (scaling mission label, number of agents)
NE_MISSIONS = {"rt-migrate-f10-50": ("migrate-f10-hawks", 50)}


class _RealMigrate:
    """The constraint layer for MigrateMission and its subclasses (MigrateH2, RoostMigrate).

    Every bird is a node of the mesh radio (range MIGRATE_RADIO); the coordinator of the hierarchies is one more node
    that flies at the centre of the flock. What a bird learns of the others comes only from messages it received:
    neighbour beacons (flock, every tick, one hop), calls (bee, one hop, sent with each decision), reports (board and
    roost: flooded; hierarchies: sent to the coordinator) sent at the end of the tick before each decision, broadcast
    messages (flooded) and the coordinator's heading (flooded). A bird keeps its previous heading until its own decision
    or the coordinator's heading reaches it. Ant marks are sensed on the route, as in the standard mission."""

    def _rt_init(self, c: Constraints):
        self.c = c
        name = f"{self.cfg.name}/{self.org.name}"
        self.mesh = Mesh(c, self.seed, name, c.radio or MIGRATE_RADIO) if c.network else None
        self.pending = []                 # (tick due, bird id, decision) of decisions not yet in force
        self.lead_due = []                # (tick due, heading) of coordinator headings not yet sent
        self.coord_free = 0
        self.view = {b.aid: {} for b in self.birds}      # board, roost: origin -> latest report received
        self.lview = {}                                  # coordinator: origin -> latest report received
        self.beacons = {b.aid: {} for b in self.birds}   # flock: origin -> (tick received, beacon)
        self.calls = {b.aid: [] for b in self.birds}     # bee: (tick received, heading, strength, origin)
        self.inbox = {b.aid: [] for b in self.birds}     # broadcast: (tick received, origin, text)
        self.lead_ver = {b.aid: -1 for b in self.birds}
        self._adv_buf, self._msg_buf = [], []
        self.first_move = {}
        self.rt = {"wait_ticks": 0, "active_ticks": 0, "decisions_delayed": 0, "think_ticks": 0, "coord_ticks": 0,
                   "coord_calls_skipped": 0, "lead_received": 0, "reports_at_coord": 0, "report_age": 0}
        self._now = 0
        self._seq = 0

    @property
    def ideal(self) -> bool:
        return not self.c.latency and not self.c.network

    def hier(self) -> bool:
        return self.org.kind == "hierarchy"

    # ---------------------------------------------------------------- proxies: other birds as one bird knows them
    def snapshot(self, b, t: int) -> dict:
        e = (t + 1) // self.cfg.epoch
        cue = self.cue(b, e)
        return {"aid": b.aid, "pos": b.pos, "heading": b.heading, "informed": b.informed, "confidence": b.confidence,
                "cue": b.last_cue, "cue_text": cue, "tick": t + 1,
                "report": f"- bird {b.aid} (report from time {t + 1}): {self.where(b)} {cue} {self.danger(b).strip()}".rstrip()}

    def proxy(self, s: dict):
        from .migrate import Bird
        p = Bird(s["aid"], s["pos"], 0.0, s["informed"], heading=s["heading"], confidence=s["confidence"])
        p.proxy, p.snap_cue, p.snap_cue_text, p.snap_report = True, s["cue"], s["cue_text"], s["report"]
        return p

    def cue(self, b, epoch):
        if getattr(b, "proxy", False):
            b.last_cue = b.snap_cue
            return b.snap_cue_text
        return super().cue(b, epoch)

    def report(self, b, epoch):
        if getattr(b, "proxy", False):
            return b.snap_report
        return super().report(b, epoch)

    def channel_text(self, b, epoch):
        if self.mesh is None:
            return super().channel_text(b, epoch)
        kind, t = self.org.kind, self._now
        saved = (self.birds, self.adverts, self.messages)
        try:
            if kind in ("board", "roost"):
                self.birds = [b] + [self.proxy(s) for oa, s in sorted(self.view[b.aid].items()) if oa != b.aid]
            elif kind == "flock":
                self.birds = [b] + [self.proxy(s) for oa, (tr, s) in sorted(self.beacons[b.aid].items())
                                    if oa != b.aid and t - tr <= 2]
            elif kind == "bee":
                self.adverts = [(h, s, o) for tr, h, s, o in self.calls[b.aid] if t - tr < self.cfg.epoch and o != b.aid]
            elif kind == "broadcast":
                self.messages = [(o, txt) for tr, o, txt in self.inbox[b.aid] if t - tr < self.cfg.epoch and o != b.aid]
            return super().channel_text(b, epoch)
        finally:
            self.birds, self.adverts, self.messages = saved

    # ---------------------------------------------------------------- radio
    def node_pos(self) -> dict:
        act = self.active()
        pos = {b.aid: b.pos for b in act}
        if self.hier() and act:
            pos[-1] = (sum(b.pos[0] for b in act) / len(act), sum(b.pos[1] for b in act) / len(act))
        return pos

    def on_recv(self, node: int, m: Msg):
        kind = m.key[0]
        if node == -1:
            if kind == "rep":
                s = m.payload
                self.rt["reports_at_coord"] += 1
                self.rt["report_age"] += self._now - s["tick"]
                if s["aid"] not in self.lview or self.lview[s["aid"]]["tick"] < s["tick"]:
                    self.lview[s["aid"]] = s
            return
        b = self.birds[node]
        if kind == "rep":
            s = m.payload
            cur = self.view[node].get(s["aid"])
            if cur is None or cur["tick"] < s["tick"]:
                self.view[node][s["aid"]] = s
        elif kind == "lead":
            if m.ver > self.lead_ver[node] and b.alive and b.arrived < 0:
                self.lead_ver[node] = m.ver
                b.heading = m.payload
                self.rt["lead_received"] += 1
        elif kind == "beacon":
            self.beacons[node][m.payload["aid"]] = (self._now, m.payload)
        elif kind == "call":
            h, s = m.payload
            self.calls[node].append((self._now, h, s, m.origin))
        elif kind == "msg":
            self.inbox[node].append((self._now, m.origin, m.payload))

    def publish(self, t: int):
        """End of tick t: beacons every tick (flock); reports in the tick before each decision epoch."""
        kind = self.org.kind
        before_epoch = t == -1 or (t + 1) % self.cfg.epoch == 0
        for b in self.active():
            if kind == "flock":
                s = {"aid": b.aid, "pos": b.pos, "heading": b.heading, "informed": False, "confidence": b.confidence,
                     "cue": None, "cue_text": "", "report": "", "tick": t + 1}
                self.mesh.post(b.aid, Msg(("beacon", b.aid), t, "local", s, origin=b.aid), t)
            elif before_epoch and kind in ("board", "roost"):
                self.mesh.post(b.aid, Msg(("rep", b.aid), t + 1, "flood", self.snapshot(b, t), origin=b.aid), t)
            elif before_epoch and self.hier():
                self.mesh.post(b.aid, Msg(("rep", b.aid), t + 1, "up", self.snapshot(b, t), origin=b.aid, dest=-1), t)

    # ---------------------------------------------------------------- decisions
    def decide(self, epoch: int, tick: int):
        if self.ideal:
            return super().decide(epoch, tick)
        act = self.active()
        if not act:
            return
        if self.mesh is None:                       # idealized channels: the calls and messages of the last epoch
            self.adverts, self._adv_buf = (self._adv_buf, []) if self.org.bee_channel else (self.adverts, [])
            self.messages, self._msg_buf = (self._msg_buf, []) if self.org.kind == "broadcast" else (self.messages, [])
        if self.hier():
            return self.lead_deferred(act, epoch, tick)
        from .common import COMPASS16 as C16, bearing as _bearing, FORMAT_RULES as FR
        self._shown = {}
        self._heard = {}
        decs = []
        for b in act:
            where, cue, danger = self.where(b), self.cue(b, epoch), self.danger(b)
            chan = self.channel_text(b, epoch)
            fields, ask = ["DECISION"], ""
            if self.org.kind in ("bee", "ant") and self.org.graded:
                fields.insert(0, "SIGNAL")
                ask = ("SIGNAL: <0-10, how strongly you call the others to your heading>\n" if self.org.kind == "bee"
                       else "SIGNAL: <0-10, how strongly you mark your heading here>\n")
            if self.org.kind == "flock" and self.org.shows_reports:
                fields.insert(0, "CONFIDENCE")
                ask += "CONFIDENCE: <0-10, how sure you are that your chosen heading leads to the wintering grounds>\n"
            want = self.org.kind == "broadcast"
            if want:
                ask += "MESSAGE: <one short sentence for the group>\n"
            body = (f"Time {tick} of {self.cfg.ticks}. {where}\n{cue}\n{danger}"
                    f"{chan}Choose your heading for the next stretch.\nOptions:\n"
                    + "\n".join(f"{i + 1}. Fly {h}" for i, h in enumerate(C16)) + "\n17. Hold position\n\n"
                    + f"{FR}\n{ask}DECISION: <option number>")
            decs.append(Decision(b.aid, tick, self.system(), body, 17, tuple(fields), want_message=want, default=17))
        social = {b.aid: self.social_heading(b) for b in act}
        self.engine.run(decs)
        for b, d in zip(act, decs):
            k = d.out["decision"]
            true = _bearing(self.goal[0] - b.pos[0], self.goal[1] - b.pos[1])
            self.choices.append((epoch, b.aid, round(true, 1), None if b.last_cue is None else round(b.last_cue, 1),
                                 social[b.aid], None if k == 17 else (k - 1) * 22.5, int(b.informed)))
            D = to_ticks(getattr(d, "seconds", 0.0), self.c, self.seed, self.cfg.name, self.org.name, b.aid, tick) \
                if self.c.latency else 0
            if D <= 0:
                self.apply_bird(b, d, tick)
            else:
                self.pending.append((tick + D, b.aid, d))
                self.rt["decisions_delayed"] += 1
                self.rt["think_ticks"] += D

    def apply_bird(self, b, d, tick: int):
        """A bird's decision takes effect (MigrateMission.decide, after the call): heading, call, mark, message."""
        if not (b.alive and b.arrived < 0):
            return
        k = d.out["decision"]
        b.heading = -1.0 if k == 17 else (k - 1) * 22.5
        if "CONFIDENCE" in d.fields:
            c = d.out.get("confidence")
            b.confidence = 5.0 if c is None else c
        s = d.out.get("signal")
        if b.heading >= 0 and self.org.bee_channel:
            s = 5.0 if (s is None or not self.org.graded) else s
            key = compass16(b.heading)
            rep = b.signal_repeats.get(key, 0)
            s *= (1 - self.org.attrition) ** rep
            b.signal_repeats[key] = rep + 1
            if s >= 1:
                if self.mesh is None:
                    self._adv_buf.append((b.heading, s, b.aid))
                else:
                    self._seq += 1
                    self.mesh.post(b.aid, Msg(("call", b.aid, self._seq), tick, "local", (b.heading, s), origin=b.aid), tick)
        if b.heading >= 0 and self.org.ant_channel:
            s = d.out.get("signal" if self.org.kind == "ant" else "mark")
            s = 5.0 if (s is None or not self.org.graded) else s
            self.marks.append((b.pos, b.heading, s / 10.0))
        if self.org.kind == "broadcast":
            text = (d.out.get("message") or "")[:160] + (f" (flying {compass16(b.heading)})" if b.heading >= 0 else "")
            if self.mesh is None:
                self._msg_buf.append((b.aid, text))
            else:
                self._seq += 1
                self.mesh.post(b.aid, Msg(("msg", b.aid, self._seq), tick, "flood", text, origin=b.aid), tick)

    def lead_deferred(self, act: list, epoch: int, tick: int):
        """The coordinator decides on what it knows; its heading is sent after its latency (one call at a time)."""
        if tick < self.coord_free:
            self.rt["coord_calls_skipped"] += 1
            return
        if self.mesh is None:
            heard = [self.proxy(self.snapshot_now(b, epoch)) for b in act]
        else:
            heard = [self.proxy(s) for _, s in sorted(self.lview.items())]
        if not heard:
            return
        i0 = len(self.engine.timing)
        super().lead(heard, epoch, tick)
        rows = self.engine.timing[i0:]
        if self.c.latency:
            groups = [r[4] for r in rows if r[1] <= -2]
            top = [r[4] for r in rows if r[1] == -1]
            D = (to_ticks(max(groups), self.c, self.seed, self.cfg.name, self.org.name, -2, tick) if groups else 0) + \
                (to_ticks(max(top), self.c, self.seed, self.cfg.name, self.org.name, -1, tick) if top else 0)
        else:
            D = 0
        self.coord_free = tick + max(1, D)
        self.rt["coord_ticks"] += D
        self.lead_due.append((tick + D, heard[0].heading))
        self.apply_due(tick)

    def snapshot_now(self, b, epoch: int) -> dict:
        cue = self.cue(b, epoch)
        return {"aid": b.aid, "pos": b.pos, "heading": b.heading, "informed": b.informed, "confidence": b.confidence,
                "cue": b.last_cue, "cue_text": cue, "tick": self._now,
                "report": f"- bird {b.aid}: {self.where(b)} {cue} {self.danger(b).strip()}"}

    def apply_due(self, tick: int):
        due = [x for x in self.pending if x[0] <= tick]
        self.pending = [x for x in self.pending if x[0] > tick]
        for _, aid, d in due:
            self.apply_bird(self.birds[aid], d, tick)
        due = [x for x in self.lead_due if x[0] <= tick]
        self.lead_due = [x for x in self.lead_due if x[0] > tick]
        for _, h in due:
            if self.mesh is None:
                self._seq += 1
                for b in self.active():
                    b.heading = h
                    self.lead_ver[b.aid] = self._seq
            else:
                self._seq += 1
                self.mesh.post(-1, Msg(("lead",), self._seq, "flood", h, origin=-1), tick)

    # ---------------------------------------------------------------- episode
    def run(self) -> dict:
        """MigrateMission.run with the radio step, deferred decisions and the waiting measures added (without
        constraints it is exactly MigrateMission.run)."""
        arrived_curve, nn = [], []
        for tick in range(self.cfg.ticks):
            self._now = tick
            if self.mesh is not None:
                if tick == 0:
                    self.publish(-1)
                self.mesh.step(tick, self.node_pos(), self.on_recv)
            if tick % self.cfg.epoch == 0:
                self.decide(tick // self.cfg.epoch, tick)
                if self.org.ant_channel:
                    self.marks = [(p, h, s * (1 - self.org.evaporation)) for p, h, s in self.marks
                                  if s * (1 - self.org.evaporation) >= 0.05]
            self.apply_due(tick)
            pend = {aid for _, aid, _ in self.pending}
            for b in self.active():               # waiting: holding position until a decision or heading reaches it
                self.rt["active_ticks"] += 1
                if b.heading >= 0:
                    self.first_move.setdefault(b.aid, tick)
                elif b.aid in pend or (self.hier() and not self.ideal and self.lead_ver.get(b.aid, -1) < 0):
                    self.rt["wait_ticks"] += 1
            self.move(tick)
            arrived_curve.append(sum(1 for b in self.birds if b.arrived >= 0) / len(self.birds))
            act = [b for b in self.birds if b.alive and b.arrived < 0]
            if len(act) >= 2:
                nn.append(sum(min(dist(b.pos, o.pos) for o in act if o is not b) for b in act) / len(act))
            self.trace.append({"tick": tick, "pos": [(round(b.pos[0], 1), round(b.pos[1], 1), int(b.alive),
                                                      int(b.arrived >= 0)) for b in self.birds]})
            if self.mesh is not None:
                self.publish(tick)
            if not self.active():
                break
        while len(arrived_curve) < self.cfg.ticks:
            arrived_curve.append(arrived_curve[-1])
        arr = [b for b in self.birds if b.arrived >= 0]
        res = {"score": len(arr) / len(self.birds), "arrived": len(arr), "lost": sum(1 for b in self.birds if not b.alive),
               "mean_arrival": (sum(b.arrived for b in arr) / len(arr)) if arr else None,
               "auc": sum(arrived_curve) / len(arrived_curve), "cohesion": (sum(nn) / len(nn)) if nn else None,
               "heading_error": self.heading_error(), "goal_bearing": self.goal_bearing, "choices": self.choices,
               "trace": self.trace[:: max(1, self.cfg.epoch)]}
        if hasattr(self, "h2_log"):
            res["h2_log"] = [[e, recs, h] for e, recs, h in self.h2_log]
        fm = [self.first_move.get(b.aid, self.cfg.ticks) for b in self.birds]
        res["realtime"] = {"constraints": self.c.name, "first_action": sum(fm) / len(fm),
                           "wait_share": self.rt["wait_ticks"] / max(1, self.rt["active_ticks"]), **self.rt,
                           "mesh": dict(self.mesh.stats) if self.mesh is not None else None}
        if self.org.stop > 0:
            res["stop_signals"] = [list(x) for x in self.stops]
        if self.org.perbird:
            res["missing_orders"] = self.missing_orders
        return res


def make_migrate(mission: str, org_name: str, engine, seed: int, constraints: Constraints = None):
    """A realistic-constraint migration mission (NE_MISSIONS) with one of NE_DESIGNS. With constraints IDEAL (or None)
    the mission is the standard class itself (natureenv.scaling.make, natureenv.roost.make)."""
    from . import roost, scaling
    from .migrate import MigrateMission
    label, n = NE_MISSIONS[mission]
    constraints = constraints or IDEAL
    if org_name in roost.VERSIONS:
        cls = type("RealRoostMigrate", (_RealMigrate, roost.RoostMigrate), {})
        base = roost.make(label, org_name, engine, seed, n_agents=n)
        m = cls(base.cfg, base.org, engine, seed, base.spec)
    else:
        org = scaling.SCALING_ORGS[org_name]
        parent = scaling.MigrateH2 if org_name == "hierarchy2" else MigrateMission
        cls = type("Real" + parent.__name__, (_RealMigrate, parent), {})
        base = scaling.make(label, org, engine, seed, n)
        m = cls(base.cfg, org, engine, seed)
    m._rt_init(constraints)
    return m
