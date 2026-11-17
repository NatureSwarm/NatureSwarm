"""The coordinator with district options and a decision at every time step (rescueenv/centre_cadence.py,
centre-local1; registrations/prereg_p-cadence.md).

With one district the prompt is the standard coordinator's byte for byte; with several districts every idle drone's
menu holds only its district's 16 areas and reported sites (plus relay and return), no order sends a drone to another
district's area or site, and the coordinator may decide on every tick."""


from natureswarm.natureenv.common import DecisionEngine  # noqa: E402
from natureswarm.rescueenv import centre_cadence as CC  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402


class Rec(DecisionEngine):
    def __init__(self, pol):
        super().__init__(None, "dry", policy=pol, base_seed=0)
        self.prompts = []

    def run(self, decisions):
        self.prompts += [(d.agent, d.tick, d.system, d.prompt) for d in decisions]
        return super().run(decisions)


def pol(d, rng):
    import re
    out = {}
    for i in re.findall(r"^DRONE (\d+): <option number", d.prompt, flags=re.M):
        out[f"drone{i}"] = rng.randint(1, d.n_options)
    out.setdefault("decision", rng.randint(1, max(1, d.n_options)))
    return out


def run(design, world, n, coord_every=None):
    eng = Rec(pol)
    if design == CC.DESIGN:
        m = CC.make(world, n, eng, 0, coord_every=coord_every or CC.COORD_EVERY)
    else:
        m = RS.make(world, n, design, eng, 0)
    return m.run(), eng


def test_one_district_prompt_is_standard():
    a, ea = run("hierarchy", "complex", 8)
    b, eb = run(CC.DESIGN, "complex", 8, coord_every=2)
    assert [p for p in ea.prompts if p[0] == -1] == [p for p in eb.prompts if p[0] == -1]
    assert a["score"] == b["score"]


def test_one_tick_cadence():
    r, e = run(CC.DESIGN, "simple", 8)
    ticks = sorted({p[1] for p in e.prompts if p[0] == -1})
    assert any(t % 2 for t in ticks)


def test_district_menus_and_no_cross_district_orders():
    r, e = run(CC.DESIGN, "complex", 32)
    sp = r["span"]
    assert all(a[-1] < 0 or a[-2] == a[-1] for a in sp["assign"])
    for _, _, _, p in e.prompts:
        if "Options for the idle drones in district" in p:
            for block in p.split("Options for the idle drones in district ")[1:]:
                name = block.split(" ", 1)[0]
                lines = [x for x in block.split("\n\n")[0].splitlines()[1:] if x[:1].isdigit()]
                areas = [x for x in lines if "Search the " in x]
                assert len(areas) == 16 and all(f"Search the {name} " in x for x in areas)
    assert sp["local_cols"] == CC.LOCAL_ROW and len(sp["local"]) == len(sp["calls"])


