"""Command line of the package: ``natureswarm <command>`` (or ``python -m natureswarm <command>``).

    natureswarm designs [--modules]             every design under its paper name; NatureSwarm's modules
    natureswarm missions                        the missions and worlds of the three test beds
    natureswarm run rescue --design natureswarm --mission rescue-basefail --seed 3
    natureswarm run rescue --design natureswarm-neighbour-fade10 --world simple --drones 32 --without searched-cells
    natureswarm run natureenv --mission nest-k7-static --design bee --trace bees.json
    natureswarm run text --design neighbour-exchange --agents 8
    natureswarm experiments                     the experiments of the paper (a to k)
    natureswarm experiment rescue-scaling --smoke
    natureswarm report results/rescue-scaling-smoke --compare natureswarm-neighbour coordinator
    natureswarm record bees --seed 0 --agents 24 -o bees.json
    natureswarm view [trace.json [trace2.json]]
    natureswarm render trace.json -o episode.gif
    natureswarm prompts --env rescue --design coordinator --drones 8 --seed 0
                                                the exact prompts an agent receives (no model call)
    natureswarm prompts --list                  the test beds and designs whose prompts it prints

Every command runs without a key when the model is "classic" (the default): agents are then played by model-free
policies. Give --model (or --models) to use a language model; keys are read from the environment or from ``.env``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


# ----------------------------------------------------------------------------- designs, missions, experiments
def cmd_designs(a) -> int:
    from . import designs
    beds = [("natureenv", "NatureEnv"), ("mission", "RescueEnv, 8 drones"), ("districts", "RescueEnv, districts"), ("text", "text task")]
    if a.modules:
        print_modules()
        return 0
    if a.json:
        print(json.dumps([vars(d) for d in designs.DESIGNS.values()], indent=1))
        return 0
    print("Designs (paper name; in brackets the code name in each test bed where the design runs)\n")
    for d in designs.DESIGNS.values():
        where = "; ".join(f"{lab}: {getattr(d, k)}" for k, lab in beds if getattr(d, k))
        print(f"{d.name}\n    {d.label}. Source: {d.source}.\n    {d.summary[0].upper() + d.summary[1:]}.\n    [{where}]")
    print("\nAliases: " + ", ".join(f"{k} = {v}" for k, v in designs.ALIASES.items()))
    print("NatureSwarm with single modules switched off: natureswarm designs --modules")
    return 0


def print_modules() -> None:
    from . import designs
    print("Modules of NatureSwarm that can be switched off (natureswarm run rescue --design DESIGN --without NAME[,NAME])\n")
    for m in designs.MODULES.values():
        print(f"{m.name}\n    {m.label[0].upper() + m.label[1:]}. From nature: {m.source}.\n    Without it: {m.summary}.")
    print("\nDesigns that take --without: " + ", ".join(designs._BASES) +
          "\nThe paper's study (Supplementary Note 8) removed one module at a time from "
          f"{designs.NEIGHBOUR_FADE} with 128 drones\nand from {designs.TEAM_WIDE} in the eight-drone missions "
          "rescue-blackout and rescue-basefail.")


def cmd_missions(a) -> int:
    from . import designs
    from .natureenv.missions import MISSIONS, TARGETED
    from .rescueenv.missions import MISSIONS as RM, ROBUST_MISSIONS
    print("NatureEnv, 24 missions:")
    fams = {}
    for m, (f, _) in MISSIONS.items():
        fams.setdefault(f, []).append(m)
    names = {"nest": "nest-site selection", "forage": "foraging and trails", "compete": "competition", "migrate": "migration"}
    for f, ms in fams.items():
        print(f"  {names[f]}: {', '.join(ms)}")
    print(f"  targeted missions: {', '.join(TARGETED)}")
    print("\nRescueEnv, single base, 8 drones (--mission):")
    print(f"  standard: {', '.join(RM)}")
    print(f"  robustness: {', '.join(ROBUST_MISSIONS)}  (misinfo: false reports; blackout: radio loss; basefail: silent base)")
    print("\nRescueEnv, districts of eight drones (--world, --drones):")
    print(f"  worlds: {', '.join(designs.WORLDS)}; team sizes: {', '.join(str(n) for n in designs.DISTRICT_SIZES)}; "
          f"coupling 0.25, 0.5 or 0.75 with 32 or 64 drones")
    print(f"\nRescueEnv in simulated time: worlds {', '.join(designs.REALTIME_WORLDS)}; team sizes "
          f"{', '.join(str(n) for n in designs.REALTIME_SIZES)}")
    print(f"\nText task: {', '.join(str(n) for n in designs.TEXT_SIZES)} agents on a ring; task instances 0 to 5")
    return 0


def cmd_experiments(a) -> int:
    from .experiments import EXPERIMENTS
    print("Experiments (natureswarm experiment <name> --smoke runs each one offline in seconds)\n")
    for name, (_, letter, what) in EXPERIMENTS.items():
        print(f"  ({letter}) {name:18s} {what}")
    print("\nREPRODUCE.md maps every figure of the paper to a command, its models, seeds and cost.")
    return 0


def cmd_experiment(a, rest) -> int:
    from .experiments import main_of
    try:
        main = main_of(a.name)
    except KeyError as e:
        print(e.args[0])
        return 2
    return main(rest) or 0


# ----------------------------------------------------------------------------- one episode
def cmd_run(a) -> int:
    from . import api, designs
    from .engine import is_offline
    kw = {"max_output_tokens": a.max_output_tokens} if a.max_output_tokens else {}
    design = a.design
    try:
        if a.without:
            if a.bed != "rescue" or a.realtime:
                raise ValueError("--without removes modules of NatureSwarm in RescueEnv (missions and district worlds)")
            design = designs.without(a.design, [m for m in a.without.split(",") if m])
        if a.bed == "pandemic":
            return run_pandemic(a)
        if a.bed == "rescue":
            if a.realtime:
                rec = api.run_rescue_realtime(design, a.model, a.seed, world=a.world or "clustered", n_drones=a.drones or 16,
                                              condition=a.realtime, **kw)
            else:
                if not a.mission and not a.world:
                    a.mission = "rescue-clustered"
                rec = api.run_rescue(design, a.model, a.seed, mission=a.mission, world=a.world, n_drones=a.drones,
                                     coupling=a.coupling, keep_trace=bool(a.trace) and not is_offline(a.model), **kw)
        elif a.bed == "natureenv":
            rec = api.run_natureenv(a.mission or "nest-k7-static", design, a.model, a.seed, n_agents=a.agents, **kw)
        else:
            rec = api.run_text(design, a.agents or 8, a.instance, a.team, a.model, clean=a.clean)
    except ValueError as e:
        print(f"natureswarm run: {e}")
        return 2
    where = rec.get("mission") or (f"{rec.get('world')} world" if rec.get("world") else "text task")
    n = (f"{rec['n_drones']} drones" if rec.get("n_drones") else (f"{rec['n_agents']} agents" if rec.get("n_agents") else ""))
    unit = {"rescueenv": "victims rescued", "textenv": "cases answered correctly"}.get(rec["env"], "score")
    sc = rec["score"]
    shown = f"{100 * sc:.1f}%" if rec["env"] != "natureenv" or rec.get("family") != "forage" else f"{sc:.1f} units of food"
    print(f"{rec['label']} | {where}" + (f", {n}" if n else "") + f" | model {rec['model']} | seed {a.seed}")
    print(f"{unit}: {shown}   ({rec['llm'].get('calls', 0)} decisions, {rec['wall_s']} s)")
    if rec.get("policy"):
        used = ", ".join(f"{k} {v}" for k, v in sorted(rec["policy"]["used"].items()))
        print(f"model-free policies used: {used}")
    if rec["llm"].get("cost_usd"):
        print(f"list price of the calls: US${rec['llm']['cost_usd']:.4f}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rec, default=str))
        print(f"record written to {a.json}")
    if a.trace:
        return write_trace(a, design, rec)
    return 0


def run_pandemic(a) -> int:
    """natureswarm run pandemic --design detect --counties 64 --seed 400 [--model gemini-2.5-flash-lite]"""
    from .engine import is_offline
    from .pandemicenv import run as P
    design = {"natureswarm": "swarm4", "coordinator": "coordinator", "board": "board-all"}.get(a.design, a.design)
    model = None if is_offline(a.model) else a.model
    if design not in P.RULES and model is None:
        print(f"natureswarm run pandemic: {design} is run by a language model (give --model); programs without a "
              f"model: {', '.join(P.RULES)}")
        return 2
    rec = P.episode(a.counties, design, model=model, seed=a.seed or 400)
    r = rec["result"]
    print(f"PandemicEnv | {rec['world']}, {a.counties} counties | design {design} | model {rec['model']} | seed {rec['seed']}")
    for k in ("variant_infections", "all_infections", "variant_averted", "all_averted", "tests"):
        if k in r:
            v = r[k]
            print(f"  {k.replace('_', ' ')}: {v:,.3f}" if isinstance(v, float) and abs(v) < 10 else f"  {k.replace('_', ' ')}: {v:,.0f}")
    if rec.get("llm"):
        print(f"  model calls: {rec['llm'].get('calls', 0)}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rec, default=str))
    return 0


def write_trace(a, design: str, rec: dict) -> int:
    """The trace of the episode that ``natureswarm run`` just ran (``--trace FILE``)."""
    from .engine import is_offline
    from .viz import trace
    try:
        if a.bed == "rescue":
            if a.realtime or not a.world:
                raise NotImplementedError("rescue episodes are drawn in the district worlds: give --world simple or "
                                          "complex (with --drones), without --realtime")
            if is_offline(a.model):                # the model-free episode again, with the exact state of every site
                tr = trace.record_rescue(design, a.world, rec["n_drones"], a.seed)
            else:                                  # the episode as it ran, from the positions and orders it kept
                tr = trace.record_rescue_stored(rec)
        elif a.bed == "natureenv":
            mission = rec["mission"]
            scene = trace.scene_of(mission)
            if not scene:
                raise NotImplementedError(f"no recorder draws '{mission}': nest-site selection, trail and migration "
                                          "missions of the 24 can be recorded (viewer/README.md lists the scenes)")
            tr = trace.RECORDERS[scene](mission, a.seed, a.agents, org=trace._org(design), model=a.model)
        else:
            raise NotImplementedError("the text task has no scene in the viewer")
    except (NotImplementedError, ValueError) as e:
        print(f"natureswarm run --trace: {e}")
        return 2
    trace.write(tr, a.trace)
    print(f"trace written to {a.trace}  (natureswarm view {a.trace}; natureswarm render {a.trace} -o episode.gif)")
    return 0


# ----------------------------------------------------------------------------- traces and the viewer
def viewer_dir(explicit: str = "") -> Path:
    """The viewer folder: --viewer-dir, else viewer/ next to the package (a clone or an editable install), else
    viewer/ under the working directory."""
    cands = [Path(explicit)] if explicit else [Path(__file__).resolve().parents[1] / "viewer", Path.cwd() / "viewer"]
    for c in cands:
        if (c / "index.html").exists():
            return c
    raise FileNotFoundError("the viewer folder was not found; run from a clone of the repository (pip install -e .) "
                            "or give --viewer-dir")


def make_server(directory: Path, traces: list, port: int = 0, host: str = "127.0.0.1"):
    """An HTTP server for the viewer folder; the given trace files are served as local/0.json, local/1.json."""
    import functools
    import http.server

    files = [Path(t).resolve() for t in traces]

    class Handler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path):
            p = path.split("?", 1)[0].split("#", 1)[0]
            for i, f in enumerate(files):
                if p == f"/local/{i}.json":
                    return str(f)
            return super().translate_path(path)

        def log_message(self, *args):          # quiet
            pass

    handler = functools.partial(Handler, directory=str(directory))
    return http.server.ThreadingHTTPServer((host, port), handler)


def viewer_url(host: str, port: int, n_traces: int) -> str:
    q = []
    if n_traces >= 1:
        q.append("trace=local/0.json")
    if n_traces >= 2:
        q.append("compare=local/1.json")
    return f"http://{host}:{port}/index.html" + ("?" + "&".join(q) if q else "")


def cmd_view(a) -> int:
    for t in a.traces:
        if not Path(t).exists():
            print(f"natureswarm view: no such file: {t}")
            return 2
    try:
        d = viewer_dir(a.viewer_dir)
    except FileNotFoundError as e:
        print(f"natureswarm view: {e}")
        return 2
    srv = make_server(d, a.traces, a.port, a.host)
    url = viewer_url(a.host, srv.server_address[1], len(a.traces))
    print(f"Viewer at {url}\n(serving {d}; press Ctrl-C to stop)")
    if not a.no_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def cmd_record(a) -> int:
    from .viz import trace
    return trace.run(a)


def cmd_render(a) -> int:
    from .viz import render
    return render.run(a)


def cmd_report(a) -> int:
    from . import report
    return report.run(a)


def cmd_prompts(a) -> int:
    from . import prompts
    return prompts.run(a)


# ----------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="natureswarm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"natureswarm {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("designs", help="list the designs under their paper names")
    p.add_argument("--json", action="store_true")
    p.add_argument("--modules", action="store_true", help="list the modules of NatureSwarm that --without removes")
    sub.add_parser("missions", help="list the missions and worlds")
    sub.add_parser("experiments", help="list the experiments of the paper")
    p = sub.add_parser("experiment", help="run one experiment (--smoke for the offline run)", add_help=False)
    p.add_argument("name")
    p = sub.add_parser("run", help="run one episode")
    p.add_argument("bed", choices=["rescue", "natureenv", "text", "pandemic"])
    p.add_argument("--design", default="natureswarm")
    p.add_argument("--model", default="classic", help="'classic' (model-free, default) or a model name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mission", default="", help="rescue: a single-base mission; natureenv: a mission")
    p.add_argument("--world", default="", help="rescue: simple or complex (districts); with --realtime: clustered or wildfire")
    p.add_argument("--drones", type=int, default=0, help="rescue: team size")
    p.add_argument("--coupling", type=float, default=0.0, help="rescue, districts: share of victims moved into hotspots")
    p.add_argument("--realtime", default="", choices=["", "realistic", "ideal", "latency"], help="rescue: simulated time")
    p.add_argument("--agents", type=int, default=0, help="natureenv, text: number of agents")
    p.add_argument("--counties", type=int, default=64, help="pandemic: number of counties (16 to 1,024)")
    p.add_argument("--instance", type=int, default=0, help="text: task instance")
    p.add_argument("--team", type=int, default=0, help="text: team of the instance")
    p.add_argument("--clean", action="store_true", help="text: the generator without cues")
    p.add_argument("--max-output-tokens", type=int, default=0)
    p.add_argument("--without", default="", help="rescue: modules of NatureSwarm to switch off, comma-separated "
                                                 "(natureswarm designs --modules)")
    p.add_argument("--json", default="", help="write the full record to this file")
    p.add_argument("--trace", default="", help="also write the episode as a trace for the viewer (district worlds of "
                                               "RescueEnv; nest-site, trail and migration missions of NatureEnv)")
    p = sub.add_parser("report", help="tables and paired comparisons from a results directory")
    from . import report
    report.add_arguments(p)
    p = sub.add_parser("record", help="record an episode as a trace for the viewer")
    from .viz import trace
    trace.add_arguments(p)
    p = sub.add_parser("view", help="open the episode viewer on local traces")
    p.add_argument("traces", nargs="*", help="one trace, or two to compare (default: the bundled examples)")
    p.add_argument("--port", type=int, default=0, help="port (default: a free one)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-browser", action="store_true", help="print the address without opening a browser")
    p.add_argument("--viewer-dir", default="", help="folder that holds the viewer's index.html")
    p = sub.add_parser("render", help="export a trace as a GIF, an MP4 or a PNG (needs Node.js, playwright, ffmpeg)")
    from .viz import render
    render.add_arguments(p)
    p = sub.add_parser("prompts", help="print the exact system text and prompt an agent receives, built by the code "
                                       "the runs use (no model call; docs/prompts.md)")
    from . import prompts
    prompts.add_arguments(p)
    from .core import cli as core_cli
    core_cli.add_arguments(sub)
    return ap


def main(argv=None) -> int:
    try:
        return _main(argv)
    except BrokenPipeError:                        # the reader of a pipe closed it (natureswarm designs | head)
        import os
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


def _main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    if argv and argv[0] == "experiment":           # the experiment parses its own options
        if len(argv) < 2 or argv[1] in ("-h", "--help"):
            return cmd_experiments(None)
        return cmd_experiment(argparse.Namespace(name=argv[1]), argv[2:])
    a = ap.parse_args(argv)
    if a.cmd is None:
        ap.print_help()
        return 0
    if a.cmd == "view" and len(a.traces) > 2:
        print("natureswarm view: give one trace, or two to compare")
        return 2
    from .core.cli import COMMANDS as core_commands
    return {"designs": cmd_designs, "missions": cmd_missions, "experiments": cmd_experiments, "run": cmd_run,
            "record": cmd_record, "view": cmd_view, "render": cmd_render, "report": cmd_report,
            "prompts": cmd_prompts, **core_commands}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
