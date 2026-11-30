"""Put NatureSwarm on a task of your own, in about 80 lines.

The task: robots restock the shelves of a warehouse. Shelves empty at random; a robot restocks one shelf per visit;
robots hear only the robots in neighbouring aisles. Run:

    python examples/custom_task.py [--save]             # model-free agents, no key, a few seconds
    python examples/custom_task.py gemini-2.5-flash-lite [ROBOTS]  # agents run by a language model (cents)

What to expect from the model-free run: a coordinator without a model reads every report perfectly and assigns
every robot instantly, so it leads; it is the upper bound of central control. Robots with NatureSwarm's record and
claims do better than solitary robots and about as well as a message board. Run the same script with a model to see
how a coordinator run by a language model fares, and raise the number of robots to see it fall behind (the paper's
span-of-control law). Mechanisms are chosen per task; that is what ``search`` is for.
"""
import random
import sys

from natureswarm.core import Fact, Option, StepResult, SwarmConfig, Task, compare, search


class Warehouse(Task):
    horizon = 30

    def __init__(self, seed=0, n_robots=8, aisles=16, shelves_per_aisle=4):
        super().__init__(seed)
        self.rng = random.Random(seed)
        self.robots = [f"r{i}" for i in range(n_robots)]
        self.n_aisles = aisles
        self.aisle = {r: 0 for r in self.robots}               # every robot starts at the depot, aisle 0
        self.trip = {}                                         # robot -> (destination shelf or aisle, steps left)
        self.shelves = [f"{a}{'ABCD'[k]}" for a in range(aisles) for k in range(shelves_per_aisle)]
        self.empty = set(self.rng.sample(self.shelves, len(self.shelves) // 3))
        self.restocked = self.wasted = 0
        self.total = len(self.empty)

    def agents(self):
        return self.robots

    def describe(self):
        return ("Robots restock empty shelves in a warehouse of 16 aisles. Driving to another aisle takes one time "
                "step per aisle; a robot restocks one shelf when it arrives. Shelves keep emptying. The team is scored "
                "by the share of emptied shelves restocked; a robot that arrives at a shelf already restocked has "
                "wasted its trip.")

    def observe(self, robot):
        a = self.aisle[robot]
        here = sorted(s for s in self.empty if int(s[:-1]) == a)
        return f"You are in aisle {a}. Empty shelves here: {', '.join(here) or 'none'}."

    def options(self, robot, known=()):
        a = self.aisle[robot]
        mine = {s for s in self.empty if int(s[:-1]) == a}
        heard = {k.split(":")[1] for k in known if k.startswith("shelf:")} & set(self.shelves)
        opts = []
        for s in sorted(mine | heard, key=lambda s: (abs(int(s[:-1]) - a), s)):
            d = abs(int(s[:-1]) - a)
            opts.append(Option(s, f"restock shelf {s} (aisle {s[:-1]}, {d} aisle(s) away)", target=f"shelf:{s}",
                               demand=1.0 / (1 + 0.3 * d)))
        for b in (a - 3, a + 3):                                 # explore: drive three aisles and look
            if 0 <= b < self.n_aisles:
                opts.append(Option(f"aisle-{b}", f"drive to aisle {b} and look", target=f"aisle:{b}", demand=0.1))
        return opts + [Option("wait", "stay", wait=True)]

    def busy(self, robot):
        return robot in self.trip

    def neighbours(self, robot):
        return [r for r in self.robots if r != robot and abs(self.aisle[r] - self.aisle[robot]) <= 2]

    def step(self, choices):
        facts = {r: [] for r in self.robots}
        for r, oid in choices.items():
            if oid == "wait":
                continue
            dest = int(oid.split("-")[1]) if oid.startswith("aisle-") else int(oid[:-1])
            self.trip[r] = (oid, max(1, abs(dest - self.aisle[r])))
        for r in list(self.trip):
            oid, left = self.trip[r]
            dest = int(oid.split("-")[1]) if oid.startswith("aisle-") else int(oid[:-1])
            self.aisle[r] += (dest > self.aisle[r]) - (dest < self.aisle[r])      # one aisle per time step
            if left > 1:
                self.trip[r] = (oid, left - 1)
                continue
            del self.trip[r]
            self.aisle[r] = dest
            if oid.startswith("aisle-"):
                facts[r].append(Fact(f"aisle:{dest}", "done", f"aisle {dest} checked"))
            elif oid in self.empty:
                self.empty.discard(oid)
                self.restocked += 1
                facts[r].append(Fact(f"shelf:{oid}", "done", f"shelf {oid} restocked"))
            else:
                self.wasted += 1
                facts[r].append(Fact(f"shelf:{oid}", "done", f"shelf {oid} was already full"))
        for s in self.rng.sample(self.shelves, 2):          # shelves keep emptying
            if s not in self.empty:
                self.empty.add(s)
                self.total += 1
        for r in self.robots:                               # each robot sees the empty shelves of its aisle
            facts[r] += [Fact(f"shelf:{s}", "found", f"shelf {s} is empty") for s in self.empty
                         if int(s[:-1]) == self.aisle[r]]
        return StepResult(facts)

    def score(self):
        return self.restocked / self.total

    def summary(self):
        return {"wasted_trips": self.wasted}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0] if args else None
    robots = int(args[1]) if len(args) > 1 else 8
    seeds = range(3) if model else range(10)
    # 1. Compare the paper's organizations on this task.
    compare(lambda seed: Warehouse(seed, n_robots=robots), {c.label(): (lambda c=c: c.build(model)) for c in
                        [SwarmConfig.natureswarm(), SwarmConfig.central(), SwarmConfig.board(),
                         SwarmConfig.solitary()]}, seeds)
    # 2. Let NatureSwarm choose its mechanisms for this task (model-free screening); --save writes the choice.
    if model is None:
        result = search(Warehouse, dev_seeds=range(4), generations=3, log=lambda s: None)
        print("\nchosen on development seeds:", result.best.label())
        if "--save" in sys.argv:
            result.best.save("warehouse.natureswarm.json")
        print("\nWhat to expect: a coordinator without a model reads and assigns perfectly and instantly, so it "
              "leads here; it is the upper bound of central control. NatureSwarm's record and claims beat solitary "
              "robots. Run with a model (python examples/custom_task.py gemini-2.5-flash-lite) to compare with a "
              "coordinator run by a language model.")
