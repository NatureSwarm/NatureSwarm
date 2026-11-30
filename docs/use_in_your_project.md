# Using NatureSwarm in your own project

This guide is for readers who want NatureSwarm in a multi-agent system of their own: a team of language-model
agents that share work (robots, drones, software agents, analysts, on-call engineers, simulated households) and that
might otherwise be run by one coordinator. It needs no part of the paper's test beds.

| Step | What you write | What you get |
|---|---|---|
| 1 | a `Task`: six methods that describe your environment | your environment, playable by every organization of the paper |
| 2 | nothing | NatureSwarm, a central coordinator, a message board and solitary agents compared on your task |
| 3 | a few seeds and a budget | NatureSwarm's mechanisms chosen for your task on development worlds and checked on new ones |
| 4 | one line | the chosen organization, saved as JSON, running inside your own loop |

Everything below runs without a key (agents then follow a model-free rule). Add `--model <name>` or `model=` to run
the agents with a language model.

## 1. Describe your environment as a `Task`

```python
from natureswarm.core import Task, Option, Fact, StepResult

class MyTask(Task):
    horizon = 40                                   # time steps per episode

    def agents(self):            ...               # ["a0", "a1", ...]
    def describe(self):          ...               # the goal and the rules, as each agent should read them
    def observe(self, agent):    ...               # what this agent perceives now, in words
    def options(self, agent, known=()):  ...       # what it can do now: [Option(id, text, target=..., demand=...)]
    def step(self, choices):     ...               # apply {agent: option id}; return StepResult(facts={agent: [Fact]})
    def score(self):             ...               # the team's score, higher is better

    # optional
    def neighbours(self, agent): ...               # who can hear whom (radio range, team, graph); None: everyone
    def busy(self, agent):       ...               # True while an agent is still carrying out an earlier choice
    def coordinator_reachable(self, agent): ...    # False while a coordinator cannot reach this agent
    def position(self, agent):   ...               # where it is, (x, y); the flock's nearest neighbours use it
```

Three ideas carry the whole interface:

- An **option** names the piece of the world it acts on, its `target` (`"area:3,4"`, `"ticket:17"`,
  `"county:48113"`). Targets are how mechanisms see that two agents go for the same thing, or that work is already
  finished. `demand` (optional, 0 to 1) says how urgent the target looks to this agent; response thresholds use it.
- A **fact** is what an agent learnt in a time step: `Fact(target, "done")` when work on the target is finished,
  `Fact(target, "found", "3 people at site S2")` when it needs work, `Fact(target, "danger")` when entering it is
  risky (a fish school enters it only in company), `"note"` otherwise. Facts are what records, boards and
  coordinators are made of.
- `known` lists the targets an agent has heard about from others (through its record, a board or a coordinator).
  Offer options on them in `options(agent, known)`: that is how shared information becomes a choice.

Two complete tasks are in `natureswarm/core/toy.py` (`GridRescue`, spatial; `TicketTriage`, not spatial) and a third,
written from scratch in 80 lines, in `examples/custom_task.py`.

Tips for a good task:

- Write `describe()` for the agent: the goal, what each kind of option does, how the team is scored.
- Keep `observe()` local. If an agent can see the whole world, no organization has anything to add.
- Give each option a stable `id` and a `target` shared across agents. Options without a target are fine (move,
  wait), but mechanisms cannot reason about them.
- Make `step()` deterministic given the seed and the choices, so that organizations can be compared on the same
  worlds.

## 2. Compare organizations

```bash
natureswarm compare my_pkg.my_task:MyTask --seeds 0-9                                   # model-free agents
natureswarm compare my_pkg.my_task:MyTask --model gemini-2.5-flash-lite --seeds 0-4     # language-model agents
```

Add `--config bee --config ant` (any of the paper's single-mechanism designs, or a saved configuration) to compare
them too.

or in Python:

```python
from natureswarm.core import SwarmConfig, compare
compare(MyTask, {c.label(): (lambda c=c: c.build("gemini-2.5-flash-lite")) for c in
                 [SwarmConfig.natureswarm(), SwarmConfig.central(), SwarmConfig.board(), SwarmConfig.solitary()]},
        seeds=range(5))
```

The organizations:

| Organization | Who reads what | Who decides |
|---|---|---|
| `NatureSwarm(mechanisms, model)` | each agent its own observation and its record, built by the mechanisms | each agent for itself |
| `CentralCoordinator(model)` | one coordinator reads every agent's report | the coordinator, for every agent, in one reply |
| `MessageBoard(model)` | every agent reads every post | each agent for itself |
| `Solitary(model)` | each agent its own observation and what it learnt itself | each agent for itself |
| `NatureSwarm(..., coordinator=CentralCoordinator(model))` | as NatureSwarm, plus the coordinator's orders | the coordinator while it serves the agents promptly, then each agent |

The mechanisms (`natureswarm/core/mechanisms.py`):

| Mechanism | Natural source | Effect on an agent |
|---|---|---|
| `Stigmergy(fade)` | traces of finished work guide ant and termite colonies | finished targets leave its options; others' reports fade after `fade` time steps |
| `NeighbourSharing()` | birds in a flock attend to a few neighbours | its record merges with its neighbours' records, one hop per time step |
| `NetworkSharing()` | (relay network) | its record merges with every connected agent's record |
| `ClaimMarks(avoid)` | signals that a task is being worked on | options others are on are marked, or hidden |
| `FirstHandReports(quorum)` | honeybee scouts recruit only to sites they inspected | second-hand reports count once `quorum` agents saw them first hand |
| `ResponseThreshold(budget)` | workers of social insects take up tasks by thresholds | it is offered a task once the task's demand passes its own threshold; thresholds follow a shared budget |
| `Fading(after)` | pheromone trails evaporate | others' reports and claims fade |

The paper's other single-mechanism designs are each built around one more mechanism. Each of these runs on any task
too, alone or with the mechanisms above:

| Mechanism | Natural source (design) | Effect on an agent |
|---|---|---|
| `Broadcast(keep, show)` | an open channel (broadcast) | after each decision it posts a short message (its model writes it); it reads the messages of the agents connected to it and is offered the targets they are about |
| `Recruitment(watch, quorum, stop)` | the waggle dance of honeybees (bee) | in contact with the others (`coordinator_reachable`), it advertises its newest find with a strength of 0 to 10 and watches a few adverts drawn by strength; it is offered the advertised targets but must look for itself. Adverts weaken when repeated, stop once a quorum of recruits left, and are halved by stop signals from agents that found the target finished |
| `TrailReinforcement(evaporation, noentry)` | ant trail pheromones (ant) | finds leave anonymous marks on targets, reinforced by every agent that finds work there and evaporating every time step; the most strongly marked targets are offered, labelled and ranked by strength |
| `TransportNetwork(rate, gain)` | the transport network of the slime mould *Physarum* (slime) | a hub keeps links to the targets reported to it; a link thickens with the flow the work at its end draws and withers once the work is reported finished; agents in contact with the hub are offered the thickest links |
| `NearestNeighbours(k)` | bird flocks (flock) | it sees what its `k` nearest neighbours are doing (by `Task.position`, or on a ring of the agents) and is offered their targets |
| `PartnerCalls(roles)` | wolf packs (wolf) | it works in a fixed pair; partners in reach take in each other's first-hand finds, and an agent whose target still needs work after its time step there calls its partner |
| `QuorumMove(quorum, k)` | quorum responses of fish schools (school) | a target it hears of only through its neighbours' moves is offered once `quorum` of them are on it; a target reported risky (a fact of kind `danger`) is entered only in company, and an agent that would go alone waits at its edge |
| `SyncedMessaging(period, budget)` | synchronized flashing of fireflies (firefly) | its reports go out only at flash moments every `period` time steps, `budget` per episode, to the connected agents awake then |

`SwarmConfig.paper_design(name)` builds each design alone (`broadcast`, `bee`, `ant`, `slime`, `flock`,
`response-threshold`, `wolf`, `school`, `firefly`): NatureSwarm with that one mechanism and no record passed between
agents. The genes `messages`, `recruit`, `trails`, `nearest`, `partners` and `moves` switch the same mechanisms on in any
configuration (`SwarmConfig.natureswarm(trails="ant")`); they are off unless set, so every configuration saved
before keeps its behaviour.

A mechanism of your own is a subclass of `Mechanism` that overrides any of its hooks: `exchange`, `shape`, `notes`,
`answered`, `hold`, `chosen` and `learn`, called in that order each time step, and `known` (targets to offer),
`guide` (a sentence of instruction) and `fields` (fields the answer carries, such as a message). `tests/test_core.py`
has a ten-line example, and `natureswarm/core/mechanisms.py` the mechanisms above.

## 3. Let NatureSwarm adapt to your task

The paper chose NatureSwarm's mechanisms for each test bed on development worlds and fixed them before testing.
`natureswarm adapt` does the same for your task:

```bash
# screen cheaply with model-free agents
natureswarm adapt my_pkg.my_task:MyTask --dev-seeds 0-7 --test-seeds 100-107 --out screen.json --report screen_search.json
# then search with the model you will deploy, starting from what survived, with a model proposing settings too
natureswarm adapt my_pkg.my_task:MyTask --model gemini-2.5-flash-lite --propose-with gemini-2.5-flash \
    --dev-seeds 0-3 --test-seeds 100-103 --max-episodes 60 --out my_task.natureswarm.json
```

What the search does (`natureswarm/core/adapt.py`):

1. It starts from named organizations (NatureSwarm's default setting, a central coordinator, a message board,
   solitary agents), from settings a language model proposes after reading `describe()` (`--propose-with`), and from
   random variants.
2. It plays each candidate on the same development seeds and ranks them by mean score; at equal score it prefers the
   cheaper, then the one with fewer mechanisms.
3. It mutates the best settings one gene at a time (sharing, stigmergy, fading, claims, quorum, thresholds, switch)
   and repeats until the generations or `--max-episodes` run out. With `--all-genes` (`search(..., genes=GENES)`)
   it also varies the mechanisms of the paper's other designs (messages, recruit, trails, nearest, partners, moves).
4. It plays the chosen setting and the baselines on the test seeds, which the search never saw.

A search can conclude that a central coordinator is best. In the paper this happened in small teams with reliable
links, and with a frontier model while the world waited for its calls. A search can also conclude that agents should
keep their records to themselves (`examples/custom_task.py`). Both are answers, not failures.

Cost: a search plays (candidates × development seeds) episodes, and each episode makes (agents × time steps) calls
under NatureSwarm or a board and one call per time step under a coordinator. `--max-episodes` and `LLM(...,
max_spend_usd=...)` cap it. Screen without a model first.

## A run with a language model

On the built-in `GridRescue` task, with every agent run by Gemini 2.5 Flash-Lite, three seeds per organization and
30 time steps (US$2.21 for all 24 episodes; `docs/example_runs/grid_rescue_gemini_2_5_flash_lite.json`):

```python
from natureswarm.core import LLM, SwarmConfig, compare, toy
model = LLM("gemini-2.5-flash-lite", max_spend_usd=3.0)
task = toy.make("grid-rescue", n_agents=32, side=8, n_sites=30, horizon=30)
compare(task, {c.label(): (lambda c=c: c.build(model, workers=32)) for c in
               [SwarmConfig.natureswarm(), SwarmConfig.central(), SwarmConfig.board(), SwarmConfig.solitary()]},
        seeds=[0, 1, 2])
```

| Organization | 8 drones: people rescued | 32 drones: people rescued | 32 drones: areas searched (of 64) |
|---|---|---|---|
| NatureSwarm (default setting) | 100%, 100%, 100% | 97.3%, 91.4%, 100% | 64, 64, 64 |
| central coordinator | 72.2%, 100%, 100% | 92.0%, 44.4%, 30.9% | 59, 43, 21 |
| message board | 72.2%, 84.2%, 85.0% | 30.7%, 23.5%, 28.4% | 18, 19, 20 |
| solitary agents | 94.4%, 84.2%, 100% | 58.7%, 46.9%, 74.1% | 42, 46, 45 |

Three seeds of a small task are a demonstration, not a result: the intervals are wide. The pattern is the paper's.
With eight drones every organization does well; with 32, the coordinator's results vary from one world to the next
and fall as it leaves more of the map unsearched,
the board's drones chase sites that others posted and leave most of the map unsearched, and NatureSwarm's record of
where others have already searched keeps its drones spread out.

## 4. Run the chosen organization in your own loop

```python
from natureswarm.core import SwarmConfig, run_episode

org = SwarmConfig.load("my_task.natureswarm.json").build("gemini-2.5-flash-lite")
result = run_episode(MyTask(seed=7), org, trace=True)
```

If your system has its own loop (a simulator, a game engine, a production service), drive the organization yourself.
Each time step, ask it for choices and give it what happened:

```python
org.reset(task, seed=0)
for t in range(task.horizon):
    task.t = t
    choices = org.decide(task, t)          # {agent: option id}, for agents not busy
    result = task.step(choices)            # your environment acts
    org.learn(task, result, t)             # records, thresholds and the coordinator learn from the facts
```

`org.records[agent]` holds each agent's record (`natureswarm/core/record.py`) if you want to show it, log it or use it
elsewhere.

## Seeing the prompts

Every prompt is built in code: `NatureSwarm.prompt`, `CentralCoordinator.prompt` and `MessageBoard.prompt` in
`natureswarm/core/organizations.py` put together your task's `describe`, `observe` and options, the agent's record and
what the mechanisms add. `natureswarm prompts --env core-grid --design bee` prints them for the built-in tasks, without
a model ([prompts.md](prompts.md)). For your own task, ask the organization directly, after `org.reset(task, seed)`:

```python
system, user = org.prompt("a0", 0, org.shaped("a0", 0))
```

## Models

`model` can be a name served by the package's client (Gemini by default; `or/<provider>/<model>` through OpenRouter;
`vllm/<model>` through any OpenAI-compatible server, OpenAI's included, with `VLLM_BASE_URL`), any `Model` object, a
Python function `fn(system, user) -> str`, or `None` for model-free agents. The client caches every call, retries
failed ones and counts tokens and spend. `docs/models_and_settings.md` lists the models of the paper and their prices.

## What carries over from the paper, and what does not

The general layer re-expresses the paper's mechanisms for tasks the paper did not study. Its prompts are generic, and
its model-free rules are simple; the paper's own results come from the test-bed code in `natureswarm/rescueenv`,
`natureswarm/natureenv` and `natureswarm/pandemicenv`, which `REPRODUCE.md` maps figure by figure. Three findings of
the paper are worth checking on any new task:

- A coordinator run by a language model decides for the whole team in one reply. Its results fall as the team grows
  (the span-of-control law, `natureswarm.law`). A model-free coordinator, which reads perfectly and instantly, does not
  show this, so compare organizations with the model you will deploy.
- What helps is a record of where others have already worked. Reading every post on a board does not provide it.
- Links fail and calls take time. Test your task with `coordinator_reachable` returning False for a while, and with
  `Switch(max_wait_s=...)`.
