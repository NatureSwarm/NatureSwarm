# How the repository is organized

The package has two layers. The general layer is for new tasks; the paper layer is the code that produced the
paper's results and must not change.

```
natureswarm/
├── core/                 the general layer: NatureSwarm for any task
│   ├── task.py           Task, Option, Fact, StepResult: the interface to an environment
│   ├── record.py         the record each agent keeps (what is known about each target, who saw it, when)
│   ├── mechanisms.py     stigmergy, fading, neighbour and network sharing, claims, first-hand reports, thresholds;
│   │                     the mechanisms of the paper's other designs: broadcast, recruitment (bee), trails (ant),
│   │                     transport network (slime), nearest neighbours (flock), partner calls (wolf), quorum moves
│   │                     (school), synchronized messages (firefly)
│   ├── organizations.py  NatureSwarm (with an optional coordinator switch), central coordinator, message board,
│   │                     solitary agents
│   ├── models.py         language models (the package's client, any function) and model-free agents
│   ├── offline.py        the model-free decision rules
│   ├── runner.py         run_episode, evaluate, compare
│   ├── config.py         SwarmConfig: an organization as data (JSON), also the genome of the search
│   ├── adapt.py          search (choose mechanisms on development seeds) and confirm (test on new seeds)
│   ├── toy.py            GridRescue and TicketTriage, two small tasks written against the interface
│   └── cli.py            natureswarm compare, natureswarm adapt
│
├── rescueenv/            the paper's drone rescue (RescueEnv), its designs and studies
├── natureenv/            the paper's collective-decision test bed (NatureEnv): nest choice, foraging, competition,
│                         migration
├── pandemicenv/          the paper's epidemic response (PandemicEnv)
├── textenv/              the text task of the Supplementary Information
├── experiments/          one module per experiment of the paper, with an offline smoke mode
├── designs.py            every design of the paper under its paper name, and builders per test bed
├── prompts.py            natureswarm prompts: the exact prompts of any design and test bed (docs/prompts.md)
├── law.py                the span-of-control law
├── llm.py, engine.py     the language-model client (cache, retries, token and cost accounting) and the episode engine
├── policies.py           model-free policies of the paper's test beds
├── report.py             tables and paired comparisons from a results directory
└── viz/                  episode traces, the recorder and the renderer for the viewer
```

## Which layer to use

| You want to | Use |
|---|---|
| put NatureSwarm on your own task, compare it with a coordinator and a board, adapt its mechanisms | `natureswarm.core` ([use_in_your_project.md](use_in_your_project.md)) |
| rerun or extend an experiment of the paper | the paper layer ([../REPRODUCE.md](../REPRODUCE.md), [evaluation.md](evaluation.md), [customization.md](customization.md)) |
| add a design or a mission to the paper's test beds | [customization.md](customization.md) |
| watch recorded episodes | `natureswarm view` ([../viewer/README.md](../viewer/README.md)) |

## Why two layers

The paper's test beds keep their research code: prompts, random streams, parsers and scoring are those of the stored
episodes, and `tests/test_golden.py` pins hundreds of episodes to them. Changing that code to make it general would
change the results it reproduces. The general layer re-expresses the same mechanisms behind a small interface, so a
new task needs only six methods. The two layers share the language-model client and its cache.

## How a time step runs in the general layer

```
organization.decide(task, t)
    mechanisms.exchange      records pass between agents (neighbours, or the whole network); messages, adverts
                             and partners' calls arrive
    for each agent not busy:
        task.options(agent, known)          known: targets the agent heard about from others (its record, and
                                            what mechanisms told it: a message, an advert, a trail, a call)
        mechanisms.shape                    hide finished work, mark claimed targets, apply thresholds, ...
        model or model-free rule chooses    one option id (and the fields mechanisms asked for: a message, a signal)
    mechanisms.answered, hold               read those fields; a school's quorum holds back an agent going alone
    mechanisms.chosen                       e.g. the agent's claim enters its record, its message is posted
task.step(choices)                          the environment acts; returns the facts each agent learnt
organization.learn(task, result, t)
    records take in the facts; mechanisms learn (fading, thresholds follow the budget); a coordinator reads its reports
```

A central coordinator replaces the per-agent loop by one call that reads every reachable agent's report and returns
an order per agent. A message board lets each agent post a short message and read every post. NatureSwarm with a
coordinator follows the coordinator's orders until a reply is too slow, too many of its orders cannot be used, or it
stays silent, and then lets every agent decide for itself.
