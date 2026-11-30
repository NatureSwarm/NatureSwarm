# Documentation

| File | Content |
|---|---|
| [use_in_your_project.md](use_in_your_project.md) | NatureSwarm on a task of your own: the `Task` interface, the organizations and mechanisms, comparing them, the automatic search of mechanisms, running the chosen organization in your own loop |
| [architecture.md](architecture.md) | how the package is organized: the general layer and the paper's test beds, and how a time step runs |
| [evaluation.md](evaluation.md) | the evaluation modes, one command each: test beds, designs, NatureSwarm's forms and modules, team sizes, disruptions, harder missions, simulated time, model-free policy or language model, traces |
| [reading_scores.md](reading_scores.md) | what every printed number means, the result files and their fields, `natureswarm report` |
| [customization.md](customization.md) | adding a design, a mission, a model back end or an experiment |
| [designs.md](designs.md) | every design, its mechanism in the code and its biological source; NatureSwarm's modules; the coordinator variants |
| [prompts.md](prompts.md) | where every test bed and design builds the prompts its agents receive, and `natureswarm prompts`, which prints them |
| [environments.md](environments.md) | NatureEnv, RescueEnv (single base, districts, coupled districts, simulated time), PandemicEnv, the hospital-transfer task and the text task: what each simulates and how it scores |
| [name_mapping.md](name_mapping.md) | names in the paper and in the code; the module of every study |
| [models_and_settings.md](models_and_settings.md) | model identifiers, sampling settings, reply format, seeds, prices and call speeds of the paper's runs |
| [trace_schema.md](trace_schema.md) | the format of recorded episodes for the viewer |
| [registrations.md](registrations.md) | the registration documents of the studies and the modules they belong to |
| [nature_software_checklist.md](nature_software_checklist.md) | the items of the code and software submission checklist, and where the repository answers each |

The reproduction guide is [`../REPRODUCE.md`](../REPRODUCE.md), and the studies' own scripts are in [`../paper/`](../paper/README.md); the settings of every experiment are in
[`../configs/`](../configs); the viewer has its own [`../viewer/README.md`](../viewer/README.md).

The paper's Methods give the core of every study, its Supplementary Methods one paragraph per study, and
Supplementary Data 1 the worlds, models, seeds and episode counts of each.
