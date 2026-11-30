# The test beds

This file describes what each environment simulates and measures. Time advances in time steps (the code and the
prompts say "tick"); the simulator moves agents between decisions, so a model is called only when an agent must
choose. A call shows the mission, the agent's memory, its design's information and a numbered list of options, and
the agent ends its reply with labelled lines (`RATING: 7`, `DECISION: 3`). A seed fixes the habitat or world for
every design and model, so designs are compared on the same mission and seed.

## NatureEnv

NatureEnv poses the collective decisions that animal groups face to teams of language-model agents, so that each
mission can be run with the mechanism animals evolved for it, with a coordinator or with any other design. The 24
missions fall into four families of six (`natureswarm missions` lists them; code in `natureswarm/natureenv/`).

**Nest-site selection** (`nest-k4-*`, `nest-k7-*`). Ten scouts choose one of four or seven cavities 12 to 40 units
from the nest, at most one per compass sector. A cavity's quality is a weighted sum of six attribute scores (0.30 for
volume, 0.20 for entrance size, 0.15 each for dryness and entrance position, 0.10 each for height and draughts); four
attributes follow the preferences of honeybee swarms. A visit shows two of the six attributes in words, chosen at
random. One cavity is a decoy with the ideal volume, entrance and height but wet and draughty walls. The best cavity
exceeds every other by at least 0.08 and is never the nearest. In each of eight rounds a scout at the nest explores
one of eight directions (a cavity there is found with probability 0.8), re-inspects a known cavity, follows its
design's information or stays. Without a quorum the colony moves at the end into the cavity most scouts prefer. In
the `loss` variant the cavity most scouts prefer at the start of round 5 becomes unusable; in the `late` variant an
ideal cavity appears at the start of round 3. The score is the chosen cavity's quality divided by the best available.

**Foraging and trails** (`forage-*`, `trail-*`). Seven patches lie 10 to 36 units from the nest, and the richest lies
at least 28 units away. A patch yields loads of its quality (0.25 to 0.9) times a factor between 0.85 and 1.15 and
holds 8 to 18 loads. A trip takes the travel time plus one time step, and episodes last 80 time steps. In the renewal
variant three patches appear later; in the growth variant the colony starts with four agents and gains one per 2.5
units of food, up to sixteen. In the trail missions three paths of lengths 18, 30 and 40 lead to one inexhaustible
source (after the double-bridge experiments with ants). In the shortcut variant a path of length 9 opens after a third
of the 72 time steps and is found only by a search that costs 14 time steps and succeeds with probability 0.6; in the
blocking variant the shortest path takes three times as long from halfway on. Outcomes become known only when the
agent returns. The score is the food collected divided by the most any of the six first designs collected with any
model on the same habitat.

**Competition** (`compete-*`). Two colonies with nests 24 units apart share depleting patches, against a solitary,
broadcast or coordinator rival. The score is the colony's share of all food.

**Migration** (`migrate-*`). Ten birds must reach wintering grounds 90 units away in a random direction (reached
within 15 units). Each bird has a persistent compass bias with a standard deviation of 12 degrees if informed and 55
degrees otherwise, plus 8 degrees of fresh noise per decision; 0, 10, 30 or 50 per cent of the birds are informed. The
prompt gives the goal direction as the bird's biased sense shows it, rounded to one of sixteen compass points, and
says only whether the bird is fairly sure or unsure. Birds within 35 units see the goal. Every four time steps a bird
chooses one of sixteen headings or holds position, and it flies three units per time step. In the `hawks` variants
two zones of radius 16 lie halfway along the route, and a bird inside one with fewer than two others within eight
units is caught with probability 0.2 per time step. Episodes last 48 time steps; the score is the fraction that
arrive.

**Targeted missions** each modify one mission and share its world seed by seed: `nest-k7-liars` (two scouts advertise
a poor cavity and never count in the quorum), `nest-k7-exposure` (deliberation costs 0.05 of the score per round),
`forage-flux` (small patches open every 6 time steps and stop flowering 24 later), `migrate-f30-hawks-heavy` (two
more hawk zones, catch probability 0.35) and `trail-block-early` (the shortest path is blocked from time step 18 of
72, so news of the block can reach the nest in time to act on it).

**Harder held-out missions** (Supplementary Note 17; `natureswarm/natureenv/hard.py`) were run after the main study,
on new seeds (20 to 22), with the six first designs and NatureSwarm with network-wide sharing. There are two per family, each derived
from a mission above and harder along one axis: `nest-k12-rival` (twelve cavities, two of them equally good) and
`nest-k12-glimpse` (twelve cavities, one attribute seen per visit); `trail-maze` (a network of eight routes with a
stretch blocked mid-episode) and `forage-risk` (rich patches watched by a hunter); `compete-flux-vs-hierarchy` and
`compete-flux-vs-broadcast` (competition on a landscape of patches that flower briefly); `migrate-f30-barrier` (a
ridge with two passes across the route) and `migrate-f30-crosswind` (migration in a crosswind).
`natureswarm experiment natureenv-hard --paper` prints the scores of the paper's run.

## RescueEnv

RescueEnv lets a team grow to a thousand drones in one shared world and lets a hub (the base station, the radio
links or the coordinator) be overloaded or fail (code in `natureswarm/rescueenv/`).

**Standard world.** A grid of 35 by 35 cells around a base station, divided into 16 search areas (an inner and an
outer ring in each of eight sectors), in which eight drones search for victims on open ground and under rubble.
Drones fly three cells per time step, see two cells around them and spot a victim site with probability 0.9 per time
step on open ground and 0.5 under rubble. Radios reach 12 cells and relay through other drones, and a drone out of
contact with the base cannot report to it. Batteries last 30 time steps of flight and recharge in three at base; a
drone whose battery would not bring it home returns automatically, and a drone next to the flames is destroyed with
probability 0.03 per time step. A victim on open ground needs one drone hovering for two time steps; a trapped victim
needs two drones at once. A fire spreads from the edge along a timeline drawn in advance, killing the victims it
reaches. A drone can search an area, go to a known victim site, hold position as a radio relay or return to base. A
drone learns of a site only from its own observation or its design's channel. The score is the fraction of victims
rescued by time step 60.

**Missions with eight drones.** Eight standard missions vary the victims (clustered, scattered, trapped), the hazard
(calm, wildfire), the limits (low battery, short radio range) and change (a late group of victims). Robustness
missions change one factor of the clustered-victims mission and keep its world: `rescue-misinfo` (two faulty drones
report six phantom sites: false reports), `rescue-blackout` (radios reach 3 cells: radio loss), `rescue-basefail`
(the base relays, stores and posts nothing from time step 15 to 44: the silent base) and two larger teams in the same
area.

**District worlds (growing teams).** N drones (8 to 1,024) work in N / 8 districts, each a copy of the standard world
with its own fire, victims, base and eight drones; drone, victim and fire densities match the standard mission at
every size. The base stations form one network, so the coordinator hears and orders every drone at every size. Every
district is the clustered-victims world (the **simple** world) or the wildfire world with half of the victims trapped
and six more appearing unannounced at time step 25 (the **complex** world). The coordinator's menu lists every
district's search areas and every reported site, so it grows with the team, while a decentralized drone chooses among
the 16 areas of its own district. Work never crosses these districts, which favours district-local designs.

**Coupled districts.** To make work cross districts, one district in four becomes a hotspot, and every other district
moves a share c (0.25, 0.5 or 0.75) of its victims, as whole sites, into its nearest hotspot (32 or 64 drones). At
c = 0.75 a hotspot holds 3.25 times a district's victims and a donor a quarter.

**Simulated time and the mesh radio.** In turn-based time, time stops while agents decide. Under the realistic
constraints each call occupies simulated time (an overhead plus prompt tokens over a prefill rate plus output tokens
over a decode rate, time steps of 10 s, converted by unbiased stochastic rounding), and an agent waits while its
decision or orders are not ready. A coordinator makes one call at a time, and idle drones wait for its orders.
Messages travel over a mesh radio, one hop per time step; each node sends and receives at most four messages per time
step, and a reception is lost with probability 0.1. The waiting share is the share of living drone time steps spent
waiting for a decision or for orders. The real-time study uses worlds of one area and one base with 16 to 256 drones
and 18 victims, so the density of drones and the load on the radio grow with the team. With the layer off both
worlds reproduce the standard missions exactly.

**Order quality.** A coordinator's order is invalid when it is missing or out of range, a duplicate when it sends a
drone to a site that already has the drones it can use (one per victim waiting on open ground, two per trapped
victim), and stale when no victim is waiting there; every order is judged against the true state of the world when
it is given. The log of every call and every assignment is in each district-world record under `result.span`.

## PandemicEnv

PandemicEnv models US counties during a COVID-19 wave, one day per time step, and contrasts state and county
public-health decisions (`natureswarm/pandemicenv`). Transmission in each county follows the metapopulation model of
Pei, Kandula and Shaman (2020), which extends a model of undocumented infections (Li et al. 2020), with census
commuting flows between counties, delayed case reports (delays, weekday factors and backlogs estimated from case
records) and wastewater signals. A new variant, introduced mid-episode through counties with airports, is 1.8 times as
transmissible as the resident strain. Testing raises detection, lowers transmission from detected cases and shows in
wastewater.

The task: 90 days from 15 May 2021. Counties, or a state coordinator for all of them, place mobile testing teams and
raise alerts. The score is the number of infections with the new variant (and of all infections) by day 90, at a
fixed budget of alert-days; reports give infections averted against the run without action. The paper's study P6
ran 16 to 1,024 counties around Dallas (the test region; Houston was the development region) on seeds 400 to 402.

| Design | Code name | Who decides |
|---|---|---|
| NatureSwarm | `swarm4` | each county. A county that finds the variant alerts its two strongest commuting partners before every county places its teams; a county without a finding raises a 14-day general alert when its reported cases of the last 7 days reach its own threshold, drawn once around a level that every county reads from the shared budget |
| state coordinator | `coordinator` | the state health department, for every county, in one reply |
| message board | `board-all` | each county, after reading the report and message of every county that decided the day before |
| programs without a model | `none`, `thresholds`, `ears`, `detect`, `oracle`, `eva` | rules: no action, fixed case thresholds, the EARS aberration detector, the detection program, an oracle that sees true infections, an allocator after Bastani et al. (2021) |

```bash
natureswarm run pandemic --design detect --counties 64 --seed 400
natureswarm run pandemic --design natureswarm --counties 64 --seed 400 --model gemini-2.5-flash-lite
```

```python
from natureswarm.pandemicenv.run import episode
rec = episode(256, "swarm4", model="gemini-3.1-flash-lite", seed=401)
print(rec["result"]["variant_infections"], rec["result"]["all_infections"])
```

Data: the processed files in `natureswarm/data/pandemic` (about 2.4 MB) are built from public sources (Census
county populations and commuting flows, JHU case reports, CDC wastewater sites, airport counties); its `README.md`
gives every source, licence and SHA-256. `python -m natureswarm.pandemicenv.data download` and `build` rebuild them
from the raw downloads (155 MB). The region cache goes to `$NATURESWARM_DATA_CACHE` (default
`~/.cache/natureswarm`). The transmission rate was calibrated once on the 64-county region and is stored in
`data/pandemic/calibration`; every size uses the 64-county schedule, as registered.

A second task, surge transfers between hospitals (`natureswarm/surgeenv`, Supplementary Note 30), follows 16 to 1,024
hospitals for 56 days from 1 December 2020 with beds and admissions from the weekly facility reports of the US
Department of Health and Human Services (healthdata.gov dataset anag-cw7u). Its raw file (259 MB) is not shipped:
place it at `natureswarm/data/surge/raw/hhs_facility.csv`.

## Text task

The text task tests the limit of a central reader outside a spatial world (code in `natureswarm/textenv/`). Agents on
a ring (4 to 64) each work on one theft case in which exactly one of four suspects is the culprit. Six short
documents settle a case; they are drawn from several templates per type with varied sources, wording, places and
times, and split in pairs among the case's agent and its two neighbours. From 8 agents on, in a quarter of the cases
one pair sits with an agent N / 2 - 1 steps away. Records are reliable, and what people say may be false.

An agent's report is its documents verbatim. The coordinator reads the documents of every agent in one call and
answers every case; on the message board every agent reads every document and answers its own case; in neighbour
exchange, code passes every document two steps along the ring before each agent answers; evidence-threshold agents
answer from their own documents only when their reliable evidence rules out the other three suspects, and otherwise
read one and then two steps farther (at most three calls); solitary agents read only their own documents. An answer is
correct when it names the culprit of its case; missing, invalid and cross-case answers count as wrong. A task instance
holds 64 cases at every team size (64 / N teams of N agents).

After the first run two cues were found in the generator (the unreliable statement always concerned the culprit, and
the clue item was the only item two suspects shared). The replication (`--clean`) removes both and adds a coordinator
that is called once per case with that case's six documents.

## Model-free agents

Rule-based agents read the same prompts and apply the textbook rule of each design: scouts rate cavities by the
expected quality of the attributes they see and advertise ratings of 6 or more; foragers choose by expected yield per
unit of travel time and explore with probability 0.1; birds steer by the circular mean of their cue and the headings
they see; rule-based coordinators allocate agents in proportion to reported quality. In RescueEnv, programs play
response-threshold drones and NatureSwarm drones on the prompts of the language-model designs (the paper's code-only
drones). `natureswarm/policies.py` routes each prompt to its rule and says which prompts no rule reads.
