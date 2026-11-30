# Designs and their biological sources

A design fixes three things: which agents call the language model, the channel (what each agent reads and whose
messages reach it) and who assigns work (each agent itself, or a coordinator that orders others). The design adds its
channel's contents and a few sentences of instruction to each prompt; the language model chooses each agent's option;
the simulator enforces the rest (movement, radio relay, quorums, the fading of marks and reports, the merging of
records, stimuli and thresholds, and the parsing of replies). Every design of a comparison receives the same world
description and the same kinds of options.

`natureswarm designs` prints every design under its paper name with the code name that runs it in each test bed;
`natureswarm/designs.py` is the registry.

## Baselines

| Design | What it does |
|---|---|
| **coordinator** | One agent run by the same model reads every report and assigns each idle agent an option. In RescueEnv it decides for all idle drones in contact with the base once every two time steps; drones out of contact fly back for orders. In nest-site selection it may also commit the colony. Where variants are compared, the paper calls it the raw-report coordinator. |
| **solitary agents** | Every agent knows only its own experience. |
| **broadcast** | Every agent can post a one-sentence message that all agents connected to it read. |
| **shared board** | Every agent reads what the coordinator would read and decides for itself: pooling without command. |

## Single-mechanism designs from natural collectives

| Design | Natural source | Mechanism in the code | Reference |
|---|---|---|---|
| **bee** | Honeybee swarms: the waggle dance, the quorum at a nest site, the stop signal | Agents advertise destinations at the nest or base with a strength of 0 to 10 that follows their own assessment and weakens when repeated; recruits inspect the destination themselves. In nest-site selection a quorum of half the scouts at one cavity commits the colony. In RescueEnv adverts stop once two recruits have left for a site, and drones that find an advertised site empty or next to the flames give stop signals that halve them. | von Frisch 1967; Seeley and Visscher 2004; Seeley 2010; Nieh 1993; Seeley et al. 2012 |
| **ant** | Ant colonies: trail pheromones and stigmergy | Agents leave anonymous marks on the options they used; marks are reinforced by every agent that adds to them and lose 25% per decision epoch. Ant drones mark searched cells and can lay victim trails. | Grassé 1959; Goss et al. 1989; Deneubourg et al. 1990 |
| **flock** | Bird flocks: alignment with the nearest neighbours | An agent sees only what its three nearest neighbours are doing (seven in the corrected design, about the number a starling tracks) and is told to move with them when their choice seems sound while keeping its own judgement. | Ballerini et al. 2008 |
| **response-threshold drones** | Division of labour in social insects | The base posts how strongly each task (search, rescue, relay) needs more drones. Each drone has a threshold per task and takes a task when its stimulus passes the threshold; a threshold falls by 1 when the drone performs the task and rises by 0.5 for the others. In the corrected form (`threshold2-v2`) victims a drone sees itself are a rescue stimulus of 10, and the base posts its coverage of every area. | Bonabeau et al. 1996; Theraulaz et al. 1998 |
| **wolf** | Role differentiation in cooperatively hunting packs | Drones hunt in pairs that share positions and finds in radio range; the lead chooses where to search and the flank joins it at trapped victims. | Stander 1992; Muro et al. 2011 |
| **school** | Quorum responses in fish shoals | A drone sees four neighbours, joins a move once two make it and waits up to six time steps at the edge of the danger zone for company. | Ward et al. 2008; Sumpter et al. 2008 |
| **slime** | The adaptive transport network of the slime mould *Physarum polycephalum* | The base keeps links to reported victim sites; a link thickens with the flow of drones to a site with many waiting victims and withers without it. | Tero et al. 2010 |
| **firefly** | Synchronized flashing as pulse-coupled oscillators | Radios wake at the same moment every six time steps, and each drone may send five reports per mission. | Buck 1988; Mirollo and Strogatz 1990 |

The general layer re-expresses each of these mechanisms for any task (`natureswarm/core/mechanisms.py`:
`Broadcast`, `Recruitment`, `TrailReinforcement`, `TransportNetwork`, `NearestNeighbours`, `ResponseThreshold`,
`PartnerCalls`, `QuorumMove`, `SyncedMessaging`), and `SwarmConfig.paper_design("bee")` builds each design alone
([use_in_your_project.md](use_in_your_project.md)). `natureswarm prompts` prints the prompts each design's agents
receive in each test bed ([prompts.md](prompts.md)).

Every design was checked against its biological source, and six were corrected after that audit (the "fixed"
designs in `natureenv/fixes.py` and `rescueenv/fixes.py`: bee, ant and flock in NatureEnv; ant, slime and
response-threshold drones in RescueEnv). Knock-outs that remove one mechanism of a design, and variants that change
one, are defined next to each design (`natureenv/common.py`, `rescueenv/orgs.py`).

## NatureSwarm

NatureSwarm is a compositional design whose modules come from natural collectives, each matched to one way in which
pooled reports can fail. Its core is a record of the team's finds that every agent carries and relays, with no
central store, and from which each agent decides for itself, much as birds at a communal roost can learn from
roost-mates where food is (Ward and Zahavi 1973; Marzluff et al. 1996).

| Module | What it does | Natural source |
|---|---|---|
| Record without a centre | Every agent carries the team's reports and merges them with those of the agents it can reach. The record survives the loss of the base station. | Communal roosts as information centres |
| Evidence | A report states what its sender saw itself (how many victims, when, by how many drones; the attributes of a cavity; the load of a trip). | Bees dance only for sites they inspected |
| Better-supported options only | An agent goes to a reported option only when its evidence is better than what the agent knows itself. | The conditional follow rule of the flock |
| Newer replaces older | A site is offered only while its newest report shows victims, so one drone that finds it empty stops recruitment to it; in foraging the four most recent trips per destination are kept. | Stop signals of honeybees; evaporating trails |
| Recheck before quorum | A scout whose cavity has newer, much lower reports is asked to inspect again; the colony commits when at least half the scouts, and at least three, are at one cavity with a mean rating of at least 7. | Quorum sensing of honeybee swarms |
| Pairing | A drone waiting alone at a victim trapped under rubble calls for a second drone, and the call travels with the records. | Wolves need several hunters for large prey (MacNulty et al. 2014) |
| Pooled headings | In migration, each bird's sense of direction and its sureness are shown with the pooled direction and the flock's recent headings. | Collective navigation of flocks |
| Coverage and status | Records carry the cells each drone has searched and what each drone is doing, so drones sweep unseen cells and see how many others already head to a site. | |
| Neighbour-only relay | Each time step a drone exchanges records only with drones in radio range, so news travels one hop per time step. | A starling tracks its six or seven nearest neighbours (Ballerini et al. 2008) |
| Fading | A site reported by other drones is no longer offered once its newest report is more than 10 or 20 time steps old. | Trail pheromones of ants evaporate (Jeanson et al. 2003) |

One setting varies, how far a record travels:

- **NatureSwarm, network-wide sharing** (`natureswarm`): records pass to every drone connected by radio, directly or through
  other drones. Used in small teams, under hub failures and over slow links.
- **NatureSwarm, neighbour sharing** (`natureswarm-neighbour`, and `natureswarm-neighbour-fade10` with fading after 10
  time steps): records pass only between drones in radio range. Used in growing teams, in simulated time and with up
  to 1,024 drones. The evolution of whole teams selected neighbour sharing and fading before they joined the
  design for large teams.

**NatureSwarm with a coordinator** (`natureswarm-adaptive`, an earlier setting) puts the design behind a coordinator. The team starts under the
coordinator and hands over

- when 9 or more idle drones connected to the base await orders at one time step (the team size at which the span law
  puts the smaller models' coordinators behind),
- when half the orders of the coordinator's last call cannot be read, or,
- drone by drone, when a drone has heard nothing from its base for 6 time steps.

No drone switches back. A team of more than 8 drones then uses neighbour sharing with fading after 10 time steps;
a team of 8 relays team-wide. A team of 8 therefore keeps its coordinator unless something fails, and a team of 16 or
more hands over at its first call.

In the text task NatureSwarm did not run (it was built for tasks on a map); the local designs there are neighbour
exchange and evidence-threshold agents.

## Coordinator variants

| Design | What changes |
|---|---|
| **matched control** (`matched-coordinator`) | The coordinator chooses for each idle drone among that drone's district options and may decide at every time step. |
| **two-level coordinator** | Group coordinators (one per district in district worlds, groups of about ten otherwise) under a top coordinator. |
| **three-level coordinator** | District coordinators, cluster coordinators of eight districts and a top coordinator (512 drones and more). |
| **state-table coordinator** | Reads a compact table of sites with victims waiting, the drones on each and still needed, and the idle drones, computed at base from what reached it by radio. |
| **per-district coordinator** | One call per district reads that district's table and a one-line summary of the others. |
| **coordinator with the planner tool** | The state-table coordinator also receives the greedy planner's proposal and may keep or change it order by order; a coordinator that accepts every proposal reproduces the planner's episode exactly. |
| **batched coordinator** | One call per batch of at most eight idle drones. |
| **greedy planner** | No language model: drones low on battery recharge, then the nearest pair of an idle drone and a site still needing drones is assigned repeatedly, and the remaining idle drones search the nearest area not yet fully searched. |
| **district-bound planner** | The greedy planner restricted to each drone's own district. |

## References

Ballerini, M. et al. Interaction ruling animal collective behavior depends on topological rather than metric distance. *Proc. Natl Acad. Sci. USA* **105**, 1232-1237 (2008).

Bonabeau, E., Theraulaz, G. & Deneubourg, J.-L. Quantitative study of the fixed threshold model for the regulation of division of labour in insect societies. *Proc. R. Soc. Lond. B* **263**, 1565-1569 (1996).

Buck, J. Synchronous rhythmic flashing of fireflies. II. *Q. Rev. Biol.* **63**, 265-289 (1988).

Deneubourg, J.-L., Aron, S., Goss, S. & Pasteels, J. M. The self-organizing exploratory pattern of the Argentine ant. *J. Insect Behav.* **3**, 159-168 (1990).

Goss, S., Aron, S., Deneubourg, J.-L. & Pasteels, J. M. Self-organized shortcuts in the Argentine ant. *Naturwissenschaften* **76**, 579-581 (1989).

Grassé, P.-P. La reconstruction du nid et les coordinations interindividuelles chez *Bellicositermes natalensis* et *Cubitermes* sp. *Insectes Soc.* **6**, 41-80 (1959).

Jeanson, R., Ratnieks, F. L. W. & Deneubourg, J.-L. Pheromone trail decay rates on different substrates in the Pharaoh's ant, *Monomorium pharaonis*. *Physiol. Entomol.* **28**, 192-198 (2003).

MacNulty, D. R., Tallian, A., Stahler, D. R. & Smith, D. W. Influence of group size on the success of wolves hunting bison. *PLoS ONE* **9**, e112884 (2014).

Marzluff, J. M., Heinrich, B. & Marzluff, C. S. Raven roosts are mobile information centres. *Anim. Behav.* **51**, 89-103 (1996).

Mirollo, R. E. & Strogatz, S. H. Synchronization of pulse-coupled biological oscillators. *SIAM J. Appl. Math.* **50**, 1645-1662 (1990).

Muro, C., Escobedo, R., Spector, L. & Coppinger, R. P. Wolf-pack (*Canis lupus*) hunting strategies emerge from simple rules in computational simulations. *Behav. Processes* **88**, 192-197 (2011).

Nieh, J. C. The stop signal of honey bees: reconsidering its message. *Behav. Ecol. Sociobiol.* **33**, 51-56 (1993).

Seeley, T. D. *Honeybee Democracy* (Princeton Univ. Press, 2010).

Seeley, T. D. & Visscher, P. K. Quorum sensing during nest-site selection by honeybee swarms. *Behav. Ecol. Sociobiol.* **56**, 594-601 (2004).

Seeley, T. D. et al. Stop signals provide cross inhibition in collective decision-making by honeybee swarms. *Science* **335**, 108-111 (2012).

Stander, P. E. Cooperative hunting in lions: the role of the individual. *Behav. Ecol. Sociobiol.* **29**, 445-454 (1992).

Sumpter, D. J. T., Krause, J., James, R., Couzin, I. D. & Ward, A. J. W. Consensus decision making by fish. *Curr. Biol.* **18**, 1773-1777 (2008).

Tero, A. et al. Rules for biologically inspired adaptive network design. *Science* **327**, 439-442 (2010).

Theraulaz, G., Bonabeau, E. & Deneubourg, J.-L. Response threshold reinforcements and division of labour in insect societies. *Proc. R. Soc. Lond. B* **265**, 327-332 (1998).

von Frisch, K. *The Dance Language and Orientation of Bees* (Belknap Press of Harvard Univ. Press, 1967).

Ward, A. J. W., Sumpter, D. J. T., Couzin, I. D., Hart, P. J. B. & Krause, J. Quorum decision-making facilitates information transfer in fish shoals. *Proc. Natl Acad. Sci. USA* **105**, 6948-6953 (2008).

Ward, P. & Zahavi, A. The importance of certain assemblages of birds as "information-centres" for food-finding. *Ibis* **115**, 517-534 (1973).
