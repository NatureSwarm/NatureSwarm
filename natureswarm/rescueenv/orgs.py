"""[In the paper: the eleven first RescueEnv designs; hierarchy is the coordinator, threshold the first build of response-threshold drones. Names: docs/name_mapping.md]

Organizations for RescueEnv: which information channel a team has, plus one short instruction.

The six NatureEnv designs keep their meaning (solitary, bee, ant, flock, hierarchy, broadcast); the bee design adds
the stop signal of honeybees (Nieh 1993; Seeley et al. 2012), which weakens adverts for sites found empty or next to
the flames. Five new designs
take other collective mechanisms from biology:

threshold  response-threshold division of labour in social insects (Bonabeau et al. 1996; Theraulaz et al. 1998)
wolf       role differentiation in cooperatively hunting packs (Stander 1992; Muro et al. 2011)
school     quorum responses in fish shoals (Ward et al. 2008; Sumpter et al. 2008)
slime      the adaptive transport network of the slime mould Physarum polycephalum (Tero et al. 2010)
firefly    synchronized flashing of fireflies as pulse-coupled oscillators (Buck 1988; Mirollo and Strogatz 1990),
           used for duty-cycled radios in sensor networks (Werner-Allen et al. 2005)

Knockouts switch off one mechanism of a design. Iterated designs (VARIANTS, for the robustness missions) change one
mechanism of a nature-inspired design:

bee-verify      one stop signal cancels a site's adverts, and adverts show how many drones advertised the site from
                their own sighting (stop signals and independent inspection by scouts; Seeley and Visscher 2004;
                Seeley et al. 2012)
school-strict   a neighbour's move is offered only once a quorum of two neighbours makes it (quorum responses filter
                single errors; Ward et al. 2008)
flock-verified  a neighbour's site is offered only once it works there (local enhancement: joining others seen
                feeding; Thorpe 1956)
ant-noentry     a drone that finds no victim where marks lead erases the victim marks there (no-entry pheromone of
                pharaoh's ants; Robinson et al. 2005)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RescueOrg:
    name: str
    kind: str
    graded: bool = True          # bee/ant: signal strength follows the signaller's own SIGNAL
    quorum: bool = True          # bee: adverts stop once a quorum of recruits left; school: quorum before danger
    stop: bool = True            # bee: stop signals from drones that found an advertised site empty or by the flames
    evaporation: float = 0.25    # ant: fraction of marks lost per 5 ticks
    neighbours: int = 3          # flock/school: number of nearest drones within radio range that are seen
    separation: bool = True      # flock: told to keep its own judgement
    attrition: float = 0.3       # bee: fraction by which a repeated advert of the same site weakens
    adaptive: bool = True        # threshold: individual thresholds that fall with use and rise without
    roles: bool = True           # wolf: lead and flank roles within each pair
    reinforce: bool = True       # slime: link thickness follows the flow (else every reported link stays at 1)
    sync: bool = True            # firefly: all radios wake at the same flash tick (else each drone has its phase)
    budget: int = 5              # firefly: reports per drone per mission
    period: int = 6              # firefly: ticks between flashes
    verify: bool = False         # bee-verify: stop signals cancel adverts; adverts show how many drones advertised
    strict: bool = False         # school-strict: the quorum applies to every move, not only near the fire
    verified: bool = False       # flock-verified: join only neighbours already working at a site
    noentry: bool = False        # ant-noentry: no-entry marks erase victim marks where nothing was found
    show: int = 0                # board: number of newest posts a drone reads (0 = every post on the board)


ORGS = {
    "solitary": RescueOrg("solitary", "solitary"),
    "bee": RescueOrg("bee", "bee"),
    "ant": RescueOrg("ant", "ant"),
    "flock": RescueOrg("flock", "flock"),
    "hierarchy": RescueOrg("hierarchy", "hierarchy"),
    "broadcast": RescueOrg("broadcast", "broadcast"),
    "threshold": RescueOrg("threshold", "threshold"),
    "wolf": RescueOrg("wolf", "wolf"),
    "school": RescueOrg("school", "school", neighbours=4),
    "slime": RescueOrg("slime", "slime"),
    "firefly": RescueOrg("firefly", "firefly"),
    # round 39 (a reviewer: every agent on one message board, no central organizer): every drone posts and reads every
    # post of the last 10 ticks; board-recent30 reads only the 30 newest posts
    "board": RescueOrg("board", "board"),
    "board-recent30": RescueOrg("board-recent30", "board", show=30),
    # mechanism knockouts
    "bee-noquorum": RescueOrg("bee-noquorum", "bee", quorum=False),
    "bee-nostop": RescueOrg("bee-nostop", "bee", stop=False),
    "ant-noevap": RescueOrg("ant-noevap", "ant", evaporation=0.0),
    "threshold-fixed": RescueOrg("threshold-fixed", "threshold", adaptive=False),
    "wolf-noroles": RescueOrg("wolf-noroles", "wolf", roles=False),
    "school-noquorum": RescueOrg("school-noquorum", "school", neighbours=4, quorum=False),
    "slime-static": RescueOrg("slime-static", "slime", reinforce=False),
    "firefly-nosync": RescueOrg("firefly-nosync", "firefly", sync=False),
    # iterated designs (robustness study)
    "bee-verify": RescueOrg("bee-verify", "bee", verify=True),
    "school-strict": RescueOrg("school-strict", "school", neighbours=4, strict=True),
    "flock-verified": RescueOrg("flock-verified", "flock", verified=True),
    "ant-noentry": RescueOrg("ant-noentry", "ant", noentry=True),
}
SHARED_ORGS = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast"]
NEW_ORGS = ["threshold", "wolf", "school", "slime", "firefly"]
MAIN_ORGS = SHARED_ORGS + NEW_ORGS
KNOCKOUTS = ["bee-noquorum", "bee-nostop", "ant-noevap", "threshold-fixed", "wolf-noroles", "school-noquorum", "slime-static",
             "firefly-nosync"]
VARIANTS = ["bee-verify", "school-strict", "flock-verified", "ant-noentry"]

GUIDE = {
    "solitary": "You work alone: no other drone shares information with you.",
    "bee": ("Drones back at base advertise victim sites they found. An advertisement's strength shows how strongly "
            "its sender recommends the site, repeated advertisements fade, and a site is no longer advertised once "
            "enough drones have left for it. Drones that found an advertised site empty or next to the flames send "
            "stop signals that weaken its advertisements. A recruit learns only the place and must look for itself."),
    "ant": ("Drones leave marks on the ground: every drone marks the cells it has searched, and a drone that found "
            "victims can lay a trail of victim marks leading to them. Marks are reinforced by every drone that adds "
            "to them and fade over time; you sense marks only near you and cannot see who left them."),
    "flock": ("You can see only what your nearest neighbours within radio range are doing. Move with them when their "
              "choice seems sound, stay close enough not to be isolated, and keep your own judgement rather than "
              "copying."),
    "hierarchy": "A coordinator at base collects the reports of drones within radio range and assigns work. Follow its orders.",
    "broadcast": "Every drone can post a short message that all drones connected to it by radio read.",
    "threshold": ("The base posts how strongly each task (search, rescue, relay) needs more drones. You have a "
                  "personal threshold for each task: take on a task when its stimulus clearly exceeds your threshold. "
                  "Doing a task lowers your threshold for it and raises the others, so drones specialise."),
    "wolf": ("You hunt in a pair, and your pack-mate's position and finds are shared with you while you are in radio "
             "range of each other. The lead chooses where the pair searches; the flank searches next to the lead and "
             "joins it when a victim needs two drones."),
    "school": ("You see what the drones nearest to you within radio range are doing. Join a move once a quorum of "
               "them (at least two) make it, and never enter the danger zone near the fire alone: you wait at its "
               "edge until another drone heads for the same place."),
    "slime": ("The base keeps a network of links to victim sites that drones have reported. A link thickens while it "
              "carries flow to a site with many waiting victims close to base and withers when that flow stops; "
              "thick links are worth following."),
    "board": ("Every drone posts what it is doing, what it sees and a short message on a shared message board, and every "
              "drone connected to the radio network reads the board. There is no coordinator: each drone decides for "
              "itself."),
    "firefly": ("Radios wake only at flash moments every few ticks, all at the same moment, and each drone may send "
                "only a few short reports during the mission. Save them for news that others can use, such as "
                "victims who need help."),
}

KNOCKOUT_GUIDE = {
    ("bee", "quorum"): ("Drones back at base advertise victim sites they found. An advertisement's strength shows how "
                        "strongly its sender recommends the site, and repeated advertisements fade. Drones that found "
                        "an advertised site empty or next to the flames send stop signals that weaken its "
                        "advertisements. A recruit learns only the place and must look for itself."),
    ("bee", "stop"): ("Drones back at base advertise victim sites they found. An advertisement's strength shows how "
                      "strongly its sender recommends the site, repeated advertisements fade, and a site is no longer "
                      "advertised once enough drones have left for it. A recruit learns only the place and must look "
                      "for itself."),
    ("threshold", "adaptive"): ("The base posts how strongly each task (search, rescue, relay) needs more drones. You "
                                "have a threshold for each task: take on a task when its stimulus clearly exceeds "
                                "your threshold."),
    ("wolf", "roles"): ("You hunt in a pair, and your pack-mate's position and finds are shared with you while you are "
                        "in radio range of each other."),
    ("school", "quorum"): "You see what the drones nearest to you within radio range are doing.",
    ("slime", "reinforce"): ("The base keeps a network of links to victim sites that drones have reported while "
                             "victims are waiting there."),
    ("firefly", "sync"): ("Radios wake only at flash moments every few ticks, and each drone may send only a few short "
                          "reports during the mission. Save them for news that others can use, such as victims who "
                          "need help."),
    ("flock", "separation"): ("You can see only what your nearest neighbours within radio range are doing. Move with "
                              "them and stay close enough not to be isolated."),
}


VARIANT_GUIDE = {
    ("bee", "verify"): ("Drones back at base advertise victim sites they found. An advertisement's strength shows how "
                        "strongly its sender recommends the site, and it also shows how many drones have advertised the "
                        "site after seeing victims there themselves. Repeated advertisements fade, and a site is no "
                        "longer advertised once enough drones have left for it. A single stop signal from a drone that "
                        "found an advertised site empty or next to the flames cancels its advertisements. A recruit "
                        "learns only the place and must look for itself."),
    ("school", "strict"): ("You see what the drones nearest to you within radio range are doing. You can join a move "
                           "only once a quorum of them (at least two) make it, and you never enter the danger zone near "
                           "the fire alone: you wait at its edge until another drone heads for the same place."),
    ("flock", "verified"): ("You can see only what your nearest neighbours within radio range are doing. Join a "
                            "neighbour only once it is working at a victim site, not while it is still heading there. "
                            "Stay close enough not to be isolated, and keep your own judgement rather than copying."),
    ("ant", "noentry"): ("Drones leave marks on the ground: every drone marks the cells it has searched, and a drone "
                         "that found victims can lay a trail of victim marks leading to them. Marks are reinforced by "
                         "every drone that adds to them and fade over time; you sense marks only near you and cannot "
                         "see who left them. A drone that finds no victim waiting where victim marks lead leaves a "
                         "no-entry mark that erases the victim marks there."),
}


def guide(org: RescueOrg) -> str:
    for (kind, flag), text in VARIANT_GUIDE.items():
        if org.kind == kind and getattr(org, flag):
            return text
    for (kind, flag), text in KNOCKOUT_GUIDE.items():
        if org.kind == kind and not getattr(org, flag):
            return text
    return GUIDE[org.kind]
