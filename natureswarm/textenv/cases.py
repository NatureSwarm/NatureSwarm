"""Case generator, document layout and ground-truth solver of the text-based team task (prereg_text_task.md).

A team of N agents sits on a ring and works on K = N cases (one per agent). In every case one of four suspects
committed a theft. The evidence about a case is six short documents in natural language, drawn from templates with
paraphrase variety:

  clue       a reliable record from the scene: the thief wore, carried or drove a distinctive item
  inventory  a reliable search or register record listing an item of each suspect; the clue item belongs to exactly two
             suspects, the culprit and a decoy
  alibi x 3  reliable records placing the decoy and the two other innocents elsewhere at the time of the crime
  mislead    what a person says (not reliable): either the culprit's own unconfirmed alibi ("claim") or an accusation of
             one of the three innocents that also clears the culprit ("accusation")

The union of the six documents determines the culprit by two independent paths: clue + inventory + the decoy's alibi
(join path), or the three alibis (elimination path). Every minimal sufficient set has three documents.

Layout (each agent holds exactly 6 documents: 2 of its own case and 2 of each ring neighbour's case). The documents of
case k are split into three pairs held by agents k-1, k and k+1 (local cases). In round(N / 8) antipodal pairs of cases
(k, k + N/2) ("far" cases; none with N = 4) the pair that agent k+1 would hold is swapped with the corresponding pair of
the partner case, so it lies N/2 - 1 steps away on the ring; that far pair always holds one of {clue, inventory} and one
of the two innocents' alibis that are not the decoy's, so neither path is complete within N/2 - 2 steps of home.

Names (first names and surnames), places and items are unique within a team, so every document belongs to exactly one
case and a reply can be read by full name, surname or first name. The generator is deterministic per (instance, N, team).

Clean variant (make_team(..., clean=True); prereg_text_task_clean.md). After the original study's results were seen, two
cues were found that the solver ignores (prereg_text_task.md A3): the unreliable statement always concerns the culprit,
and the inventory lists the clue item as the one item two suspects share. The clean variant removes both and changes
nothing else. It draws exactly the same main random stream as the default generator (same names, places, culprit, decoy,
clue item, clue and alibi records, statement kind and template, layout and far pairs; tested), and takes its own draws
from a second stream seeded by stable_seed(CLEAN_VERSION, instance, N, team). Two documents per case differ:
  inventory  the two innocents who are not the decoy share a second item of the same kind (the item drawn for the
             first of them), so the inventory lists two items, each shared by exactly two suspects, in random order
  statement  the same template, but about a suspect drawn at random: a claim is made by a random suspect (the culprit with
             probability 1/4); an accusation names a random suspect and clears a random other one (either is the culprit
             with probability 1/4). Innocents keep their reliable alibis, so a claim may contradict a record.
The default generator (clean=False) is byte-for-byte unchanged (tested against a fingerprint of every team of the study).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from natureswarm.natureenv.common import stable_seed

VERSION = "textenv-v1"
CLEAN_VERSION = "textenv-v1-clean"   # seeds the clean variant's own draws (the main stream stays VERSION's)
SIZES = [4, 8, 16, 32, 64]
INSTANCES = list(range(6))          # task instances 0-5: seeds 0-2 with two task sets each (instance = 2 * seed + set)
CASES_PER_INSTANCE = 64             # cases per instance and team size: 64 / N teams of N agents
DOCS_PER_CASE = 6
DOCS_PER_AGENT = 6

# ----------------------------------------------------------------------------- pools
FIRST = """Aaron Abel Ada Adele Adrian Agnes Aidan Aileen Alba Alden Alec Alfie Alma Alvin Amara Amos Anika Ansel Anton
Anya Arlo Arne Astrid Aubrey Aurora Axel Beatrix Bela Benedict Bianca Blair Boris Bram Brenna Bruno Calla Calvin
Camille Carmen Casper Cecil Cedric Celeste Chiara Clara Clement Colette Conrad Cora Cosmo Cyrus Dalia Damon Daphne Darius
Delia Dennis Dina Dorian Dora Edgar Edith Edmund Effie Elias Elin Eliza Ellis Elmer Elodie Emil Enzo Erin Esme Ezra Fabian
Faye Felix Fiona Floyd Freya Gael Gemma Gideon Gilda Greta Gus Hana Hector Heidi Henrik Hilda Hugo Ida Ignatius Ilse
Imogen Ingrid Ira Isak Ivo Jada Jago Jasper Jonah Josie Jude Juno Kai Kamila Karim Kasimir Keira Kenzo Kira Klaus
Lars Laszlo Leif Lena Leon Liesel Linus Lola Lorna Lucian Lydia Mabel Magnus Maia Malik Mara Marek Marius Matilda Mavis
Milo Mina Mira Moritz Nadia Nell Nico Nina Noor Nora Odette Olaf Omar Orla Oscar Otto Paloma Pavel 
Pia Piers Quentin Quinn Rafael Ramona Reuben Rhea Rocco Roisin Roman Rosa Rufus Sabine Sacha Saul Selma Silas Sofia Soren
Stella Sven Sylvie Tamsin Tariq Tess Thea Theo Tilda Tobias Tomas Ula Ulric Una Valentin Vera Vida Viggo Vilma Wanda
Wendel Willa Xander Xenia Yara Yusuf Zara Zeno Zelda Zora Anselm Basil Berit Cato Dagny Dmitri Elke Elsa Ferris Gunnar
Hedda Hollis Idris Ines Jorah Joss Kalle Kirsi Lorcan Lotte Maren Mattias Nils Nuala Ottilie Petra Ronan Rune Senna Signe
Tiago Tove Ulla Wilma Yvette Zofia Ambrose Bettina Corin Della Eamon Flora Gisela Halvard Isolde Jarek Konrad Liv Marit
Nestor Oona Perrin Rosalind Stellan Tycho Vesna Wolfram Ysolde Zeke Albin Brigid Desmond Elspeth Fintan Gwen Hamish
Inga Jens Kester Leopold Morven Niamh Oriel Philippa Ragnar Saskia Torin Unni Verity Wynn""".split()

_SUR_PRE = ("Ash Brook Cal Dun Elm Fair Gar Hal Ings Kel Lang Mar Nor Oak Pen Ram Stan Thorn Wex Bran Crow Dal Fen "
            "Glen Hart Lind Mor Pres Red Shel Tal Wyn Bel Cor Hol Kirk Rad Sel Wick Ald").split()
_SUR_SUF = "ford well ton by ley wood more ham worth stone field mere dale croft wick".split()
SURNAMES = [p + s for p in _SUR_PRE for s in _SUR_SUF]

PLACE_NAMES = ("Harbour Linden Copper-Lane Elm-Street Riverside Kingsway Foundry North-Gate Willow Marsh-Road Abbey "
               "Quayside Beacon Hillcrest Station-Road Orchard Market-Square Canal Bridge-Street Old-Mill Chapel-Row "
               "Juniper Ferry-Lane Castle-Hill Weaver's Lantern Granary Saltmarsh Bell-Tower Rookery Tanner's Cobble-Yard "
               "Larkspur Silverton Meadowbank Pier Thistle Wharf Garnet Oakhill Fountain-Square Mill-Race Highgate").split()
VENUES = ("Museum Gallery Bakery Pharmacy Jewellers Library Bookshop Post-Office Antique-Shop Florist Pawnshop Bike-Shop "
          "Music-Shop Toy-Shop Cafe Watchmakers Framing-Studio Delicatessen Pottery Wine-Merchant").split()
STOLEN = ["a silver carriage clock", "the till's takings", "a painting by a local artist",
          "a collection of rare coins", "two laptops", "a jade figurine", "a box of vintage watches",
          "the club's silver trophy", "a first edition of a famous novel", "a diamond brooch", "a vintage guitar",
          "a set of antique maps", "a crate of rare wine", "a pearl necklace", "a gold pocket watch",
          "a signed football shirt", "a bronze statuette", "a stamp album", "a sapphire ring", "the safe's cash box"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
COLOURS = "red navy mustard green grey black white orange purple brown beige teal maroon yellow".split()
# item category: (objects, phrase in a clue record, trace in a forensic record)
CATEGORIES = {
    "garment": ("raincoat wool-coat hooded-jacket scarf leather-jacket parka fleece cardigan trench-coat puffer-jacket "
                "flat-cap beanie".split(), "wearing {a}", "fibres from {a} were caught on the broken window latch"),
    "bag": ("backpack holdall duffel-bag briefcase tote-bag sports-bag satchel rucksack".split(), "carrying {a}",
            "threads from {a} were found on the forced display case"),
    "tool": ("crowbar bolt-cutters screwdriver hammer wrench chisel pry-bar hacksaw".split(), "carrying {a}",
             "the marks on the forced lock were made with {a}"),
    "vehicle": ("delivery-van estate-car scooter pickup-truck hatchback motorbike camper-van minibus".split(),
                "driving away in {a}", "flakes of paint from {a} were left on the gatepost"),
    "shoe": ("hiking-boots trainers work-boots wellingtons loafers cowboy-boots".split(), "wearing {a}",
             "the footprints by the back door were made by {a}"),
}
HOSPITALS = ["St Mary's Hospital", "the County Infirmary", "Northfield General", "the Riverside Clinic"]
WORKPLACES = ["the bottling plant", "the airport cargo depot", "the city bakery's kitchen", "the parcel sorting centre",
              "the bus depot", "the printing works", "the cold-storage warehouse", "the call centre on Dock Road"]
STATIONS = ["Central Station", "Westbrook station", "the harbour terminal", "Eastgate station"]
TOWNS = ["Kelsham", "Ardmore", "Brightwater", "Pebble Bay", "Fallowfield", "Greystone", "Hollins Cross", "Marbury"]
GYMS = ["the Pulse fitness club", "the Ironworks gym", "the leisure centre", "the climbing hall on Mill Street"]
THEATRES = ["the Grand Theatre", "the Odeon cinema", "the Playhouse", "the concert hall"]
PUBS = ["the Red Lion", "the Anchor", "the Crown and Feathers", "the Blue Boar", "the Ship Inn", "the Plough"]


def _w(s: str) -> str:
    return s.replace("-", " ")


def article(phrase: str) -> str:
    if phrase.startswith("size "):
        return phrase                                          # "size 44 hiking boots" takes no article
    return ("an " if phrase[0] in "aeiou" else "a ") + phrase


def clock(minutes: int) -> str:
    """minutes after midnight -> '9:30 pm'"""
    m = minutes % (24 * 60)
    h, mm = divmod(m, 60)
    suf = "am" if h < 12 else "pm"
    h12 = h % 12 or 12
    return f"{h12}:{mm:02d} {suf}" if mm else f"{h12} {suf}"


# ----------------------------------------------------------------------------- data
@dataclass
class Case:
    idx: int                         # 0-based index in the team; displayed as idx + 1
    place: str
    stolen: str
    day: str
    minutes: int                     # time of the crime (minutes after midnight)
    suspects: list                   # full names in roster order (shuffled)
    culprit: int                     # index into suspects
    decoy: int                       # innocent who shares the clue item
    others: list                     # the two other innocents
    category: str
    item: str                        # the clue item (without article)
    items: dict                      # suspect index -> item phrase (without article)
    mislead: str                     # "claim" or "accusation"
    accused: Optional[int] = None    # accusation: the suspect accused (default generator: an innocent)
    far: bool = False
    subject: Optional[int] = None    # whom the statement favours: the claimant, or the person the accusation clears
                                     # (default generator: always the culprit; clean variant: a random suspect)

    @property
    def number(self) -> int:
        return self.idx + 1

    @property
    def time(self) -> str:
        return clock(self.minutes)

    def roster_line(self) -> str:
        return (f"Case {self.number}: the theft of {self.stolen} from {self.place} on {self.day} at about {self.time}. "
                f"Suspects: {', '.join(self.suspects)}.")


@dataclass
class Doc:
    id: int
    case: int
    kind: str                        # clue, inventory, alibi, claim, accusation
    text: str
    reliable: bool
    alibi: Optional[int] = None      # alibi: the suspect it clears
    holder: int = -1                 # agent holding it
    far: bool = False                # part of a far pair
    mentions: list = field(default_factory=list)


@dataclass
class Team:
    n: int
    inst: int
    team: int
    seed: int
    cases: list
    docs: list
    clean: bool = False

    def held(self, agent: int) -> list:
        return [d for d in self.docs if d.holder == agent]

    def case_docs(self, k: int) -> list:
        return [d for d in self.docs if d.case == k]


# ----------------------------------------------------------------------------- templates
def _alibi_text(rng, name, first, day, t1, t2):
    T = [
        lambda: f"Hospital records show that {name} was in the emergency ward of {rng.choice(HOSPITALS)} from {t1} until {t2} on {day}.",
        lambda: f"The night-shift log at {rng.choice(WORKPLACES)} has {name} clocked in from {t1} to {t2} on {day}, and the door camera shows nobody leaving in between.",
        lambda: f"{name}'s train ticket was scanned at {rng.choice(STATIONS)} at {t1} on {day}; the rail company's records show that train did not reach {rng.choice(TOWNS)} until {t2}.",
        lambda: f"Card records put {name} in a restaurant in {rng.choice(TOWNS)}, an hour's drive from the scene, with payments at {t1} and again at {t2} on {day}.",
        lambda: f"A police custody record shows {name} held at {rng.choice(TOWNS)} police station after a traffic stop, from {t1} until {t2} on {day}.",
        lambda: f"The entry system of {rng.choice(GYMS)} logged {name} in at {t1} and out at {t2} on {day}, and its cameras show {first} there the whole time.",
        lambda: f"Phone records show {name}'s phone on a video call from {rng.choice(TOWNS)}, far from the scene, between {t1} and {t2} on {day}.",
        lambda: f"The ticket scanner at {rng.choice(THEATRES)} logged {name} in at {t1} on {day}, and the exit camera shows {first} leaving only at {t2}.",
    ]
    return rng.choice(T)()


def _clue_text(rng, place, day, time, cat, a):
    verb, trace = CATEGORIES[cat][1].format(a=a), CATEGORIES[cat][2].format(a=a)
    T = [
        lambda: f"Camera footage from {place} on {day} shows the thief, face hidden, {verb} at {time}.",
        lambda: f"The forensic report on the break-in at {place} states that {trace}.",
        lambda: f"A traffic camera near {place} recorded the intruder {verb} a few minutes after {time} on {day}.",
        lambda: f"Lab results from {place}: {trace}.",
        lambda: f"Footage from a doorbell camera opposite {place} shows the burglar {verb} just before {time} on {day}.",
        lambda: f"The scene report from {place} notes that {trace}, and the alarm log puts the break-in at {time}.",
    ]
    return rng.choice(T)()


def _inventory_text(rng, cat, pair, rest, item, items):
    x, y = pair
    z, w = rest
    A = article(item)
    az, aw = article(items[z]), article(items[w])
    if cat == "vehicle":
        T = [
            lambda: f"The vehicle register lists {A} for both {x} and {y}, {az} for {z} and {aw} for {w}.",
            lambda: f"According to the licensing records, {z} drives {az}, {w} {aw}, and {x} and {y} each own {A}.",
            lambda: f"Registration records for the four suspects: {w} keeps {aw}, {x} and {y} both have {A}, and {z} has {az}.",
        ]
    else:
        T = [
            lambda: f"Searches of the four suspects' homes found {A} at both {x}'s and {y}'s; at {z}'s officers found {az}, and at {w}'s {aw}.",
            lambda: f"Search report: {x} and {y} each own {A}. {z} owns {az} and {w} owns {aw}.",
            lambda: f"The search team logged {az} at {z}'s flat, {A} at both {x}'s and {y}'s, and {aw} at {w}'s.",
            lambda: f"Officers searched every suspect's home: {w} keeps {aw}, {x} and {y} both have {A}, and {z} has {az}.",
        ]
    return rng.choice(T)()


def _inventory_text_clean(rng, cat, pair1, item1, pair2, item2):
    """Clean variant: two items, each shared by exactly two suspects (pair order and order within a pair are random)."""
    x, y = pair1
    z, w = pair2
    A, B = article(item1), article(item2)
    if cat == "vehicle":
        T = [
            lambda: f"The vehicle register lists {A} for both {x} and {y}, and {B} for both {z} and {w}.",
            lambda: f"According to the licensing records, {x} and {y} each own {A}, and {z} and {w} each drive {B}.",
            lambda: f"Registration records for the four suspects: {x} and {y} both have {A}, and {z} and {w} both keep {B}.",
        ]
    else:
        T = [
            lambda: f"Searches of the four suspects' homes found {A} at both {x}'s and {y}'s, and {B} at both {z}'s and {w}'s.",
            lambda: f"Search report: {x} and {y} each own {A}. {z} and {w} each own {B}.",
            lambda: f"The search team logged {A} at both {x}'s and {y}'s flats, and {B} at both {z}'s and {w}'s.",
            lambda: f"Officers searched every suspect's home: {x} and {y} both have {A}, and {z} and {w} both keep {B}.",
        ]
    return rng.choice(T)()


def _claim_text(rng, c, cfirst, place, day, t1, t2):
    T = [
        lambda: f"{c} told officers that {cfirst} spent the whole of {day} evening at a friend's flat and never went near {place}.",
        lambda: f"{c} insists on having been at the quiz night at {rng.choice(PUBS)} until closing time on {day}; nobody there has been asked yet.",
        lambda: f"{c}'s brother says {cfirst} was with him all evening on {day}, from well before {t1} until after {t2}.",
        lambda: f"In a written statement, {c} says {cfirst} was at home watching a film from {t1} until after {t2} on {day}.",
        lambda: f"{c} claims to have been at {rng.choice(PUBS)} with friends from {t1} until well after {t2} on {day}.",
    ]
    return rng.choice(T)()


def _accusation_text(rng, x, c, cfirst, place, day, time):
    T = [
        lambda: f"An anonymous caller told the station that {x} broke into {place} and that {c} had nothing to do with it.",
        lambda: f"{x}'s former business partner is certain that {x} did it, and says {c} was nowhere near {place} on {day}.",
        lambda: f"A neighbour of {c} swears {cfirst} was home all evening on {day} and says {x} has been bragging about the job.",
        lambda: f"A tip-off by email claims {x} was seen outside {place} at {time} on {day}, and that {c} is being framed.",
    ]
    return rng.choice(T)()


# ----------------------------------------------------------------------------- generator
def team_seed(inst: int, n: int, team: int) -> int:
    return stable_seed(VERSION, inst, n, team)


def far_count(n: int) -> int:
    """number of antipodal pairs of far cases: round(N / 8) (0 with N = 4)"""
    return int(round(n / 8)) if n >= 8 else 0


def clean_seed(inst: int, n: int, team: int) -> int:
    return stable_seed(CLEAN_VERSION, inst, n, team)


def make_team(n: int, inst: int, team: int, clean: bool = False) -> Team:
    """One team. clean=False: the registered generator (prereg_text_task.md), unchanged. clean=True: the clean variant
    (prereg_text_task_clean.md): the same main random stream, with the inventory and the statement redrawn from a second
    stream so that neither names the culprit more often than chance."""
    if n < 4 or n % 2:
        raise ValueError("N must be even and at least 4")
    seed = team_seed(inst, n, team)
    rng = random.Random(seed)
    rng2 = random.Random(clean_seed(inst, n, team)) if clean else None
    firsts = rng.sample(FIRST, 4 * n)
    surs = rng.sample(SURNAMES, 4 * n)
    places = rng.sample([f"the {_w(p)} {_w(v)}" for p in PLACE_NAMES for v in VENUES], n)
    pool = {c: [f"{col} {_w(o)}" if c != "shoe" else None for col in COLOURS for o in objs]
            for c, (objs, _, _) in CATEGORIES.items()}
    pool["shoe"] = [f"size {sz} {_w(o)}" for sz in range(37, 47) for o in CATEGORIES["shoe"][0]]
    for c in pool:
        rng.shuffle(pool[c])
    cats = list(CATEGORIES)
    far_pairs = rng.sample(range(n // 2), far_count(n))
    far = set(far_pairs) | {k + n // 2 for k in far_pairs}
    cases, docs = [], []
    for k in range(n):
        names = [f"{firsts[4 * k + j]} {surs[4 * k + j]}" for j in range(4)]
        culprit, decoy, o1, o2 = rng.sample(range(4), 4)
        cat = rng.choice([c for c in cats if len(pool[c]) >= 3])
        item, i1, i2 = pool[cat].pop(), pool[cat].pop(), pool[cat].pop()
        items = {culprit: item, decoy: item, o1: i1, o2: i2}
        if clean:
            items = {culprit: item, decoy: item, o1: i1, o2: i1}     # the other two innocents share a second item
        minutes = rng.choice(range(18 * 60, 22 * 60 + 1, 15))
        mislead = rng.choice(["claim", "accusation"])
        accused = rng.choice([decoy, o1, o2]) if mislead == "accusation" else None
        subject = culprit
        if clean:                                                    # whom the statement concerns: chance only
            if mislead == "claim":
                subject = rng2.randrange(4)
            else:
                accused, subject = rng2.sample(range(4), 2)
        cs = Case(idx=k, place=places[k], stolen=rng.choice(STOLEN), day=rng.choice(DAYS), minutes=minutes,
                  suspects=names, culprit=culprit, decoy=decoy, others=[o1, o2], category=cat, item=item, items=items,
                  mislead=mislead, accused=accused, far=k in far, subject=subject)
        cases.append(cs)
        first = {j: names[j].split()[0] for j in range(4)}
        mk = []

        def add(kind, text, reliable, alibi=None, mentions=()):
            mk.append(Doc(id=-1, case=k, kind=kind, text=text, reliable=reliable, alibi=alibi, mentions=list(mentions)))

        add("clue", _clue_text(rng, cs.place, cs.day, cs.time, cat, article(item)), True)
        pair = [names[culprit], names[decoy]]
        rng.shuffle(pair)
        rest = [names[o1], names[o2]]
        rng.shuffle(rest)
        inv = _inventory_text(rng, cat, pair, rest, item, {names[j]: items[j] for j in range(4)})
        if clean:                                   # the main stream advanced exactly as above; this text replaces it
            p1, p2 = [names[culprit], names[decoy]], [names[o1], names[o2]]
            rng2.shuffle(p1)
            rng2.shuffle(p2)
            groups = [(p1, item), (p2, i1)]
            rng2.shuffle(groups)
            inv = _inventory_text_clean(rng2, cat, groups[0][0], groups[0][1], groups[1][0], groups[1][1])
        add("inventory", inv, True, mentions=range(4))
        for j in (decoy, o1, o2):
            t1 = minutes - rng.choice([30, 45, 60, 75, 90, 120])
            t2 = min(minutes + rng.choice([30, 45, 60, 90, 120, 150]), 23 * 60 + 45)
            add("alibi", _alibi_text(rng, names[j], first[j], cs.day, clock(t1), clock(t2)), True, alibi=j,
                mentions=[j])
        if mislead == "claim":
            t1 = minutes - rng.choice([60, 90, 120])
            t2 = min(minutes + rng.choice([60, 90, 120]), 23 * 60 + 45)
            st = rng.getstate()
            txt = _claim_text(rng, names[culprit], first[culprit], cs.place, cs.day, clock(t1), clock(t2))
            if clean:                               # the same template and draws, about the random subject
                r_ = random.Random()
                r_.setstate(st)
                txt = _claim_text(r_, names[subject], first[subject], cs.place, cs.day, clock(t1), clock(t2))
            add("claim", txt, False, mentions=[subject])
        else:
            st = rng.getstate()
            txt = _accusation_text(rng, names[accused], names[culprit], first[culprit], cs.place, cs.day, cs.time)
            if clean:
                r_ = random.Random()
                r_.setstate(st)
                txt = _accusation_text(r_, names[accused], names[subject], first[subject], cs.place, cs.day, cs.time)
            add("accusation", txt, False, mentions=[accused, subject])
        # split into three pairs held by agents k-1, k, k+1; for a far case the third pair is the far pair
        if cs.far:
            a = rng.choice([0, 1])                                    # clue (0) or inventory (1)
            alibis = [d for d in mk if d.kind == "alibi" and d.alibi in (o1, o2)]
            b = rng.choice(alibis)
            far_pair = [mk[a], b]
            rest_docs = [d for d in mk if d is not mk[a] and d is not b]
            rng.shuffle(rest_docs)
            pairs = [rest_docs[0:2], rest_docs[2:4], far_pair]
        else:
            order = mk[:]
            rng.shuffle(order)
            pairs = [order[0:2], order[2:4], order[4:6]]
        for p, off in zip(pairs, (-1, 0, 1)):
            for d in p:
                d.holder = (k + off) % n
                d.far = cs.far and off == 1
        docs.extend(mk)
    # far cases: the pair of case k at agent k+1 and the pair of its partner k' = k + N/2 at k'+1 change places
    for k in far_pairs:
        kp = k + n // 2
        for d in docs:
            if d.far and d.case == k:
                d.holder = (kp + 1) % n
            elif d.far and d.case == kp:
                d.holder = (k + 1) % n
    for i, d in enumerate(docs):
        d.id = i
    return Team(n=n, inst=inst, team=team, seed=seed, cases=cases, docs=docs, clean=clean)


def teams_for(n: int, inst: int) -> list:
    """the 64 / N teams of an instance at size N (team indices)"""
    return list(range(CASES_PER_INSTANCE // n))


# ----------------------------------------------------------------------------- truth
def consistent(case: Case, docs: list) -> set:
    """Suspects consistent with the reliable documents of `case` among `docs` (unreliable ones carry no weight)."""
    own = [d for d in docs if d.case == case.idx and d.reliable]
    alive = set(range(4)) - {d.alibi for d in own if d.kind == "alibi"}
    kinds = {d.kind for d in own}
    if "clue" in kinds and "inventory" in kinds:
        alive &= {j for j in range(4) if case.items[j] == case.item}
    return alive


def sufficient(case: Case, docs: list) -> bool:
    return consistent(case, docs) == {case.culprit}


def ring_dist(a: int, b: int, n: int) -> int:
    d = abs(a - b) % n
    return min(d, n - d)


def visible(team: Team, agent: Optional[int], radius: Optional[int]) -> list:
    """Documents an agent reads: radius None = every document (coordinator, board); otherwise the documents held by
    agents within `radius` steps on the ring (0 = its own)."""
    if radius is None or agent is None:
        return list(team.docs)
    return [d for d in team.docs if ring_dist(d.holder, agent, team.n) <= radius]
