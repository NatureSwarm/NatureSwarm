"""Group-level selection with a frontier model (pre-registered in registrations/prereg_evo_span.md).

Does group-level selection adapt a team's organization to the model that runs it? The evolution-across-regimes study
(rescueenv/evo_regimes.py, registrations/prereg_evo_regimes.md) selected whole teams by team score with Gemini 2.5
Flash-Lite and lost every central genome. This study runs the same genome, mutation, stratified start, selection and
number of generations in one new regime, with two models: Gemini 2.5 Flash-Lite (whose coordinator falls behind
decentralized drones from about 8 to 9 drones in the span-of-control study) and Gemini 4 Argon (whose coordinator stayed
ahead up to 128 drones in check A of the strong checks).

R3: the span-of-control world of rescueenv/span.py, simple type, with 16 drones in two districts (each district a
standard world of rescue-clustered with its own base and 8 drones), with the span study's settings: the drones' standard
radio (12 cells, multi-hop, instantaneous and lossless), the base station network reaching every drone (base_reach) and
the coordinators' reply budget of 2,000 + 40 tokens per idle drone (coord_floor = 2000). It is regime R1 of the evolution
study with 16 drones instead of 64, built by the same code (rescueenv/evo_regimes.py make: kind "span").

register() adds R3 to rescueenv/evo_regimes.py's REGIMES, TRAIN_SEEDS_PER_GEN and HELDOUT_SEEDS. It adds new keys only:
R0, R1, R2, REGIME_ORDER, LINES and every other name of that module keep their values, and the file keeps its
registered bytes (tests/test_evo_span.py), so the stored episodes of the earlier studies still reproduce. Importing this
module changes nothing; the runner and the analysis call register().

Lines: 0 and 1 for each model. A line index fixes the stratified start, the mutation random numbers and the training
seeds (rescueenv/evo_regimes.py line_rng and train_seeds), so line k of Gemini 2.5 Flash-Lite and line k of Gemini 4
Argon start from the same ten genomes and meet the same training seeds; only the model differs (common random numbers).

Held-out seeds: 400-409 (never used by any RescueEnv study before this one). Gemini 2.5 Flash-Lite runs on all ten;
Gemini 4 Argon on the first ARGON_HELDOUT (5; 4 or 3 under the budget rule of the pre-registration).
"""
from __future__ import annotations

from types import SimpleNamespace

from . import evo_regimes as E

REGIME = "R3"
R3 = SimpleNamespace(name="R3", kind="span", world="simple", n=16, label="16 drones (two districts)")
TRAIN_SEEDS = 1                         # per genome and generation (one 16-drone world holds two district worlds)
HELDOUT = list(range(400, 410))         # never used by any RescueEnv study before this one
ARGON_HELDOUT = 5                       # Argon runs on HELDOUT[:ARGON_HELDOUT] (budget rule: 5, 4 or 3)
PILOT_SEED = 910                        # pilot only (not a training or held-out seed; unused before)

FLASH = "gemini-2.5-flash-lite"
ARGON = "or/google/gemini-4-argon"      # OpenRouter google/gemini-4-argon
ARGON_PRICE = (2.0, 10.0)               # US$ per million input / output tokens (reasoning billed as output)
MODELS = (FLASH, ARGON)
MLABEL = {FLASH: "Gemini 2.5 Flash-Lite", ARGON: "Gemini 4 Argon"}
MSHORT = {FLASH: "Flash-Lite", ARGON: "Argon"}
LINES = (0, 1)
ARGON_DRONE_BUDGET = 2000               # reply budget of Argon's calls (visible and reasoning), as the competent-centre
                                        # study's Argon threshold drones; the coordinators keep the span rule


def contact_mosaic() -> dict:
    """Mosaic with neighbour-only relay (records pass only between drones in direct radio range): the named Mosaic
    with relay = contact, mosaic-11101-con-f0 (the information-load study's design)."""
    return dict(E.NAMED["mosaic"], mos_relay="contact")


# held-out designs (named): the coordinator, threshold drones (threshold2), the hand-made Mosaic (network relay) and
# neighbour-only Mosaic with both models; the other named designs with Gemini 2.5 Flash-Lite only (inexpensive)
CORE = ("coordinator", "threshold2", "mosaic", "mosaic-contact")
DECENTRAL_NAMED = ("threshold2", "mosaic", "mosaic-contact")       # E3's comparators
NAMED_LABEL = dict(E.NAMED_LABEL, **{"mosaic-contact": "neighbour-only Mosaic"})


def named_genomes() -> dict:
    """{name: genome}: the seven named designs and neighbour-only Mosaic."""
    return dict(E.NAMED, **{"mosaic-contact": contact_mosaic()})


def heldout_named(model: str) -> list:
    return list(CORE) if model == ARGON else list(E.NAMED) + ["mosaic-contact"]


def heldout_seeds(model: str, argon_seeds: int = ARGON_HELDOUT) -> list:
    return HELDOUT[:argon_seeds] if model == ARGON else list(HELDOUT)


KEY_NAME = {E.key(g): n for n, g in named_genomes().items()}


def label(g_or_key) -> str:
    k = g_or_key if isinstance(g_or_key, str) else E.key(g_or_key)
    return NAMED_LABEL[KEY_NAME[k]] if k in KEY_NAME else k


def register():
    """Add R3 to rescueenv/evo_regimes.py (new keys only; idempotent)."""
    for d, v in ((E.REGIMES, R3), (E.TRAIN_SEEDS_PER_GEN, TRAIN_SEEDS), (E.HELDOUT_SEEDS, HELDOUT)):
        if REGIME in d and d[REGIME] != v:
            raise RuntimeError(f"{REGIME} is already registered with other settings")
        d[REGIME] = v
    return E.REGIMES[REGIME]
