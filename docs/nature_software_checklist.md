# Code and software submission checklist

Nature Portfolio journals ask that code submitted with a manuscript comes with the items below (the "Code and
software submission checklist"). This page says where the repository answers each one.

| Checklist item | Where it is answered |
|---|---|
| **1. System requirements** | |
| All software dependencies and operating systems, with version numbers | [README, System requirements](../README.md#system-requirements): Python, NumPy, SciPy, requests; `pyproject.toml` gives the minimum versions |
| Versions the software has been tested on | [README, System requirements](../README.md#system-requirements): the table of tested versions; `.github/workflows/tests.yml` runs Python 3.12 and 3.13 |
| Any required non-standard hardware | none: no GPU, and no key for the demo and the smoke runs; stated in the README |
| **2. Installation guide** | |
| Instructions | [README, Installation](../README.md#installation): one command |
| Typical install time on a normal desktop computer | [README, Installation](../README.md#installation): measured times for the source and the wheel install |
| **3. Demo** | |
| Instructions to run on data | [README, Quick start](../README.md#quick-start) and [Check before you run](../README.md#check-before-you-run); `examples/` |
| Expected output | printed in the README under each command; `examples/expected/*.txt` holds the full output of every example, and `tests/test_examples.py` compares them |
| Expected run time for the demo on a normal desktop computer | given with each command in the README (seconds); smoke runs of all eleven experiments in the table of [Reproducing the paper](../README.md#reproducing-the-paper) |
| **4. Instructions for use** | |
| How to run the software on your data | [README, Evaluation modes](../README.md#evaluation-modes), [`evaluation.md`](evaluation.md): every test bed, design, team size, disruption and model; [`customization.md`](customization.md): your own design, mission or model |
| Reproduction instructions (optional, encouraged) | [`REPRODUCE.md`](../REPRODUCE.md): every figure and table mapped to a command, with models, seeds, episode counts and the cost of the original study; `configs/` holds the grid of each experiment |
| **Further items** | |
| Source code | this repository; the environments are the code that produced the results, with only import lines and docstring headers changed (`tests/test_golden.py` pins 660 episodes against that code) |
| Licence | [`LICENSE`](../LICENSE) (MIT) |
| A way to cite the code | [`CITATION.cff`](../CITATION.cff); the README gives the BibTeX entry |
| Link to an open-source repository | <https://github.com/NatureSwarm/NatureSwarm> |
| A persistent identifier (DOI) for the released version | to be minted from the tagged release 1.0.0 at an archive such as Zenodo; none has been assigned yet, and none is stated in this repository |
| Pseudocode or description of the algorithms | the paper's Methods; [`designs.md`](designs.md) (every design and its natural source), [`environments.md`](environments.md) |
| Data needed by the code | shipped in `natureswarm/data/` (the D(N) points of the span law, padding text and lengths, the summary of the harder missions); recorded episodes in `viewer/traces/`. The episode records behind the figures are part of the data deposit named in the paper's Data availability statement. |
