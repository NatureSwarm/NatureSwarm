"""RescueEnv: drone search and rescue after an earthquake, for testing how organizational principles from animal
collectives organize teams of language-model drones.

A disaster area of 35 x 35 cells around a base station holds rubble, victim sites (clusters and single victims,
some trapped and needing two drones at once) and, in most missions, a fire that spreads over time. Drones fly a
few cells per tick, sense victims within a small radius, return to base when their battery runs low, and can talk
only within a limited radio range. Language-model decisions happen only at decision points (start, after a
search, on finding victims, after clearing a site, ...) and choose among numbered options.

Organizations (each defined by the information it lets flow plus one short instruction): solitary, bee (with
honeybee stop signals), ant, flock, hierarchy and broadcast as in NatureEnv, and five new designs: threshold
(response-threshold division of labour), wolf (pack role differentiation), school (fish-school quorum response),
slime (slime-mould adaptive network) and firefly (synchronized intermittent broadcasting under a message budget),
plus mechanism knockouts (rescueenv/orgs.py).

Decision points: the start, a full battery at base, finding a new victim site, a site with nobody left waiting (or
nothing this drone can do there for five ticks), the end of a 12-tick search segment or of an area, the end of a
mark trail, a relay hold or a wait, and a blocked path. Everything else (flight, sweeping, rescue work, forced
returns) is automatic. Runner: python -m natureswarm.rescueenv.run; analysis: scripts/rescue_analysis.py.

Robustness missions (false reports, radio loss, base failure, 16 and 32 drones; rescueenv/missions.py ROBUST_MISSIONS)
and four iterated designs (bee-verify, school-strict, flock-verified, ant-noentry) are pre-registered in
registrations/prereg_rescue_robustness.md and analysed by scripts/rescue_robustness.py.
"""
