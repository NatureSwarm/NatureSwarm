"""The span-of-control law: fit it on small teams, predict larger ones (no model, no key, about one second).

    python examples/fit_span_law.py

D(N) is the coordinator's fraction of victims rescued minus that of the best decentralized design with N drones.
The law D(N) = D_8 - beta * log2(N / 8) is fitted on teams of 8, 16 and 32 drones only. N* is the team size from
which the law puts the coordinator behind. The points are the paper's (natureswarm/data/span_law_points.csv).
"""
from natureswarm import law

points = law.paper_points()                       # {model: {N: D(N)}}, from the paper's results
print(f"{'model':24s} {'D_8':>7s} {'beta':>7s} {'N*':>11s}   {'predicted D(128)':>17s} {'observed':>9s}")
for model, d in points.items():
    sizes = sorted(d)
    f = law.fit(sizes, [d[n] for n in sizes])     # uses the sizes up to 32 drones
    print(f"{model:24s} {f.D8:+7.3f} {f.beta:+7.3f} {law.describe_nstar(f.n_star, f.n_star_kind):>11s}   "
          f"{f.predict(128):+17.3f} {d[128]:+9.3f}")

tests = [t for row in law.backtest(points) for t in row["tests"]]
print(f"\nTeams of 64 and 128 drones, never used in a fit: {sum(t['inside'] for t in tests)} of {len(tests)} observed values lie "
      "inside the law's 95% prediction interval.")

# your own measurements: the coordinator's advantage with 8, 16 and 32 agents
mine = law.fit([8, 16, 32], [0.06, 0.03, -0.01])
lo, hi = mine.interval(128)
print(f"Own numbers (0.06, 0.03, -0.01 at 8, 16, 32 agents): N* = {mine.n_star:.0f} agents; "
      f"predicted D(128) = {mine.predict(128):+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("What to expect: seven fitted lines, 12 of 14 larger teams inside the interval (the paper's count, 15 of 17, adds "
      "teams of up to 1,024 drones and two more models) and a prediction for your own three numbers.")
