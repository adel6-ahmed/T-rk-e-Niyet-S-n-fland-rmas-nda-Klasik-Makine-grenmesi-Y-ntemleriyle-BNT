"""Known/unknown split generation for the three regimes.

R1 random          : unknown intent set drawn uniformly from all C(N, U) subsets.
R2 scenario-holdout: unknowns = union of whole scenarios whose sizes sum to U,
                     drawn uniformly from all such scenario subsets.
R3 sibling-holdout : every scenario keeps >= 1 known intent, so every unknown has
                     a known sibling; drawn uniformly from all such intent subsets
                     (exact sampling by dynamic programming over scenarios).

All draws are deterministic given the seed, and the 10 sets per cell are distinct.
"""
from __future__ import annotations

import random
from math import comb

Taxonomy = dict[str, list[str]]  # scenario -> intents


def n_unknown(n_intents: int, known_ratio: float) -> int:
    k = round(n_intents * known_ratio)
    return n_intents - k


# ---------- R1 ----------
def sample_r1(tax: Taxonomy, u: int, rng: random.Random) -> frozenset[str]:
    intents = sorted(i for v in tax.values() for i in v)
    return frozenset(rng.sample(intents, u))


# ---------- R2 ----------
def r2_solutions(tax: Taxonomy, u: int) -> list[frozenset[str]]:
    """All scenario subsets whose intent counts sum exactly to u (as scenario sets)."""
    scen = sorted(tax)
    sizes = [len(tax[s]) for s in scen]
    sols: list[frozenset[str]] = []

    def rec(i: int, remaining: int, chosen: list[str]) -> None:
        if remaining == 0:
            sols.append(frozenset(chosen))
            return
        if i == len(scen) or remaining < 0:
            return
        rec(i + 1, remaining - sizes[i], chosen + [scen[i]])
        rec(i + 1, remaining, chosen)

    rec(0, u, [])
    return sols


def scenarios_to_intents(tax: Taxonomy, scenarios: frozenset[str]) -> frozenset[str]:
    return frozenset(i for s in scenarios for i in tax[s])


# ---------- R3 ----------
def r3_count(tax: Taxonomy, u: int) -> int:
    """Number of intent subsets of size u that leave >= 1 known intent per scenario."""
    dp = [1] + [0] * u
    for s in sorted(tax):
        n = len(tax[s])
        new = [0] * (u + 1)
        for tot in range(u + 1):
            if dp[tot]:
                for k in range(0, min(n - 1, u - tot) + 1):
                    new[tot + k] += dp[tot] * comb(n, k)
        dp = new
    return dp[u]


def sample_r3(tax: Taxonomy, u: int, rng: random.Random) -> frozenset[str]:
    scen = sorted(tax)
    sizes = [len(tax[s]) for s in scen]
    m = len(scen)
    # suffix[i][t] = weighted number of ways to place t unknowns in scenarios i..m-1
    suffix = [[0] * (u + 1) for _ in range(m + 1)]
    suffix[m][0] = 1
    for i in range(m - 1, -1, -1):
        for t in range(u + 1):
            suffix[i][t] = sum(comb(sizes[i], k) * suffix[i + 1][t - k] for k in range(0, min(sizes[i] - 1, t) + 1))
    if suffix[0][u] == 0:
        raise ValueError("R3 infeasible for this u")
    chosen: list[str] = []
    t = u
    for i in range(m):
        weights = [comb(sizes[i], k) * suffix[i + 1][t - k] for k in range(0, min(sizes[i] - 1, t) + 1)]
        k = _weighted_choice(weights, rng)
        chosen += rng.sample(tax[scen[i]], k)
        t -= k
    return frozenset(chosen)


def _weighted_choice(weights: list[int], rng: random.Random) -> int:
    total = sum(weights)
    r = rng.randrange(total)  # exact for big ints
    acc = 0
    for idx, w in enumerate(weights):
        acc += w
        if r < acc:
            return idx
    raise AssertionError


# ---------- driver ----------
def generate_cell(tax: Taxonomy, regime: str, known_ratio: float, n_splits: int, seed: int) -> list[dict]:
    """Return up to n_splits distinct split specs for one (regime, ratio) cell."""
    all_intents = sorted(i for v in tax.values() for i in v)
    u = n_unknown(len(all_intents), known_ratio)
    rng = random.Random(seed)
    specs: list[dict] = []
    seen: set[frozenset[str]] = set()

    if regime == "R2":
        sols = sorted(r2_solutions(tax, u), key=lambda s: sorted(s))
        picks = sols if len(sols) <= n_splits else rng.sample(sols, n_splits)
        n_feasible = len(sols)
        unknown_sets = [(scenarios_to_intents(tax, p), sorted(p)) for p in picks]
    else:
        n_feasible = comb(len(all_intents), u) if regime == "R1" else r3_count(tax, u)
        sampler = sample_r1 if regime == "R1" else sample_r3
        unknown_sets = []
        attempts = 0
        while len(unknown_sets) < min(n_splits, n_feasible):
            attempts += 1
            if attempts > 10_000:
                raise RuntimeError("could not draw enough distinct splits")
            s = sampler(tax, u, rng)
            if s not in seen:
                seen.add(s)
                unknown_sets.append((s, []))

    for idx, (unk, held_scen) in enumerate(unknown_sets):
        known = [i for i in all_intents if i not in unk]
        specs.append(
            {
                "split_id": f"{regime}_k{int(known_ratio * 100)}_s{idx:02d}",
                "regime": regime,
                "known_ratio": known_ratio,
                "seed": seed,
                "n_feasible_sets": n_feasible,
                "known_intents": known,
                "unknown_intents": sorted(unk),
                "heldout_scenarios": held_scen,
            }
        )
    return specs


def check_spec(tax: Taxonomy, spec: dict) -> None:
    """Invariants every split must satisfy; raises AssertionError otherwise."""
    known, unk = set(spec["known_intents"]), set(spec["unknown_intents"])
    all_intents = {i for v in tax.values() for i in v}
    assert known | unk == all_intents and not (known & unk)
    assert len(unk) == n_unknown(len(all_intents), spec["known_ratio"])
    if spec["regime"] == "R2":
        for s, ints in tax.items():
            inter = unk & set(ints)
            assert not inter or inter == set(ints), f"partial scenario {s} in R2"
    if spec["regime"] == "R3":
        for s, ints in tax.items():
            assert set(ints) & known, f"scenario {s} fully unknown in R3"
