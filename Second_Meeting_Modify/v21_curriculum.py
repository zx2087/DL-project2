"""Build paired train-only curricula with a fixed prompt budget and coverage floor."""

import random
from collections import defaultdict
from statistics import pvariance

from v21_core import LEVELS, generate, load_model
from v21_reward import assess, family

# Forty GRPO updates with two prompts per update give 80 distinct rows.
WEIGHTS = {"mul_sub": 32, "add_mul": 16, "easy": 10, "medium": 12, "hard": 10}


def bucket(row):
    kind = family(row["expression"])
    return row["difficulty"] if kind == "other" else kind


def allocate(pools, budget):
    """Redistribute exhausted quotas rather than oversampling small strata."""
    if budget < 1 or budget > sum(len(v) for v in pools.values()):
        raise ValueError("Prompt budget must fit the distinct training rows.")
    counts = dict.fromkeys(WEIGHTS, 0)
    for _ in range(budget):
        available = [k for k in WEIGHTS if counts[k] < len(pools.get(k, []))]
        key = max(available, key=lambda k: WEIGHTS[k] / (counts[k] + 1))
        counts[key] += 1
    return counts


def summarize(row, group):
    outcomes = [assess(text, row["expression"], row["answer"])
                for text, ended in group if ended]
    n, m = len(group), len(outcomes)
    hits = sum(o.exact for o in outcomes)
    valid = sum(o.valid for o in outcomes)
    # Estimate the probability that two distinct draws disagree on exactness.
    # Truncated draws cannot contribute a GRPO gradient under the configured mask.
    disagreement = 2 * hits * (m - hits) / (n * (n - 1)) if n > 1 else 0.0
    variance = pvariance([o.score for o in outcomes]) if m >= 2 else 0.0
    priority = disagreement + 0.5 * variance * m / n if n else 0.0
    return dict(samples=n, exact=hits, invalid=m - valid, truncated=n - m,
                linked=sum(o.stage == "linked" for o in outcomes),
                disagreement=disagreement, variance=variance, priority=priority)


def probe(adapter, questions, seed, batch_size, samples):
    model, tok, _, _ = load_model(adapter, seed + 1)
    return {row["id"]: summarize(row, group)
            for row, group in generate(model, tok, questions, batch_size, samples)}


def candidate_pools(rows, budget, seed):
    rng = random.Random(seed)
    pools = defaultdict(list)
    for row in rows:
        pools[bucket(row)].append(row)
    quotas = allocate(pools, budget)
    for pool in pools.values():
        rng.shuffle(pool)
    # Both arms use the same candidate pool, including any sampled controls.
    questions = [row for k, count in quotas.items() if k in ("mul_sub", "add_mul")
                 for row in pools[k][:3 * count]]
    return pools, quotas, questions


def plans(pools, quotas, evidence, seed):
    """Replace at most three quarters of each product stratum with ranked examples."""
    control, adaptive = [], []
    for key, count in quotas.items():
        candidates = pools[key][:3 * count]
        regular = candidates[:count]
        control.extend(regular)
        if key not in ("mul_sub", "add_mul") or not count:
            adaptive.extend(regular)
            continue

        # Reserve uniformly shuffled examples first to prevent curriculum collapse.
        keep = (count + 3) // 4
        ranked = sorted(candidates[keep:],
                        key=lambda r: evidence[r["id"]]["priority"], reverse=True)
        # Stable sorting makes a zero-signal stratum exactly match random replay.
        adaptive.extend(regular[:keep] + ranked[:count - keep])

    for arm in (control, adaptive):
        random.Random(seed + 2).shuffle(arm)
        if len({r["id"] for r in arm}) != sum(quotas.values()):
            raise ValueError("Duplicate ID or incomplete training plan.")
    return {"random": control, "adaptive": adaptive}
