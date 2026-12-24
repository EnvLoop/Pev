"""pick_option candidate sampling with no cheap-feature shortcut.

Nearest neighbours of the target put the target at the centre of its candidates (a medoid shortcut), and real
choices skew popular (a most-popular shortcut). The target should instead sit among its candidates where a sampled
distractor sits, on every cheap feature `shortcut-baselines` has a predictor for: price, popularity, medoid distance
and distance to the centroid. Per question:

1. SAMPLES option sets are proposed: half "shell" sets (distractors about as far from a random anchor near the
   target as the target is, so the target is not the centre) and half "directed" sets (a random number of
   distractors below the target on popularity or price, so extreme target positions are proposed too).
2. For each set and feature, the chance that an argmin/argmax predictor facing the options in random order finds the
   target first, middle or last is computed (ties shared).
3. The sets are weighted by iterative proportional fitting so that, per feature, the target is first with weight
   1/size and last with 1/size (with a fixed real item, the rates a random sampled option has next to it), and one
   set is drawn by weight. A question whose target cannot be balanced within FIT_TOLERANCE is skipped, whatever its
   draw, so skipping favours no position.

Distractors also match the target on price availability, so "the only priced option" is no cue either. A fixed real
item (the user's same-category low-rated later choice) keeps its real position; it often makes balancing impossible
(it sits on one side of the target on every feature), so fewer questions carry it than requested.
"""
from __future__ import annotations

import heapq
import math
import random

from ..kb.schema import Item

POSITIONS = ("first", "middle", "last")
FEATURES = ("popularity", "price", "medoid", "centroid")
NEAR = 20  # anchors are drawn among the target's NEAR nearest distractor-eligible items
SHELL = 3  # distractors are drawn from the wanted * SHELL items whose distance to the anchor is closest to the target's
WIDE = 150  # directed proposals draw from the target's WIDE nearest items
FIT_TOLERANCE = 0.02  # largest allowed gap between the raked and the goal position rates
SAMPLES = 120  # option sets proposed per question (half shell, half directed)

_log1p = math.log1p
_dist = math.dist


def price_value(item: Item) -> float | None:
    if item.price is not None:
        return item.price
    return float(item.price_level) if item.price_level else None


def _item_stats(item: Item) -> tuple[float | None, int, float, float | None, float | None, float, float, str, Item]:
    """Precomputed numeric attributes used repeatedly during candidate sampling."""
    log_price = _log1p(item.price) if item.price is not None else None
    price_level = item.price_level or 0
    log_pop = _log1p(item.popularity)
    if item.price is not None:
        pv: float | None = item.price
        log_pv: float | None = log_price
    elif price_level:
        pv = float(price_level)
        log_pv = _log1p(pv)
    else:
        pv = None
        log_pv = None
    pt_x = log_pv if log_pv is not None else 0.0
    return (log_price, price_level, log_pop, pv, log_pv, pt_x, -float(item.popularity), item.item_id, item)


def _stats_distance(
    a: tuple[float | None, int, float, float | None, float | None, float, float, str, Item],
    b: tuple[float | None, int, float, float | None, float | None, float, float, str, Item],
) -> float:
    la, lb = a[0], b[0]
    if la is not None and lb is not None:
        price = abs(la - lb)
    elif a[1] and b[1]:
        price = 0.7 * abs(a[1] - b[1])
    else:
        price = 1.0
    return price + abs(a[2] - b[2])


def distance(a: Item, b: Item) -> float:
    if a.price is not None and b.price is not None:
        price = abs(_log1p(a.price) - _log1p(b.price))
    elif a.price_level and b.price_level:
        price = 0.7 * abs(a.price_level - b.price_level)
    else:
        price = 1.0
    return price + abs(_log1p(a.popularity) - _log1p(b.popularity))


def point(item: Item) -> tuple[float, float]:
    price = price_value(item)
    return (_log1p(price) if price is not None else 0.0, _log1p(item.popularity))


def gap(a: Item, b: Item) -> float:
    """The log-price + log-popularity distance `shortcut-baselines` uses for its medoid predictor."""
    pa, pb = price_value(a), price_value(b)
    price = abs(_log1p(pa) - _log1p(pb)) if pa is not None and pb is not None else 1.0
    return price + abs(_log1p(a.popularity) - _log1p(b.popularity))


def feature_values(options: list[Item]) -> dict[str, list[float]]:
    """Per feature, one value per option; lower is what the matching shortcut predictor picks."""
    stats = [_item_stats(item) for item in options]
    size = len(stats)
    cx = sum(s[5] for s in stats) / size
    cy = sum(s[2] for s in stats) / size
    centre = (cx, cy)
    medoid = [0.0] * size
    for i in range(size):
        li, yi = stats[i][4], stats[i][2]
        row_gaps: list[float] = []
        for j in range(size):
            if j == i:
                continue
            lj = stats[j][4]
            price = abs(li - lj) if li is not None and lj is not None else 1.0
            row_gaps.append(price + abs(yi - stats[j][2]))
        medoid[i] = sum(row_gaps)
    out = {
        "popularity": [s[6] for s in stats],
        "medoid": medoid,
        "centroid": [_dist((s[5], s[2]), centre) for s in stats],
    }
    prices = [s[3] for s in stats]
    if all(price is not None for price in prices):
        out["price"] = [p for p in prices if p is not None]
    return out


def _rank_shares(column: list[float], index: int, size: int, last_rank: int) -> tuple[float, float, float]:
    target_val = column[index]
    below = 0
    tied = 0
    for value in column:
        if value < target_val:
            below += 1
        elif value == target_val:
            tied += 1
    if tied == 1:
        if below == 0:
            return (1.0, 0.0, 0.0)
        if below == last_rank:
            return (0.0, 0.0, 1.0)
        return (0.0, 1.0, 0.0)
    inv = 1.0 / tied
    first = inv if below == 0 else 0.0
    last = inv if below + tied == size else 0.0
    middle = 0.0
    for rank in range(below, below + tied):
        if 0 < rank < last_rank:
            middle += inv
    return (first, middle, last)


def member_classes(options: list[Item]) -> list[list[dict[str, float] | None]]:
    """Per option and feature, the probability that an argmin predictor facing the options in random order finds
    that option first, last or in the middle; ties are shared. None for a feature some option lacks."""
    values, size = feature_values(options), len(options)
    last_rank = size - 1
    columns = [values.get(name) for name in FEATURES]
    out = []
    for index in range(size):
        row: list[dict[str, float] | None] = []
        for column in columns:
            if column is None:
                row.append(None)
            else:
                first, middle, last = _rank_shares(column, index, size, last_rank)
                row.append({"first": first, "middle": middle, "last": last})
        out.append(row)
    return out


def _rake_flat(
    active: list[tuple[list[tuple[float, float, float]], float, float, float]],
    n_samples: int,
    rounds: int = 40,
) -> list[float] | None:
    for fml, gf, gm, gl in active:
        if (
            (gf > 0.02 and not any(t[0] for t in fml))
            or (gm > 0.02 and not any(t[1] for t in fml))
            or (gl > 0.02 and not any(t[2] for t in fml))
        ):
            return None
    weights = [1.0] * n_samples
    for _ in range(rounds):
        for fml, gf, gm, gl in active:
            tf = tm = tl = 0.0
            for w, (f, m, l) in zip(weights, fml):
                tf += w * f
                tm += w * m
                tl += w * l
            everything = tf + tm + tl
            sf = gf * everything / tf if tf else 0.0
            sm = gm * everything / tm if tm else 0.0
            sl = gl * everything / tl if tl else 0.0
            weights = [w * (f * sf + m * sm + l * sl) for w, (f, m, l) in zip(weights, fml)]
    everything = sum(weights)
    for fml, gf, gm, gl in active:
        rf = rm = rl = 0.0
        for w, (f, m, l) in zip(weights, fml):
            rf += w * f
            rm += w * m
            rl += w * l
        if (
            abs(rf / everything - gf) > FIT_TOLERANCE
            or abs(rm / everything - gm) > FIT_TOLERANCE
            or abs(rl / everything - gl) > FIT_TOLERANCE
        ):
            return None  # the features' positions cannot all be balanced for this target: skip it
    return weights


def sample_options(target: Item, fixed: list[Item], pool: list[Item], size: int,
                   rng: random.Random) -> list[Item] | None:
    """[target, *fixed, distractors...] (unshuffled) whose target positions are those of a random member, or None."""
    wanted = size - 1 - len(fixed)
    has_price = price_value(target) is not None
    names = {target.name, *(item.name for item in fixed)}
    deduped = list({item.name: item for item in pool
                    if (price_value(item) is not None) == has_price and item.name not in names}.values())
    shell_k = wanted * SHELL
    if wanted < 1 or len(deduped) < shell_k:
        return None
    target_stat = _item_stats(target)
    fixed_stats = [_item_stats(item) for item in fixed]
    pool_stats = [_item_stats(item) for item in deduped]
    ranked = sorted(pool_stats, key=lambda s: (_stats_distance(s, target_stat), s[7]))
    near, wide = ranked[:NEAR], ranked[:WIDE]

    # Precompute directed-proposal buckets once (wide and target never change across SAMPLES draws).
    target_pop = target.popularity
    below_pop = [s for s in wide if s[8].popularity < target_pop]
    above_pop = [s for s in wide if s[8].popularity > target_pop]
    below_price: list[tuple[float | None, int, float, float | None, float | None, float, float, str, Item]] = []
    above_price: list[tuple[float | None, int, float, float | None, float | None, float, float, str, Item]] = []
    if has_price:
        target_pv = target_stat[3]
        assert target_pv is not None
        below_price = [s for s in wide if s[3] is not None and s[3] < target_pv]
        above_price = [s for s in wide if s[3] is not None and s[3] > target_pv]
        dir_keys: tuple[str, ...] = ("popularity", "price")
    else:
        dir_keys = ("popularity",)

    all_priced = has_price and all(s[4] is not None for s in fixed_stats)
    all_real_price = target_stat[0] is not None and all(s[0] is not None for s in pool_stats)
    real_price_pool = (
        [(s[0], s[2], s[7], i, s) for i, s in enumerate(pool_stats) if s[0] is not None]
        if all_real_price
        else []
    )
    shell_cache: dict[str, list[tuple[float | None, int, float, float | None, float | None, float, float, str, Item]]] = {}

    n_fixed = len(fixed_stats)
    n_need = 1 + n_fixed
    last_rank = size - 1

    draws: list[list[tuple[float | None, int, float, float | None, float | None, float, float, str, Item]]] = []
    # Feature order matches FEATURES = ("popularity", "price", "medoid", "centroid")
    t_fml: list[list[tuple[float, float, float]]] = [[], [], [], []]
    fixed_f = [0.0, 0.0, 0.0, 0.0]
    fixed_m = [0.0, 0.0, 0.0, 0.0]
    fixed_l = [0.0, 0.0, 0.0, 0.0]

    for number in range(SAMPLES):
        chosen = None
        if number % 2:
            key = rng.choice(dir_keys)
            if key == "popularity":
                below, above = below_pop, above_pop
            else:
                below, above = below_price, above_price
            count = rng.choice((0, wanted, rng.randint(0, wanted)))
            if len(below) >= count and len(above) >= wanted - count:
                chosen = rng.sample(below, count) + rng.sample(above, wanted - count)
        if chosen is None:
            anchor = rng.choice(near)
            anchor_id = anchor[7]
            shell = shell_cache.get(anchor_id)
            if shell is None:
                radius = _stats_distance(target_stat, anchor)
                if all_real_price:
                    la = anchor[0]
                    lpopa = anchor[2]
                    assert la is not None
                    scored = [
                        (abs(abs(lp - la) + abs(yp - lpopa) - radius), iid, idx, s)
                        for lp, yp, iid, idx, s in real_price_pool
                        if s is not anchor
                    ]
                else:
                    scored = [
                        (abs(_stats_distance(s, anchor) - radius), s[7], idx, s)
                        for idx, s in enumerate(pool_stats)
                        if s is not anchor
                    ]
                shell = [entry[3] for entry in heapq.nsmallest(shell_k, scored)]
                shell_cache[anchor_id] = shell
            chosen = rng.sample(shell, wanted)

        draw = [target_stat, *fixed_stats, *chosen]
        draws.append(draw)

        # Compute feature values directly from precomputed stats.
        col_pop = [s[6] for s in draw]
        xs = [s[5] for s in draw]
        ys = [s[2] for s in draw]
        centre = (sum(xs) / size, sum(ys) / size)
        col_cent = [_dist((x, y), centre) for x, y in zip(xs, ys)]

        if all_priced:
            lps = [s[4] for s in draw]
            col_price: list[float] | None = [s[3] for s in draw if s[3] is not None]
            # Pairwise symmetric gaps; sum(list) preserves Python 3.12 compensated float summation.
            rows: list[list[float]] = [[] for _ in range(size)]
            for i in range(size):
                li = lps[i]
                yi = ys[i]
                assert li is not None
                ri = rows[i]
                for j in range(i + 1, size):
                    lj = lps[j]
                    assert lj is not None
                    g = abs(li - lj) + abs(yi - ys[j])
                    ri.append(g)
                    rows[j].append(g)
            col_med = [sum(row) for row in rows]
        else:
            rows = [[] for _ in range(size)]
            for i in range(size):
                li = draw[i][4]
                yi = ys[i]
                ri = rows[i]
                for j in range(i + 1, size):
                    lj = draw[j][4]
                    price = abs(li - lj) if li is not None and lj is not None else 1.0
                    g = price + abs(yi - ys[j])
                    ri.append(g)
                    rows[j].append(g)
            col_med = [sum(row) for row in rows]
            col_price = None

        cols = (col_pop, col_price, col_med, col_cent)
        for fi in (0, 1, 2, 3):
            col = cols[fi]
            if col is None:
                continue
            t_fml[fi].append(_rank_shares(col, 0, size, last_rank))
            for idx in range(1, n_need):
                ff, fm, fl = _rank_shares(col, idx, size, last_rank)
                fixed_f[fi] += ff
                fixed_m[fi] += fm
                fixed_l[fi] += fl

    # The target should sit where a random non-fixed member sits: each position is held by exactly one option
    # (middle by size - 2), a fixed real item keeps its real position and the other options share the rest equally.
    # With no fixed item that is 1/size first and 1/size last on every feature.
    n_draws = len(draws)
    denom = size - n_fixed
    active: list[tuple[list[tuple[float, float, float]], float, float, float]] = []
    for fi in (0, 1, 2, 3):
        if fi == 1 and not all_priced:
            continue
        gf = max(0.0, 1.0 - fixed_f[fi] / n_draws) / denom
        gm = max(0.0, (size - 2.0) - fixed_m[fi] / n_draws) / denom
        gl = max(0.0, 1.0 - fixed_l[fi] / n_draws) / denom
        active.append((t_fml[fi], gf, gm, gl))
    weights = _rake_flat(active, n_draws)
    if weights is None:
        return None
    picked = draws[rng.choices(range(n_draws), weights=weights)[0]]
    return [s[8] for s in picked]


def rake(classes: list[list[dict[str, float] | None]], goal: list[dict[str, float] | None],
         rounds: int = 40) -> list[float] | None:
    """Weights over the sampled option sets (iterative proportional fitting) so that, per feature, the weighted
    chance that the target is first / middle / last equals `goal`. None when a position the goal needs is never
    reached (the question is skipped whatever its draw, so skipping favours no position)."""
    active: list[tuple[list[tuple[float, float, float]], float, float, float]] = []
    for index, target in enumerate(goal):
        if target is None:
            continue
        fml: list[tuple[float, float, float]] = []
        for entry in classes:
            cell = entry[index]
            assert cell is not None
            fml.append((cell["first"], cell["middle"], cell["last"]))
        active.append((fml, target["first"], target["middle"], target["last"]))
    return _rake_flat(active, len(classes), rounds=rounds)


def directed(target: Item, wide: list[Item], wanted: int, rng: random.Random) -> list[Item] | None:
    """Distractors with a random number below the target on popularity or price (so extreme target positions are
    proposed too); None when the neighbourhood cannot supply that split."""
    target_price = price_value(target)
    key = rng.choice(("popularity", "price") if target_price is not None else ("popularity",))
    if key == "popularity":
        below = [item for item in wide if item.popularity < target.popularity]
        above = [item for item in wide if item.popularity > target.popularity]
    else:
        assert target_price is not None
        below = [item for item in wide if (pv := price_value(item)) is not None and pv < target_price]
        above = [item for item in wide if (pv := price_value(item)) is not None and pv > target_price]
    count = rng.choice((0, wanted, rng.randint(0, wanted)))
    if len(below) < count or len(above) < wanted - count:
        return None
    return rng.sample(below, count) + rng.sample(above, wanted - count)


def position(rank: int, size: int) -> str:
    """What an argmin / argmax predictor sees: the target first, last, or in between."""
    return "first" if rank == 0 else "last" if rank == size - 1 else "middle"
