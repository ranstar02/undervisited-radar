#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of at most 10 eligible game ids (total visits under 25,000) most likely to
reach 100,000 visits within the 30 days after the snapshot.

Interface (per the kit rules): the grader mounts one case at /input/<id>.in
and expects the answer at /output/<id>.out. The local process driver instead
hands the case directories over in MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR,
so the program looks there first, then at /input and /output. When no case
is mounted it also accepts <input> <output> as command-line arguments, or
reads the snapshot from stdin and writes the answer to stdout (the brief's
original interface).

How it picks
------------
A logistic-regression scorer fitted offline on the kit's 12 public practice
snapshots (68 breakouts among 2,325 eligible games). Each game gets features
from its 14 daily visit counts plus favorites share, session length and age:

* ``log_level``   -- log of the median of the last 3 daily counts (a game's
  current run-rate, median so one viral day cannot fake it).
* ``slope_w``     -- log-linear growth slope of the daily counts, winsorized
  at 3x the median nonzero day so a single spike day cannot fake growth.
  Set to 0 for games with fewer than 5 nonzero days: with that little
  history a slope is noise, and a new launch is judged on level + quality.
* ``growth77``    -- log growth of the last-7-day median over the first-7-day
  median (also 0 for <5 nonzero days).
* ``log_spike``   -- log of the biggest day over the median nonzero day.
* ``decay``       -- last day over the biggest day: a spike that already
  fades (decay << 1) is a fizzle, a peak on the last day scores 1.
* ``since_peak``  -- days since the biggest day.
* ``cons``        -- share of the last 7 days at >= half the current level.
* ``fav``         -- favorites / visits: the staying-power signal.
* ``sess``        -- average session length in minutes.
* ``log_age``, ``log_visits``, ``log_level_vs_need`` (current level over the
  daily run-rate the game still needs to reach 100k), ``nnz`` (nonzero days).
* Interactions of the slope with favorites, session length, age and level,
  plus favorites x session length.

Decision rules (tuned by leave-one-snapshot-out checks on the 12 practice
snapshots; that check passes 10 of 12 cases at the 0.4 bar, mean score 0.65):

* Only games with a current level (median of last 3 days) of at least 30
  visits/day are considered: a game with no recent traction cannot plausibly
  add 75k+ visits in 30 days.
* A game is picked when its breakout probability is >= 0.15, up to 10 picks,
  likeliest first.
* Dead-week gate: when the whole platform's daily visits are flat or falling
  (last-3-day mean over first-3-day mean below 1.09) and no game looks
  strong (max probability under 0.5), the answer is the empty list. A week
  where nothing breaks out scores 1 only for an empty list, and on the
  practice data this gate separates the three no-breakout weeks from every
  breakout week with room to spare.

Deterministic: no randomness, no wall-clock or environment input, so two runs
write the same bytes. Standard library only; runs in well under a second.
"""

import json
import math
import os
import sys

# --- Fitted model (logistic regression, L2=1.0, fitted on the 12 public
# practice snapshots; see the module docstring). Features are standardized
# with MU/SD before the weights W apply; BIAS is the intercept. ---
FEATURES = [
    "log_level", "slope_w", "growth77", "log_spike", "decay", "since_peak",
    "cons", "fav", "sess", "log_age", "log_visits", "log_level_vs_need",
    "nnz", "slope_x_fav", "slope_x_sess", "slope_x_age", "level_x_slope",
    "fav_x_sess",
]
MU = [4.568441, 0.008925, 0.561569, 0.67794, 0.677333, 5.462796, 0.874654,
      0.052467, 13.89871, 3.572775, 8.060291, -3.477344, 11.931613, 0.004733,
      0.01316, 0.041131, 0.056721, 0.867821]
SD = [1.663157, 0.067392, 1.638105, 0.802604, 0.269529, 4.712191, 0.238495,
      0.029847, 7.748136, 1.581743, 1.31499, 1.695282, 4.02776, 0.040091,
      0.105851, 0.218503, 0.372361, 0.8429]
W = [-0.013518, 0.028522, -0.280331, -0.530923, 0.606268, 0.120804, -0.363204,
     0.393373, 0.322047, -0.590943, 0.911811, -0.001752, -0.138148, 0.184923,
     0.028297, 0.280261, 0.89365, -0.181209]
BIAS = -4.921347

TAU = 0.15          # minimum breakout probability for a pick
MAX_PICKS = 10
MIN_LEVEL = 30      # minimum median of the last 3 daily counts
DEAD_WEEK_PLAT = 0.09   # platform growth below this + no strong game -> []
DEAD_WEEK_MAXP = 0.5


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def game_features(game):
    daily = [float(v) for v in game.get("daily_visits") or []]
    n = len(daily)
    visits = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    sess = float(game.get("avg_session_min") or 0)
    age = max(int(game.get("days_since_release") or 1), 1)

    nonzero = [v for v in daily if v > 0]
    nnz = len(nonzero)
    top = max(daily) if daily else 0.0
    top_idx = daily.index(top) if daily else 0
    med_nz = median(nonzero) if nonzero else 0.0

    # Winsorized log-linear slope: cap each day at 3x the median nonzero day.
    cap = 3.0 * max(med_nz, 1.0)
    capped = [min(v, cap) for v in daily]
    idx = [i for i, v in enumerate(capped) if v > 0]
    if len(idx) >= 2:
        ys = [math.log(capped[i] + 1.0) for i in idx]
        mean_x = sum(idx) / len(idx)
        mean_y = sum(ys) / len(ys)
        den = sum((x - mean_x) ** 2 for x in idx)
        slope = (sum((x - mean_x) * (y - mean_y) for x, y in zip(idx, ys)) / den
                 if den else 0.0)
    else:
        slope = 0.0

    last3 = median(daily[-3:]) if daily else 0.0
    last7 = median(daily[-7:]) if daily else 0.0
    first7 = median(daily[:7]) if daily else 0.0
    decay = (daily[-1] / top) if top > 0 else 1.0
    since_peak = (n - 1) - top_idx
    recent = daily[-7:] if daily else []
    cons = (sum(1 for v in recent if v >= 0.5 * max(last3, 1.0))
            / max(len(recent), 1))
    growth77 = math.log((last7 + 1.0) / (first7 + 1.0))
    fav = favorites / max(visits, 1.0)
    log_age = math.log(age)
    log_level = math.log1p(last3)
    need = (100000.0 - visits) / 30.0

    # A slope from fewer than 5 nonzero days is noise: judge a fresh launch
    # on its level and its quality signals instead.
    if nnz < 5:
        slope = 0.0
        growth77 = 0.0

    feats = {
        "log_level": log_level,
        "slope_w": slope,
        "growth77": growth77,
        "log_spike": math.log(top / max(med_nz, 1.0)) if top > 0 else 0.0,
        "decay": decay,
        "since_peak": float(since_peak),
        "cons": cons,
        "fav": fav,
        "sess": sess,
        "log_age": log_age,
        "log_visits": math.log(visits + 1.0),
        "log_level_vs_need": math.log((last3 + 1.0) / max(need, 1.0)),
        "nnz": float(nnz),
    }
    feats["slope_x_fav"] = slope * fav * 10.0
    feats["slope_x_sess"] = slope * sess / 10.0
    feats["slope_x_age"] = slope * log_age
    feats["level_x_slope"] = log_level * slope
    feats["fav_x_sess"] = fav * sess
    return feats


def breakout_probability(feats):
    z = BIAS
    for name, weight, mu, sd in zip(FEATURES, W, MU, SD):
        z += weight * (feats[name] - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def platform_growth(games):
    """Last-3-day mean over first-3-day mean of the platform's daily visits,
    minus 1. Viral weeks drift up, dead weeks are flat or falling."""
    if not games:
        return 0.0
    ndays = max((len(g.get("daily_visits") or []) for g in games), default=0)
    if ndays < 2:
        return 0.0
    totals = [0.0] * ndays
    for g in games:
        for i, v in enumerate(g.get("daily_visits") or []):
            totals[i] += float(v)
    first = sum(totals[:3]) / max(min(3, ndays), 1)
    last = sum(totals[-3:]) / max(min(3, ndays), 1)
    return last / max(first, 1.0) - 1.0


def rank(snapshot):
    games = snapshot.get("games") or []
    scored = []
    for game in games:
        try:
            visits = float(game.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        if visits >= 25000:
            continue
        feats = game_features(game)
        if math.expm1(feats["log_level"]) < MIN_LEVEL:
            continue
        scored.append((breakout_probability(feats), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored:
        return []
    # Dead-week gate: a flat/falling platform with no strong candidate means
    # nothing breaks out, and only an empty list scores on such a week.
    if (platform_growth(games) < DEAD_WEEK_PLAT
            and scored[0][0] < DEAD_WEEK_MAXP):
        return []
    return [gid for prob, gid in scored if prob >= TAU][:MAX_PICKS]


def find_case_files():
    """Return (input_path, output_path) for the mounted case, or None.

    The grader hands the case over in one of two ways: the local process
    driver sets MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, while the sandbox
    mounts the case at /input/<id>.in with the answer at /output/<id>.out.
    """
    for in_dir, out_dir in ((os.environ.get("MAKEFUN_INPUT_DIR"),
                             os.environ.get("MAKEFUN_OUTPUT_DIR")),
                            ("/input", "/output")):
        if not in_dir or not out_dir:
            continue
        try:
            names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        except OSError:
            continue
        if not names:
            continue
        case = names[0][:-3]
        return (os.path.join(in_dir, names[0]),
                os.path.join(out_dir, case + ".out"))
    return None


def main():
    args = sys.argv[1:]
    if len(args) >= 2:
        in_path, out_path = args[0], args[1]
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        answer = {"ranked": rank(snapshot)}
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(answer, fh)
        return
    mounted = find_case_files()
    if mounted is not None:
        in_path, out_path = mounted
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        answer = {"ranked": rank(snapshot)}
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(answer, fh)
        return
    snapshot = json.load(sys.stdin)
    json.dump({"ranked": rank(snapshot)}, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
