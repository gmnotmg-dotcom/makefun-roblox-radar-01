"""Undervisited Radar: rank the next Roblox breakout.

Reads one simulated snapshot ({"snapshot_date": ..., "games": [...]})
from MAKEFUN_INPUT_DIR (default /input) and writes {"ranked": [...]} to
MAKEFUN_OUTPUT_DIR (default /output), one .out per .in.  A ranked list of
at most 10 eligible game ids (visits < 25,000), likeliest breakout first;
an empty list when the week looks like one where nothing breaks out.

Method (fitted on the kit's 12 public practice snapshots, outcomes known):
a logistic-regression forecaster over robust per-game features.  The
signal that separates a real breakout from a one-day spike or a fizzle is
sustained, smooth growth over the FULL 14 days: a Theil-Sen log-slope over
all 14 days, the residual scatter around that log-linear fit, and how
often the daily counts actually rise.  A spike shows up as a big residual
and a last day far above the fitted level, and scores badly.  Staying
power shows noisily in the favorites share and the session length, and
old games growing slowly almost never break out, so both enter the model.
New launches (a few days of history) are judged mostly on level,
favorites and session length.  A week-level gate uses the platform drift
(established games' last-week / first-week visit ratio and the median
growth slope): in a week where nothing broke out the whole platform
drifts down, so the answer is the empty list, which is the only way to
pass such a week.

Standard library only, deterministic (no randomness, no clock, no
network), fast: one pass over the snapshot.
"""

import glob
import json
import math
import os
import statistics
import sys

# Logistic-regression weights, fitted on the 12 public practice snapshots
# (2,325 eligible games, 68 breakouts) with L2-regularised gradient
# descent.  Feature order:
#   logmed3 loglast ts7 ts14 rsd inc mom jump fav sess lognd logage logv
#   wts wgr medts frac
WEIGHTS = (
    -0.126363, 0.937389, 0.169897, 0.577019, -0.448742, 0.102144,
    -0.063873, -0.285853, 0.307867, 0.257373, -0.157316, -0.146517,
    0.391629, 0.209221, 0.173230, 0.146718, 0.169938,
)
MU = (
    4.537804, 4.696691, 0.000018, 0.007332, 0.231207, 0.447677,
    40.092826, 0.088465, 0.052467, 13.898710, 2.353294, 3.572775,
    8.059432, -0.005076, 1.005453, -0.002426, 0.215587,
)
SD = (
    1.701409, 1.614792, 0.130962, 0.078385, 0.230903, 0.224214,
    195.977696, 0.508528, 0.029847, 7.748136, 0.621980, 1.581743,
    1.316321, 0.021304, 0.138133, 0.019140, 0.098695,
)
BIAS = -4.661476

# A pick needs at least this breakout probability to be listed.  Lower
# would add filler picks that dilute the score on quiet weeks (few
# breakouts); higher would drop real breakouts.  Calibrated by
# leave-one-week-out on the practice set and by sweeping the fitted
# model on all 12 practice snapshots with the kit's own checker:
# gate 0.12 passes 11 of 12 practice snapshots at the dev bar 0.4
# (gate 0.10 passes 9, gate 0.08 passes 8).
GATE = 0.12

# Week gate: a week where nothing broke out has the established games'
# visit ratio below 0.90 AND the median growth slope below -0.012.
# Practice weeks: no-breakout weeks sit at (0.84-0.86, -0.018..-0.030),
# quiet weeks at (0.92-0.97, -0.005..-0.015), so both conditions together
# separate them with margin on each side.
WEEK_RATIO_MAX = 0.90
WEEK_SLOPE_MAX = -0.012

MAX_PICKS = 10
ELIGIBLE_VISITS = 25000


def median(xs):
    return statistics.median(xs)


def theil_sen(days):
    """Robust log-slope and fitted log-level at the last day.

    Theil-Sen (median of pairwise slopes) on log daily visits, so one
    spike day cannot bend the trend the way least squares would.
    """
    pts = [(i, math.log(x)) for i, x in enumerate(days) if x > 0]
    if len(pts) < 3:
        return 0.0, (pts[-1][1] if pts else 0.0)
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            slopes.append((pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0]))
    slope = median(slopes)
    level = median([y - slope * i for i, y in pts])
    return slope, level + slope * (len(days) - 1)


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def week_features(snap):
    """Platform drift: (median slope of established games, their visit
    ratio last week / first week, median slope of all games, fraction of
    games growing faster than 0.05/day).  Clamped to the range the model
    was fitted on, so a short example (7 daily counts) cannot push a
    feature many standard deviations out."""
    est_slopes = []
    est_ratios = []
    all_slopes = []
    for g in snap["games"]:
        d = g["daily_visits"]
        slope, _ = theil_sen(d[-7:])
        all_slopes.append(slope)
        if g["visits"] >= ELIGIBLE_VISITS:
            est_slopes.append(slope)
            first = sum(d[:7]) or 1
            est_ratios.append(sum(d[7:]) / first)
    wts = median(est_slopes) if est_slopes else 0.0
    wgr = median(est_ratios) if est_ratios else 1.0
    medts = median(all_slopes) if all_slopes else 0.0
    frac = (sum(1 for s in all_slopes if s > 0.05) / len(all_slopes)
            if all_slopes else 0.0)
    return (
        clamp(wts, -0.08, 0.08),
        clamp(wgr, 0.7, 1.4),
        clamp(medts, -0.06, 0.06),
        clamp(frac, 0.0, 0.6),
    )


def game_features(g, wf):
    """Per-game features in the order WEIGHTS expects."""
    d = g["daily_visits"]
    visits = g["visits"]
    nz = [x for x in d if x > 0]
    ts7, _fit7 = theil_sen(d[-7:])
    ts14, fit14 = theil_sen(d)
    # Scatter around the 14-day log-linear fit: smooth sustained growth
    # has small residuals, a spike or a fizzle has large ones.
    res = [y - (fit14 + ts14 * (i - (len(d) - 1)))
           for i, y in [(i, math.log(x)) for i, x in enumerate(d) if x > 0]]
    rsd = statistics.pstdev(res) if len(res) > 1 else 0.0
    last_nz = nz[-7:]
    inc = (sum(1 for a, b in zip(last_nz, last_nz[1:]) if b > a)
           / max(1, len(last_nz) - 1))
    med3 = median(d[-3:])
    last3 = sum(d[-3:]) / 3.0
    prev3 = sum(d[-6:-3]) / 3.0
    mom = last3 / (prev3 if prev3 else 1.0)
    jump = math.log(max(d[-1], 1)) - fit14 if fit14 else 0.0
    fav = g["favorites"] / visits if visits else 0.0
    return (
        math.log(max(med3, 1)),
        math.log(max(d[-1], 1)),
        ts7,
        ts14,
        rsd,
        inc,
        mom,
        jump,
        fav,
        g["avg_session_min"],
        math.log(max(len(nz), 1)),
        math.log(max(g["days_since_release"], 1)),
        math.log(max(visits, 1)),
        wf[0],
        wf[1],
        wf[2],
        wf[3],
    )


def breakout_prob(feats):
    z = BIAS
    for w, x, m, s in zip(WEIGHTS, feats, MU, SD):
        z += w * (x - m) / s
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snap):
    wf = week_features(snap)
    if wf[1] < WEEK_RATIO_MAX and wf[2] < WEEK_SLOPE_MAX:
        return []
    scored = []
    for g in snap["games"]:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        p = breakout_prob(game_features(g, wf))
        if p >= GATE:
            scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _p, gid in scored[:MAX_PICKS]]


def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1:
        in_dir = argv[1]
    if len(argv) > 2:
        out_dir = argv[2]
    if os.path.isfile(in_dir):
        out_path = out_dir
        if os.path.isdir(out_dir) or out_dir.endswith(".out"):
            out_path = os.path.join(
                out_dir, os.path.basename(in_dir)[:-3] + ".out"
            ) if os.path.isdir(out_dir) else out_dir
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        process(in_dir, out_path)
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for in_path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        base = os.path.basename(in_path)
        out_path = os.path.join(out_dir, base[:-3] + ".out")
        process(in_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
