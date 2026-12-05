#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (/input/<id>.in) and writes a ranked shortlist of at most
10 eligible games (visits < 25,000) most likely to pass 100,000 visits within
the 30 days after the snapshot (/output/<id>.out).

Method (fitted on the 12 public practice snapshots, leave-one-case-out
NDCG total 7.13 / 12, 9 of 12 cases at or above the 0.4 bar):
a logistic score per game from sustained recent level (spike-capped),
trend consistency, favorites share, session length and headroom to 100k,
plus a week-kind gate measured on the established games (>= 25k visits):
a dead week (platform drifting down) outputs an empty list, a quiet week
outputs 3 picks, a normal week 5, a viral week 10.  Output length matters
because the NDCG denominator grows with the list once it exceeds the number
of breakouts, so short lists win quiet weeks and long lists only pay in
viral weeks.

Standard library only, fully deterministic (ties break by game id), no
network, no randomness.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots (see README).
# Feature order:
#   log_sust, logmed7, loglast3xm, loglast7, logfav, logsess, slope, slope7,
#   corr, growth, logvis, days, drop, spike, spike_ratio, recent_peak,
#   frac_above, log_infl, log_need
_MU = [4.427356049079619, 4.084460925793641, 4.46311407062621, 4.624822707388187,
       -3.113841943177802, 2.4598924767869947, 0.12352616154429844,
       0.17914760628792875, 0.22710124113933747, 1.0811038166182683,
       8.06029058782559, 3.572774634027272, 0.7198612168583514,
       0.2059027050748468, 1.1687246714121788, 0.3913978494623656,
       0.5153917050691245, 0.6277678180966402, 11.446982157075965]
_SD = [1.487016651227137, 1.9268975857252708, 1.6335083086008615,
       1.5022400151672883, 0.5999426096128719, 0.6200913314377849,
       0.20431918363770776, 0.41473859260118584, 0.5980296181224849,
       1.9313307467940994, 1.3149902098839392, 1.581743115502804,
       0.2072421994100369, 0.18319944135857943, 1.6942604079147432,
       0.4880630829089627, 0.3631266539675823, 1.6614280083132973,
       0.07147674885333802]
_W = [0.6354439662755262, 0.18928301128144595, -0.01559232917706079,
      0.37470878891850157, 0.4218999357030194, 0.2572510840384217,
      -0.2512631799893326, -0.022079844216288436, 0.32599313196417196,
      0.005904750677288042, 0.23023473072676384, -0.24663432291100348,
      0.664661822517694, 0.12878787982566706, 0.08542441560945505,
      0.21994318068648122, 0.11491399081484038, 0.23534096376499883,
      0.31537868603453545, -4.634865782074765]  # last entry is the bias


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _log_slope(xs, ys):
    """Slope of a least-squares line through (xs, ys)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(game):
    """Per-game features; tolerates short daily series and missing fields."""
    d = [float(v) for v in (game.get("daily_visits") or [])]
    n = len(d)
    visits = float(game.get("visits") or 0)
    fav = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    sess = float(game.get("avg_session_min") or 0)
    days = float(game.get("days_since_release") or 14)

    last3 = d[-3:]
    last7 = d[-7:]
    first7 = d[:7]
    mean_last3 = sum(last3) / len(last3) if last3 else 0.0
    mean_last7 = sum(last7) / len(last7) if last7 else 0.0
    mean_first7 = sum(first7) / len(first7) if first7 else 0.0
    med7 = _median(last7)
    # Median over days since release only. Pre-release zeros are not real
    # zeros: for a game younger than 7 days they drag med7 to 0, which
    # collapses the spike-capped level (sust = min(mean_last3, 2*med7+20))
    # to ~20 and buries new launches. p01's 3-day breakout g91975
    # (1195/954/810 a day) scored only 0.055 for exactly this reason, and
    # the same drag hits the 1-4-day breakouts in viral weeks p07/p09.
    # Games 7+ days old are unaffected (window is still the last 7 days).
    # Exception: exactly-2-day games keep the old treatment. Two days
    # cannot tell a launch from a fading spike, and across the 12 practice
    # snapshots 2-day games broke out at 3.8% (3/79) vs 11.5% (6/52) for
    # 1-day games and 2.5% overall; after the first edit the 2-day false
    # positives (p01 g27984, p03 g64686, p06 g18407, p08 g90352/g33458)
    # displaced real breakouts and cost p03 0.70->0.47 and p06/p08 points,
    # while 1-day breakouts were what lifted p09 0.27->0.54. Reverting the
    # median fix for 2-day games only restores p03/p06/p08 and keeps p09
    # passing (0.47 in the offline check).
    if int(days) != 2:
        med7 = _median(d[-max(1, min(7, int(days))):])
    s3 = sorted(last3)
    last3xm = (s3[0] + s3[1]) / 2.0 if len(s3) >= 2 else mean_last3
    # Spike-capped recent level: one huge day must not stand in for a level.
    sust = min(mean_last3, 2.0 * med7 + 20.0)

    ys = [math.log(v + 1.0) for v in d]
    slope = _log_slope(list(range(n)), ys)
    ys7 = [math.log(v + 1.0) for v in last7]
    slope7 = _log_slope(list(range(len(ys7))), ys7)
    # Pearson correlation of log daily visits with time.
    if n >= 2 and ys:
        mx = (n - 1) / 2.0
        my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in enumerate(ys))
        sdx = math.sqrt(sum((x - mx) ** 2 for x in range(n)))
        sdy = math.sqrt(sum((y - my) ** 2 for y in ys))
        corr = num / (sdx * sdy) if sdx and sdy else 0.0
    else:
        corr = 0.0

    total = sum(d)
    peak = max(d) if d else 0.0
    imax = d.index(peak) if d else 0
    if d and imax < n - 1:
        after = sum(d[imax + 1:]) / (n - imax - 1)
    else:
        after = peak
    drop = after / peak if peak > 0 else 0.0
    med_first = _median(first7)
    frac_above = (sum(1 for v in last7 if v > med_first) / len(last7)
                  if last7 else 0.0)

    return [
        math.log(sust + 1.0),                    # log_sust
        math.log(med7 + 1.0),                    # logmed7
        math.log(last3xm + 1.0),                 # loglast3xm
        math.log(mean_last7 + 1.0),              # loglast7
        math.log(max(fav, 0.002)),               # logfav
        math.log(max(sess, 0.5)),                # logsess
        slope,                                   # slope
        slope7,                                  # slope7
        corr,                                    # corr
        math.log((mean_last7 + 1.0) / (mean_first7 + 1.0)),  # growth
        math.log(visits + 1.0),                  # logvis
        math.log(max(days, 1.0)),                # days
        drop,                                    # drop
        peak / total if total > 0 else 0.0,      # spike
        math.log(peak / max(1.0, med7)),         # spike_ratio
        1.0 if imax >= n - 3 else 0.0,           # recent_peak
        frac_above,                              # frac_above
        math.log((mean_last3 + 1.0) / (med7 + 1.0)),  # log_infl
        math.log(max(1.0, 100000.0 - visits)),   # log_need
    ]


def _score_game(game):
    feats = _features(game)
    z = _W[-1]
    for w, mu, sd, x in zip(_W, _MU, _SD, feats):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    return math.exp(z) / (1.0 + math.exp(z)) if z > -30 else 0.0


def _week_kind(games):
    """Classify the week from the established games (>= 25k visits).

    Returns (frac_up, mean_log_growth) of second-half vs first-half daily
    visits.  Viral weeks drift up across the whole platform, dead weeks
    drift down; quiet and normal sit in between.  Falls back to all games
    when a snapshot has almost no established games.
    """
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    pool = est if len(est) >= 5 else games
    if not pool:
        return 0.0, 0.0
    ups = 0
    logs = []
    for g in pool:
        d = list(g.get("daily_visits") or [])
        h = len(d) // 2
        first = sum(d[:h])
        last = sum(d[h:])
        if last > first:
            ups += 1
        logs.append(math.log((last + 1.0) / (first + 1.0)))
    return ups / len(pool), sum(logs) / len(logs)


def _list_length(frac_up, mean_log):
    if frac_up >= 0.75 or mean_log >= 0.22:
        return 10  # viral: denominator is capped, long lists pay
    if frac_up < 0.22 and mean_log < 0.02:
        return 0   # dead week: only an empty list scores
    if frac_up >= 0.45:
        return 5   # normal week
    return 3       # quiet week


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    frac_up, mean_log = _week_kind(games)
    k = _list_length(frac_up, mean_log)
    if k == 0:
        return []
    scored = []
    for game in games:
        if (game.get("visits") or 0) >= 25000:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        scored.append((_score_game(game), gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def main(input_dir="/input", output_dir="/output"):
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    for name in names:
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, name[:-3] + ".out")
        with open(in_path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = rank_snapshot(snapshot)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked},
                               separators=(",", ":")) + "\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if len(args) > 0 else "/input",
         args[1] if len(args) > 1 else "/output")
