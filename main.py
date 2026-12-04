"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) most likely to reach 100,000
total visits within 30 days, to /output/<id>.out.

Method: a logistic regression fitted offline on the competition's 12
public practice snapshots (labels rebuilt from the published outcomes),
with the fitted weights and feature normalization constants embedded
below as data. Features describe each game's recent level, growth,
trend quality, staying power (favorites share, session length) and
headroom to 100k. A platform-drift statistic from the established games
classifies the week: dying weeks answer empty, and the pick cap grows
with the drift band. Only games whose model probability clears a fixed
threshold are picked (a lower threshold in quiet weeks, where the fitted
model is systematically under-confident). Picks are ordered by the model
logit plus a headroom recalibration term: leave-one-snapshot-out
cross-validation on the practice snapshots showed the fitted weights
under-use headroom (recent level versus the daily rate still needed to
reach 100k), and adding half the raw headroom to the ranking logit
improved every held-out fold's ordering without changing any fold's
gate decisions adversely.

Python 3.13, standard library only, deterministic, no network.
"""

import json
import math
import os
import statistics

# --- fitted model (offline training on the 12 practice snapshots) ---
BIAS = -3.9760617921963277
WEIGHTS = [
    0.0,
    0.09003033349135273,
    -0.007199585148870578,
    -0.0593262939687644,
    -0.07765150426601417,
    0.13091451454077246,
    0.3354304459755181,
    0.010314444219807388,
    -0.05831343795389764,
    0.11967779850009751,
    0.09746243196373182,
    -0.1488397437759643,
    -0.0252953922645782,
    0.08727757359084148,
    0.20154346741871698,
    0.13165810047007748,
    0.034258638284111756,
    -0.06731723028369424,
    0.07585721303224231,
    0.15069369067752866,
    0.11696963043356902,
    0.11815463048232479,
    0.1793599732253741,
    0.1625193255376326,
    0.44042271347840795,
    0.16688975592985714,
]
MEANS = [
    0.0,
    4.084460925793641,
    0.4373590841001366,
    1.2617887658392986,
    0.015251570187278359,
    0.38477518617973955,
    0.505126620094362,
    1.5608874608135195,
    2.1619707498303113,
    5.246721000601697,
    13.71815053763441,
    3.5727746340272715,
    2.8299820648255922,
    -3.9613238496201673,
    1.9711456980716642,
    5.209751065657464,
    0.14365591397849461,
    0.27790743209504853,
    0.7530336388102459,
    1.895182795698925,
    8.06029058782559,
    -2.066216116984093,
    4.7122287438902815,
    0.007482854701893148,
    -0.5938599904498302,
    0.2276606514502136,
]
STDS = [
    1.0,
    1.9268975857252708,
    1.034652500791637,
    2.817698807605464,
    0.08694058907768588,
    0.3352519819896492,
    0.18174758557063733,
    1.5329724178101665,
    2.9742349616152337,
    2.9846974926636682,
    7.252476449048634,
    1.581743115502804,
    3.1049434476834983,
    1.9647184761488832,
    1.9597002875942546,
    5.098663423705391,
    0.3507404914712557,
    1.2543262658554613,
    2.1821008098649397,
    5.362115857752616,
    1.3149902098839392,
    1.8285704480975562,
    1.5461124279882392,
    0.06580225718769939,
    1.0435492047438644,
    0.6715491986186106,
]

# --- decision policy (tuned by leave-one-snapshot-out cross-validation) ---
DIE_CUT = 0.80      # below this platform drift: answer empty
QUIET_CUT = 0.95    # drift below this: quiet week, looser gate below
VIRAL_CUT = 1.30    # drift at/above this: viral week, cap 10 picks
CAP_QUIET = 6
CAP_NORMAL = 8
CAP_VIRAL = 10
THRESHOLD = 0.25    # minimum model probability for a pick
THRESHOLD_QUIET = 0.15  # quiet weeks: the model runs under-confident, so
# a lower gate plus the larger cap lets genuinely rising games surface
HEADROOM_BOOST = 0.5    # ranking-logit bonus per unit of raw headroom
# (feature 13); selected by LOSO over {0, 0.2, ..., 0.8} -- every fold
# chose 0.5-0.6 and no held-out fold scored worse than the unboosted
# ranking, while several scored clearly better


def game_features(game):
    """Feature vector for one game, from the snapshot alone."""
    dv = [float(x) for x in game.get("daily_visits", [])]
    if not dv:
        dv = [0.0]
    visits = float(game.get("visits", 0))
    favorites = float(game.get("favorites", 0))
    sess = float(game.get("avg_session_min", 0.0))
    days_rel = max(1, int(game.get("days_since_release", 1)))

    n = len(dv)
    half = max(1, n // 2)
    first = dv[:half]
    last = dv[n - half:]
    recent = statistics.median(dv[n - min(7, n):])
    first_med = statistics.median(first)
    growth = math.log((statistics.median(last) + 1.0) / (first_med + 1.0))
    growth = max(-3.0, min(3.0, growth))

    # log-linear slope and fit quality over the nonzero days
    pts = [(i, math.log(v)) for i, v in enumerate(dv) if v > 0]
    nz = len(pts)
    slope = 0.0
    r2 = 0.0
    if nz >= 3:
        mx = sum(p[0] for p in pts) / nz
        my = sum(p[1] for p in pts) / nz
        sxx = sum((p[0] - mx) ** 2 for p in pts)
        sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
        if sxx > 0:
            slope = sxy / sxx
            ss_tot = sum((p[1] - my) ** 2 for p in pts)
            ss_res = sum((p[1] - (my + slope * (p[0] - mx))) ** 2 for p in pts)
            if ss_tot > 0:
                r2 = max(0.0, 1.0 - ss_res / ss_tot)
    slope = max(-1.0, min(1.0, slope))

    # share of day-to-day increases once the game has started
    inc = 0
    pairs = 0
    started = False
    for i, v in enumerate(dv):
        if v > 0:
            started = True
        if started and i > 0:
            pairs += 1
            if dv[i] > dv[i - 1]:
                inc += 1
    inc_share = inc / pairs if pairs else 0.0

    spike = max(dv) / (recent + 1.0)
    last_ratio = min(10.0, dv[-1] / (recent + 1.0))
    fav_share = favorites / visits if visits > 0 else 0.0
    sess_c = min(sess, 30.0)
    log_days = math.log(days_rel)
    log_recent = math.log(recent + 1.0)
    needed_daily = max(1.0, (100000.0 - visits) / 30.0)
    headroom = math.log((recent + 1.0) / needed_daily)
    sweet = math.exp(-((growth - 0.9) / 0.9) ** 2)
    is_new = 1.0 if nz <= 5 else 0.0

    last3 = sum(dv[n - min(3, n):]) / min(3, n)
    # projected end-of-month total if the fitted trend persisted
    gday = max(-0.05, min(0.35, slope))
    proj = visits
    lvl = max(recent, dv[-1] * 0.5)
    for t in range(1, 31):
        proj += min(lvl * math.exp(gday * t), 200000.0)
    proj_log = math.log(proj / 100000.0)

    return [
        1.0,
        log_recent,
        growth,
        growth * growth,
        slope,
        r2,
        inc_share,
        math.log(spike + 1.0),
        last_ratio,
        fav_share * 100.0,
        sess_c,
        log_days,
        (log_days - 3.0) ** 2,
        headroom,
        fav_share * 100.0 * sweet,
        sess_c * sweet,
        is_new,
        is_new * log_recent,
        is_new * fav_share * 100.0,
        is_new * sess_c,
        math.log(visits + 1.0),
        proj_log,
        math.log(last3 + 1.0),
        slope * r2,
        proj_log * r2,
        growth * r2,
    ]


def logit(feats):
    s = BIAS
    for j in range(1, len(WEIGHTS)):
        s += WEIGHTS[j] * (feats[j] - MEANS[j]) / STDS[j]
    return max(-30.0, min(30.0, s))


def probability(feats):
    return 1.0 / (1.0 + math.exp(-logit(feats)))


def rank_key(feats):
    """Ordering score: model logit recalibrated with a headroom term.

    feats[13] is headroom -- log(recent level / daily rate still needed
    to reach 100,000 visits). The offline fit nearly ignores it, but a
    game already close to the required daily rate needs far less future
    growth than one at the same model probability with a wide gap, and
    LOSO cross-validation favoured ranking the close-gap games first.
    """
    return logit(feats) + HEADROOM_BOOST * feats[13]


def platform_drift(games):
    """Median over established games of last-3-days / first-3-days level."""
    ratios = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            dv = g.get("daily_visits", [])
            if len(dv) >= 6:
                a = sum(dv[:3]) / 3.0
                b = sum(dv[-3:]) / 3.0
                ratios.append(b / (a + 1.0))
    if not ratios:
        return 1.0
    return statistics.median(ratios)


def rank_games(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift < DIE_CUT:
        return []
    if drift < QUIET_CUT:
        cap = CAP_QUIET
        threshold = THRESHOLD_QUIET
    elif drift < VIRAL_CUT:
        cap = CAP_NORMAL
        threshold = THRESHOLD
    else:
        cap = CAP_VIRAL
        threshold = THRESHOLD
    scored = []
    for g in games:
        if g.get("visits", 0) < 25000:
            feats = game_features(g)
            if probability(feats) >= threshold:
                scored.append((g["id"], rank_key(feats)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [gid for gid, _ in scored[:cap]]


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    stem = name[:-3]
    out_path = os.path.join(out_dir, stem + ".out")
    payload = json.dumps({"ranked": ranked})
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(payload + "\n")


if __name__ == "__main__":
    main()
