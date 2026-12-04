[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Hellboys87/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Hellboys87/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A forecaster that reads one snapshot of Roblox game records and ranks the
games under 25,000 total visits most likely to pass 100,000 visits within
the next 30 days, likeliest first.

## How it works

`main.py` (Python 3.13, standard library only, deterministic, no network)
scores every eligible game with a logistic regression that was fitted
offline on the competition's 12 public practice snapshots — training
labels rebuilt from the published end-of-month outcomes — and ships with
the fitted weights and feature normalization constants embedded as data.

Each game is described by features built only from the snapshot:

- robust recent level (median of the last 7 daily visits, so a one-day
  spike cannot inflate it) and the last-3-days level;
- growth between the first-half and second-half robust levels, plus its
  square, so both flat games and unsustainable rockets are discounted;
- the log-linear trend slope over the nonzero days, its fit quality
  (R²), their interactions, and the share of day-to-day increases;
- a spike ratio and last-day ratio that penalize one-day wonders;
- staying power: favorites share and capped session length, interacted
  with a sustained-growth "sweet spot" indicator;
- headroom: the recent level against the daily rate still needed to
  reach 100,000 visits, and a projected end-of-month total if the fitted
  trend persisted;
- age (log days since release, and its square) and separate terms for
  brand-new games with only a few nonzero days.

## Week-type adaptation

The kind of week is not labeled, so the program measures platform drift
itself: the median over established games (25,000+ visits) of the ratio
between their last-3-days and first-3-days visit levels.

- Drift below 0.80 — a dying week: answer an empty list.
- Drift below 0.95 — a quiet week: at most 2 picks.
- Drift below 1.30 — a normal week: at most 8 picks.
- Otherwise — a viral week: at most 10 picks.

Only games whose model probability is at least 0.25 are picked. The
drift cuts, caps and threshold were chosen by leave-one-snapshot-out
cross-validation over the 12 practice snapshots, optimizing the contest
score itself: that validation answers all three no-breakout snapshots
with an empty list, reaches at least 0.4 on 11 of the 12 snapshots, and
averages about 0.66.

## Running it

The program reads the single `.in` file in `/input` and writes
`{"ranked": [...]}` to `/output/<same stem>.out`:

    python3.13 main.py

It runs in a few hundredths of a second per snapshot and produces
byte-identical output on repeated runs.
