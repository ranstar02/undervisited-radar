# Undervisited Radar

A forecaster for the make.fun bounty **"Undervisited Radar: Rank the Next
Roblox Breakout"** ($500): an offline program that reads one JSON snapshot of
Roblox game records and writes a ranked shortlist (at most 10) of the games
under 25,000 total visits most likely to pass 100,000 visits within the
following 30 days.

## Usage

The grader mounts one case at `/input/<id>.in` and reads the answer from
`/output/<id>.out`:

```
python3 main.py
```

It also accepts `<input> <output>` arguments, or reads the snapshot from
stdin and writes the answer to stdout when no case is mounted.

## How it picks

A logistic-regression scorer fitted on the kit's 12 public practice
snapshots (68 breakouts among 2,325 eligible games). Features come from each
game's 14 daily visit counts — current run-rate (median of the last 3 days),
a spike-robust growth slope, favorites share and session length as
staying-power signals, and how the level compares with the run-rate the game
still needs — plus a platform-wide dead-week gate that answers with an empty
list when the whole platform is flat and no game looks strong (a week where
nothing breaks out only scores for an empty list).

Leave-one-snapshot-out checks on the 12 practice snapshots pass 10 of 12
cases at the 0.4 bar (mean score 0.65), including all three no-breakout
weeks at a perfect 1.0.

Deterministic, standard library only, no network.
