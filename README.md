# Undervisited Radar — make.fun bounty entry

A forecaster that reads one simulated snapshot of Roblox game records and
ranks the under-25,000-visit titles most likely to pass 100,000 visits
within the next 30 days. Written for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/gmnotmg-dotcom/makefun-roblox-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/gmnotmg-dotcom/makefun-roblox-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## How it works

`main.py` (Python 3.13, standard library only, deterministic) reads every
`.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes a matching
`.out` with `{"ranked": [...]}` in `MAKEFUN_OUTPUT_DIR` (default
`/output`): at most 10 eligible game ids (under 25,000 visits), likeliest
breakout first, or an empty list when the week looks like one where
nothing breaks out.

The forecaster is a logistic regression fitted on the kit's 12 public
practice snapshots (2,325 eligible games, 68 breakouts). The signal that
separates a real breakout from a one-day spike or a fizzle is sustained,
smooth growth over the full 14 days: a Theil–Sen log-slope over all 14
days, the residual scatter around that log-linear fit, and how often the
daily counts actually rise. A spike shows up as a big residual and a last
day far above the fitted level, and scores badly. Staying power shows
noisily in the favorites share and the session length, and old games
growing slowly almost never break out, so both enter the model. A
week-level gate uses the platform drift (established games' last-week /
first-week visit ratio and the median growth slope): in a week where
nothing broke out the whole platform drifts down, so the answer is the
empty list — the only way to pass such a week.

## Local practice results (kit's own checker)

| case | score | bar 0.4 |
|------|------:|---------|
| ex1 | 1.000 | pass |
| p01 (quiet) | 0.000 | fail |
| p02 (quiet) | 0.586 | pass |
| p03 (quiet) | 0.469 | pass |
| p04 (normal) | 0.416 | pass |
| p05 (normal) | 0.429 | pass |
| p06 (normal) | 0.501 | pass |
| p07 (viral) | 0.709 | pass |
| p08 (viral) | 0.936 | pass |
| p09 (viral) | 0.492 | pass |
| p10 (no breakout) | 1.000 | pass |
| p11 (no breakout) | 1.000 | pass |
| p12 (no breakout) | 1.000 | pass |

12 of 13 dev examples pass (92 of 100 dev points). The one miss, p01,
is a quiet week whose two breakouts are a 3-day launch and a slow
grower that the model ranks below its confidence gate. Leave-one-week-out
validation on the practice set gives the same picture (9 of 12 pass at
bar 0.4), so the result is not an artefact of fitting on the practice set.

Runs in ~0.3 s for all 13 examples (2 s cap per case), deterministic:
two runs write byte-identical outputs.
