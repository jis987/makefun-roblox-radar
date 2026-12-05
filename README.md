[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/jis987/makefun-roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/jis987/makefun-roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Roblox Breakout Forecaster

**A Roblox breakout forecaster in a single dependency-free TypeScript file.** Given one snapshot of game records, it ranks the undervisited games (under 25,000 visits) likeliest to pass 100,000 visits within the next 30 days, likeliest first. Practice-set results (kit checker): **9 of 13 cases pass at the 0.4 bar**, including the worked example at exactly 1.0 and all three no-breakout weeks answered with an empty list (score 1.0 each).

## How it works

`main.ts` is self-contained (Node 22, no dependencies, no network, no clock reads). Three small models vote on every eligible game and their probabilities are averaged:

1. a logistic regression on breakout (yes/no);
2. a ridge regression on log 30-day visits, turned into a crossing probability with its residual spread;
3. a ridge regression on the game's implied future daily growth rate, projected forward 30 days from its recent level.

Features come from the 14 daily counts after despiking (any day over 3× the game's median day is replaced by the median — one-day spikes fade within days), plus favorites ratio, session length, age, and two fading-spike signals (peak-to-last-day ratio and days since the peak day — a game whose peak was today is still rising; one whose peak was six days ago is dead). The snapshot's platform drift (whole platform's last-half vs first-half daily visits) gates the empty list: below 1.075 the week looks like a no-breakout week and the answer is `[]`. List length grows with drift (quiet weeks hold 2–4 breakouts, viral weeks 11–18): `k = 4 + 12 × (drift − 1)`, clamped to 3–10, and only games with probability ≥ 0.08 are listed. Deterministic: the same input always writes the same bytes; each case runs in ~0.2 s, well inside the 2 s cap.

## Run

```sh
node main.ts
```

It reads `$MAKEFUN_INPUT_DIR/<id>.in` (falling back to `/input/<id>.in`) and writes `$MAKEFUN_OUTPUT_DIR/<id>.out` (falling back to `/output/<id>.out`).
