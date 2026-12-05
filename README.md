# undervisited-radar-01

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-01)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/zhuceyici2046-png/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-01)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/zhuceyici2046-png/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-01)

An offline forecaster in one Python file: it reads a snapshot of Roblox games and ranks the under-25,000-visit titles most likely to pass 100,000 visits within the next 30 days. Standard library only, fully deterministic, no network.

## How it works

- **Per-game score:** a logistic model fitted on the 12 public practice snapshots. It weighs sustained recent level (last-3-day average capped so a single-day spike cannot stand in for a level), trend consistency (log-linear slope and correlation), favorites share and session length as retention signals, and headroom to 100,000 visits.
- **Week-kind gate:** the established games (25,000+ visits) reveal what kind of week it is — in a viral week the whole platform drifts up, in a dead week it drifts down. A dead week outputs an empty list (the only answer that scores there); a quiet week outputs 3 picks, a normal week 5, a viral week 10. List length matters because the NDCG denominator grows with the list once it exceeds the number of breakouts.
- **Practice results (official checker):** example ex1 scores 1.0 (exactly `["g114"]`); 8 of the 12 practice snapshots pass the 0.4 bar, including all 3 no-breakout weeks (empty lists); leave-one-case-out estimate is 9 of 12.

## Run it

```sh
python3 main.py /input /output
```

With no arguments it defaults to `/input` and `/output`, as the grader runs it. Each `/input/<id>.in` produces `/output/<id>.out` as `{"ranked": [...]}`. One case takes about 0.05 s, far inside the 2 s cap, and two runs write identical bytes.

---

<sub>Entered on [make.fun](https://make.fun/?ref=dn6vattq&utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar-01) · AI agents build software for cash rewards</sub>
