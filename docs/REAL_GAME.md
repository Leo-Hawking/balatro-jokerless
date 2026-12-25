# Real-game spot check report

2026-12-25. The method is in PLAN section 8.3 and the steps are in [oracle/README.md](../oracle/README.md).

- Result: 20 games, 1,711 steps, with the full state and all random streams compared at every step. Zero differences. 6 of the games finished all eight Antes (at least 5 were required).
- Environment: Windows version 1.0.1o-FULL, with the same `Balatro.exe` hash as in [VERSION.md](VERSION.md); lovely 0.10.0, without Steamodded; the game's own 4x speed, with real timing and animations.
- Differences from a player's normal setup: it ran on a copy of the game, the Steam module was replaced by an empty one, everything was unlocked, and the window was muted and took no mouse or keyboard input.
- All 15 actions were executed. The rarest was the Boss reroll, only once.
- Actions and logs are in `data/real/` on the local machine (`data/` is not committed). After unpacking `log_*.jsonl.gz` they can be checked again with `--probe-check`.

| Seed | Target score factor | Steps | Result | Real-game time (s) |
|---|---|---|---|---|
| 672QFSQ1 | 0.02 | 156 | Lost | 308 |
| 1FL8YWRP | 0.000001 | 132 | Won | 270 |
| TWIHVSVR | 0.1 | 60 | Lost | 117 |
| 4L9Y27QG | 0.1 | 42 | Lost | 87 |
| D4HXDWIV | 0.1 | 26 | Lost | 56 |
| H3DNQL55 | 0.3 | 25 | Lost | 54 |
| 5SBJM73M | 0.0001 | 155 | Won | 324 |
| 5L21C1LG | 0.0001 | 137 | Won | 293 |
| NTCBWFHS | 0.02 | 52 | Lost | 121 |
| YBDG99FB | 0.1 | 44 | Lost | 86 |
| STKULI5Y | 0.3 | 39 | Lost | 81 |
| 8FQXE7IM | 0.000001 | 152 | Won | 329 |
| B4CDI5TQ | 0.000001 | 137 | Won | 280 |
| GCHC5HXD | 0.02 | 54 | Lost | 112 |
| Q8SNZAAP | 0.1 | 45 | Lost | 91 |
| 3P88ALWA | 0.3 | 28 | Lost | 59 |
| KGNBZ4K3 | 0.0001 | 146 | Won | 304 |
| LMSN985P | 0.02 | 139 | Lost | 284 |
| 5IZ8XY5K | 0.02 | 102 | Lost | 209 |
| H1SRXVR2 | 0.3 | 40 | Lost | 86 |
