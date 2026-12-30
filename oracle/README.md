# Original-game driver

Runs the unpacked original code headless and provides the ground truth. Needs `vendor/balatro_src`; section 3.2 of [docs/PLAN.md](../docs/PLAN.md) explains how to prepare it.

```python
from client import Oracle
with Oracle() as o:
    o.start("BBBBBBB")
    state = o.step("play_blind")
    state = o.step("play", cards=[1, 2])
```

You can also run `oracle/luajit oracle/driver.lua vendor/balatro_src tables` directly, with one JSON command per line in and one JSON reply per line out. With `ORACLE_DEBUG=1`, the original `print` output goes to standard error.

## Commands

| Command | Parameters | Effect |
|---|---|---|
| `start` | `seed`; optional `speed` (default 4), `score_scale` | Start Jokerless with the given seed. `score_scale` scales the target score, for testing only |
| `step` | `action` and its parameters | Execute one action and advance to the next decision |
| `dump` | optional `wait` | Return the state. `wait` idles for some frames first |
| `set_state` | `state` | Change the state directly. For the fields see `simple` and `commands.set_state` in `driver.lua` |
| `call` | `func`, `args`; optional `settle` | Call an original function such as `G.GAME.blind:get_type`. The argument `{"$": "G.hand.cards.1"}` refers to an original object |

`score_batch` is used by `diff/` to compare scoring in bulk. Its format is in [lib/score_batch.lua](lib/score_batch.lua). It skips animations, and the process exits when it is done.

Success returns `{"ok":true,"frames":…,"state":…,"result":…}`. An illegal action returns `{"ok":false,"illegal":reason}` and leaves the state unchanged. Any other error returns `{"ok":false,"error":reason}`, after which the driver should be restarted. With `"quiet":true` only the phase is returned, not the full state.

## Actions

`play_blind`, `skip_blind`, `reroll_boss`, `play {cards}`, `discard {cards}`, `buy_card {index}`, `buy_and_use {index}`, `buy_voucher {index}`, `open_pack {index}`, `reroll`, `leave_shop`, `pick {index, targets}`, `skip_pack`, `use {index, targets}`, `sell {index}`

- Positions start at 1 and follow the order of the arrays in the state. (The Python training interface starts at 0.)
- The order of `cards` and `targets` is the desired left-to-right order. The driver rearranges the cards first, as if the player dragged them. Death turns the left card into the right one.
- Cashing out is automatic.

## Differences from playing the original

- No graphics, sound or saves. The driver advances time by 1/60 second per frame and never reads the real clock.
- Everything is unlocked, the tutorial is completed and animations run at 4x speed.
- The poker hand table is iterated in the order of the LuaJIT shipped with the game (MECHANICS item 19).
- Packs can be skipped with 0 cards in the deck ([docs/DIVERGENCES.md](../docs/DIVERGENCES.md)).

## Real-game spot checks (`real/`)

These confirm that replacing graphics and timing in the driver did not change any result (PLAN section 8.3). You need WSL2, the game on Windows, and `winmm.dll` from [lovely 0.10.0](https://github.com/ethangreen-dev/lovely-injector/releases/tag/v0.10.0) (archive SHA-256 `7f481f984ab8ee633c90ce18220c88a2da8f93ca86b6c3e3ff70a725c05807ab`).

```bash
cargo run --release -p balatro-diff -- --probe-plan <dir> --jobs 4    # generate the actions of 20 games
oracle/real/run.sh <winmm.dll> <dir> 4                                # run the real game; 4 windows appear on the desktop
cargo run --release -p balatro-diff -- --probe-check <dir> --jobs 4   # check the logs step by step
```

`run.sh` uses only a copy of the game in the Windows temp directory and deletes it afterwards. The Steam installation is not modified, and saves go into the copy's own directory. The copy has no Steam DLL; `probe.lua` replaces it with an empty module, so achievements and cloud saves are not affected. Poker hands are iterated in the game's own order, with no replacement.

### Watching a policy play

`--games <file>` replaces the 20 generated games with recorded ones, one JSON object per line: `{"seed", "title", "actions", "notes"}`. Actions use the format of the Python training interface; `--probe-plan` converts the hand positions, because that interface lists face-down cards last. `python -m training.replay RUN SEED --watch <dir>/games.jsonl` writes such a file: a trained player plays seeds of the original game and notes what it thought.

A fifth argument `show` makes the copies play slowly in 1280x720 windows. The game itself runs in English; `GAME_LANGUAGE=zh_CN`, for example, changes that. The first window plays the game's music and sounds at the default volume; the others are silent. One window takes about 4.8 seconds per action at `SPEED=2` and 2.8 at `SPEED=4`:

```bash
cargo run --release -p balatro-diff -- --probe-plan <dir> --jobs 1 --games <dir>/games.jsonl
SPEED=4 FROM=8 FILM=20 FFMPEG=<ffmpeg> oracle/real/run.sh <winmm.dll> <dir> 1 90 show
cargo run --release -p balatro-diff -- --probe-check <dir> --jobs 1 --games <dir>/games.jsonl
```

- Cards are selected one by one and moved into the order that scores most before they are played: additive effects on the left, multiplicative ones on the right.
- When the hand holds face-down cards, it first clicks both sort buttons, as a player would to narrow them down, then restores the order the plan expects.
- The panel in the empty joker area shows `title`, the `rows` of each note (a move and its probability; `columns` names the numbers), and `dark` (what the face-down cards can be).
- `SPEED` is the game speed, 2 by default and 4 at most; the pauses before each action shrink with it.
- `FROM` is the Ante to start watching at. Everything before it is fast-forwarded, about 20 seconds for seven Antes: the game takes many ordinary steps per frame, without drawing, sound or pauses, so the result is the same.
- `FILM` is the number of frames saved per second, 0 by default; `film.py` turns them into one MP4 per game in `<dir>`: `0-01.mp4` is the first game of window 0. `sound.ps1` records the sound of window 0 and nothing else on the computer (Windows 10 version 2004 or later), and `film.py` adds it to the films of that window. With several windows (`--jobs 3`, `run.sh … 3 90 show`) the games are filmed at the same time.
- Closing a window ends its game. `--probe-check` then reports how many steps matched before that point.
