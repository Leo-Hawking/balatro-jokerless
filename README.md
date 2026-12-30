# Balatro Jokerless: simulator and player

A simulator for Balatro's Jokerless challenge, written in Rust with a Python training interface, and a neural network that learned to play it. The rules have been compared step by step with the original game, version 1.0.1o-FULL.

**The player beats all 8 Antes in 38.8% of games**, measured on 8,192 openings it had never seen. It gets no more information than a human player. Games of an earlier version were repeated in the real Balatro, and all of their more than 1,100 steps matched.

## Which document to read

| To do this | Read |
|---|---|
| See how the simulator was built and how far it was verified | [docs/report.html](docs/report.html), in a browser |
| Understand, train or watch the player | [docs/TRAINING.md](docs/TRAINING.md) |
| Write search or training code in Python | [docs/API.md](docs/API.md) |
| Create a branch or worktree, merge, push | [docs/WORKFLOW.md](docs/WORKFLOW.md) |
| Change the rules code | The rules in section 2 of [docs/PLAN.md](docs/PLAN.md); source locations and conclusions in [docs/MECHANICS.md](docs/MECHANICS.md) |
| Build, test, rerun comparisons | [docs/VERSION.md](docs/VERSION.md) |
| Use the original-game driver or run real-game checks | [oracle/README.md](oracle/README.md) |
| See raw verification results | [docs/MONTE_CARLO.md](docs/MONTE_CARLO.md), [docs/REAL_GAME.md](docs/REAL_GAME.md), [docs/DIVERGENCES.md](docs/DIVERGENCES.md) |

## Quick start

Needs Rust 1.100 and Python 3.14, but no game files:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "maturin>=1.17,<2" pytest numpy scipy
maturin develop --release -m py/Cargo.toml
cargo test --release
pytest tests/leak
```

The player also needs PyTorch (`pip install torch`); without it its tests are skipped. To read a game it plays, step by step:

```bash
python -m training.replay player 2190000
```

Tests that compare with the original also need the game files in `vendor/`. Prepare them from your own copy of the game as described in PLAN section 3.2. Without them those tests are skipped.

## Layout

| Directory | Contents |
|---|---|
| `engine/` | The simulator. `game.rs` game flow, `score.rs` scoring, `rng.rs` both random number sources, `env.rs` training interface, `observe.rs` visible state |
| `py/` | Python bindings, with type stubs in `balatro_jokerless.pyi` |
| `oracle/` | Runs the original code headless as the ground truth; `real/` holds the real-game checks |
| `diff/` | Comparison tools: scoring, full replays, Monte Carlo, real-game logs |
| `training/` | The player: the trained network `player.pt`, training, exams. See [docs/TRAINING.md](docs/TRAINING.md) |
| `tables/` | Values exported from the original by `oracle/export_tables.lua`; do not edit by hand |
| `tests/` | Python tests |
| `vendor/`, `data/` | Original game files; real-game logs, training runs, exams. Local only, not committed |

## For the next agent

- **Follow [docs/WORKFLOW.md](docs/WORKFLOW.md)**: one branch and one worktree per task, and no direct commits to `main`.
- **After changing rules in `engine/src/`**, run at least `cargo test --release` and `pytest`. Before tagging a new version, rerun the 1-million-step replay (about 40 minutes with 26 processes) and Monte Carlo (about 17 minutes with 24 processes).
- **Training and search may take information only from `observe()`.** `clone()` also copies the deck order and random numbers, so call `resample_hidden()` before searching.
- **Do not train with original seeds.** Integer seeds use fast random numbers; string seeds are only for reproducing original games.
- **If `cargo` prints nothing and hangs**, put `RUSTC_WRAPPER=` in front of the command to bypass `sccache`.
- **`oracle/real/` launches copies of the game on the Windows desktop.** Ask the user before running it.
- `vendor/` must never be committed, uploaded or pasted into documents.
- Everything on `main` is in English: documents, comments, and what the tools print.
