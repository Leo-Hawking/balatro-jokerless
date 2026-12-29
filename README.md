# Balatro Jokerless

A simulator for Balatro's Jokerless challenge, and a player that learned the game in it. The goal is to beat Ante 8 as often as possible.

- **Simulator**: written in Rust with a Python interface. Its rules have been compared step by step with the original game, version 1.0.1o-FULL. Complete, tagged `v1.0`.
- **Player**: two small neural networks, one for hands and one for the shop, trained by reinforcement learning. Version 1 wins 28.5% of its games.

## Which document to read

| To do this | Read |
|---|---|
| See what was built and how far it was verified | [docs/report.html](docs/report.html), in a browser |
| Train the player, measure it, find a module | [docs/TRAINING.md](docs/TRAINING.md) |
| Learn what was tried and what failed | [docs/TRAINING_LOG.md](docs/TRAINING_LOG.md), in Chinese |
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

Tests that compare with the original also need the game files in `vendor/`. Prepare them from your own copy of the game as described in PLAN section 3.2. Without them those tests are skipped.

Training also needs PyTorch (2.16 was used) and is practical only with an NVIDIA GPU. The tests in `tests/training` run without one and are skipped when PyTorch is missing.

## Layout

| Directory | Contents |
|---|---|
| `engine/` | The simulator. `game.rs` game flow, `score.rs` scoring, `rng.rs` both random number sources, `env.rs` training interface, `observe.rs` visible state |
| `py/` | Python bindings, with type stubs in `balatro_rl.pyi` |
| `training/` | The player and its training. `studies/` holds one-off measurements, `reporting/` builds the HTML reports |
| `oracle/` | Runs the original code headless as the ground truth; `real/` holds the real-game checks |
| `diff/` | Comparison tools: scoring, full replays, Monte Carlo, real-game logs |
| `tables/` | Values exported from the original by `oracle/export_tables.lua`; do not edit by hand |
| `tests/` | Python tests |
| `vendor/`, `data/` | Original game files; trained players, saved games, reports. Local only, not committed |

## For the next agent

- **Follow [docs/WORKFLOW.md](docs/WORKFLOW.md)**: one branch and one worktree per task, and no direct commits to `main`.
- **After changing rules in `engine/src/`**, run at least `cargo test --release` and `pytest`. Before tagging a new version, rerun the 1-million-step replay (about 40 minutes with 26 processes) and Monte Carlo (about 17 minutes with 24 processes).
- **Training and search may take information only from `observe()`.** `clone()` also copies the deck order and random numbers, so call `resample_hidden()` before searching.
- **Do not train with original seeds.** Integer seeds use fast random numbers; string seeds are only for reproducing original games.
- **If `cargo` prints nothing and hangs**, put `RUSTC_WRAPPER=` in front of the command to bypass `sccache`.
- **`oracle/real/` launches copies of the game on the Windows desktop.** Ask the user before running it.
- `vendor/` must never be committed, uploaded or pasted into documents.
- Documents are in English, except the training log. Code comments and tool output are in Chinese.
