# Versions and commands

## Original game

| Item | Value |
|---|---|
| Version (`version.jkr`) | 1.0.1o-FULL |
| Platform tag | PROD_PC_Console |
| `Balatro.exe` size | 56,381,239 bytes |
| `Balatro.exe` SHA-256 | `0d75fe164accf3312734d4b37ac98788dd15f0b8e4f9bb8b7f90c4e59de93f47` |
| Frozen on | 2026-12-24 |

Real-game spot checks must use the same version. To check: `cd vendor && sha256sum -c Balatro.exe.sha256`

## Toolchain

| Tool | Version |
|---|---|
| LuaJIT (Linux) | 2.1.1761786044 (Ubuntu package 2.1.0+openresty20251030-1) |
| LuaJIT (`lua51.dll` shipped with the game) | 2.0.5. Its `pairs` order differs from the one above, see MECHANICS item 19 |
| Rust | 1.100.1 |
| Python | 3.14 |

Install LuaJIT with `sudo apt install luajit`, or unpack it into the repository without root:

```bash
mkdir -p .tools/deb && cd .tools/deb
apt-get download luajit libluajit-5.1-2
for d in *.deb; do dpkg-deb -x "$d" ../luajit; done
```

`oracle/luajit` picks whichever copy it can find.

## Build and test

```bash
cargo test
source .venv/bin/activate
maturin develop --release -m py/Cargo.toml
pytest
```

The original-game driver tests take about 2 minutes. Split into groups that run at the same time they take only half a minute, for example `pytest tests/test_oracle.py -k settled`.

The scoring comparison can run on its own. `--full` goes through the complete play flow and `--seed` picks a different batch of situations:

```bash
cargo run --release -p balatro-diff -- --hands 1000000
cargo run --release -p balatro-diff -- --full --hands 1500
```

Full-game replay comparison. 1 million steps take about 30 to 40 minutes with 26 processes. At 1 million steps the coverage table must be met as well, otherwise the exit code is non-zero:

```bash
cargo run --release -p balatro-diff -- --replay --steps 1000000 --jobs 26
cargo run --release -p balatro-diff -- --replay --seed 1 --game 25    # rerun one game and print every step
```

`--speed` is the speed of the original animations. The default 4096 only shortens waiting; `--speed 4` is the game's own maximum and is used to spot-check that the speed does not change results.

Monte Carlo, with results written to [MONTE_CARLO.md](MONTE_CARLO.md):

```bash
cargo run --release -p balatro-diff -- --monte-carlo --jobs 26 --output docs/MONTE_CARLO.md
```

Information-leak and training-interface tests (already part of the `cargo test` and `pytest` runs above). See [API.md](API.md) for details and throughput:

```bash
cargo test --release -p balatro-engine --test leak
pytest tests/leak
```

For the real-game spot checks see [oracle/README.md](../oracle/README.md).

If `cargo` prints nothing and hangs, the `sccache` server has most likely failed to start. Put `RUSTC_WRAPPER=` in front of the command to bypass it.

Tests that need the game DLL run through PowerShell from WSL2 and read the game directory on the D: drive by default. Set `BALATRO_DIR` if yours is elsewhere. They are skipped when it is not found.

## Latest rerun

On 2026-12-29, after `guess.rs` was added to the engine and the training interface was extended. If anything in `engine/src/` changes, run these again before tagging a version.

| Check | Result |
|---|---|
| Full replays | 10,844 games, 1,003,950 steps, 0 differences; coverage table met. In 55 games the original itself crashed: Cerulean Bell with hand and deck both empty, see [DIVERGENCES.md](DIVERGENCES.md) |
| Scoring | 1,000,000 random hands, 0 differences |
| Monte Carlo | All 261 rows pass. [MONTE_CARLO.md](MONTE_CARLO.md) shows the run made for `v1.0` |
| Real game | The 20-game batch was not repeated. The trained player's own games there, more than 1,100 steps on 2026-12-28, matched at every step ([TRAINING_LOG.md](TRAINING_LOG.md), entry 41) |

## Re-exporting the value tables

```bash
oracle/luajit oracle/export_tables.lua vendor/balatro_src tables
oracle/win/run.sh oracle/win/hand_order.lua <any empty file> tables/hand_pairs_order.json
```
