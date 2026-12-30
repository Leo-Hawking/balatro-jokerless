# Branches and worktrees

One task = one branch = one worktree = one agent. This keeps parallel agents from overwriting each other.

## Branches

- **`main` must always build and pass its tests.** Never commit to it directly; changes arrive only by merging a branch.
- **Never rewrite pushed history on `main` or move `v*` tags.** The commit hashes serve as dated evidence of the work. No force pushes to `main`.
- Name branches `type/topic` in lower case, for example `feat/array-observe`:

| Type | For |
|---|---|
| `feat/` | New functionality |
| `fix/` | Bug fixes |
| `docs/` | Documents only |
| `exp/` | Experiments and training runs. May be abandoned; merge only the parts worth keeping |

- Start from the latest `main` and keep branches short-lived. If two tasks touch the same files, finish one first.

## Worktrees

- The main checkout `~/balatro-jokerless` stays on `main` and is not used for development.
- Worktrees live **outside** the repository, in `~/balatro-jokerless-worktrees/`, named after the branch with `/` replaced by `-`.

Create one:

```bash
cd ~/balatro-jokerless
git fetch origin && git merge --ff-only origin/main
git worktree add ../balatro-jokerless-worktrees/feat-array-observe -b feat/array-observe main
cd ../balatro-jokerless-worktrees/feat-array-observe
```

Files that are not committed do not appear in a new worktree. Set them up like this:

```bash
ln -s ~/balatro-jokerless/vendor vendor      # original game files, read-only
ln -s ~/balatro-jokerless/.tools .tools      # LuaJIT; only if ~/balatro-jokerless/.tools exists
python3 -m venv .venv && source .venv/bin/activate
pip install "maturin>=1.17,<2" pytest numpy scipy
maturin develop --release -m py/Cargo.toml
```

- **Every worktree needs its own `.venv` and `target/`.** A shared `.venv` would import the package built from another branch.
- **Do not link `data/`.** Each worktree writes to its own. Copy results worth keeping to `~/balatro-jokerless/data/<branch>/` before removing the worktree.
- **Only one heavy job at a time across all worktrees** (replays, Monte Carlo, training). They share the same 12 GB of memory and 32 threads.

## Merging and pushing

1. Commit on the branch. The message says what changed and why.
2. Rebase onto the latest `main`: `git fetch origin && git rebase origin/main`.
3. Run the checks in the worktree: `cargo test --release` and `pytest`. After changing rules in `engine/src/`, also run the comparisons listed in the README.
4. **Merge and push to `main` only when the user has asked for it.** Then:

```bash
cd ~/balatro-jokerless
git merge --ff-only feat/array-observe
git push origin main
```

If `--ff-only` fails, `main` has moved on; go back to step 2. An unmerged branch may be pushed as a backup when the user agrees. After it has been pushed, use `--force-with-lease` if it had to be rebased, and only on your own branch.

Commits use the GitHub noreply address, never a personal one. Check with `git log -1 --format=%ae`.

## Cleaning up

```bash
git worktree list
git -C ../balatro-jokerless-worktrees/feat-array-observe status --short --ignored   # look before deleting
git worktree remove ../balatro-jokerless-worktrees/feat-array-observe
git branch -d feat/array-observe
```

- `git worktree remove` **also deletes ignored files** such as `data/`. Save them first.
- If `remove` or `branch -d` refuses, something is uncommitted or unmerged. Find out what it is; do not force it.
- Remove only worktrees and branches you created. Ask before touching anyone else's.
