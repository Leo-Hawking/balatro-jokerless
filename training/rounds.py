"""One round of training from start to end, and exams that compare versions on the same openings.

    python -m training.rounds go START TAG --seeds 301 302 303 [--pool NAME]    # calibrate, train three times, average, exam. About 3 hours on an RTX 5060 Laptop
    python -m training.rounds calibrate START                             # START-fit: the same network with its value head adjusted to real results
    python -m training.rounds mean NAME RUN RUN RUN                       # average the parameters of several runs
    python -m training.rounds exam RUN [--fresh]                          # play the 8,192 exam openings; an exam that was played is not repeated
    python -m training.rounds tell RUN RUN …                              # results next to each other, with the difference to the first

A round that broke off is continued by giving the same command again.

Why three runs and an average: three trainings from the same start learn different things, partly by luck. The average of their parameters plays better than
each of them. It also makes the value head too pessimistic, because it learned from players that were weaker; calibrate corrects that before the next round."""

import argparse
import gzip
import pickle
import subprocess
import sys
import time

import numpy as np
import torch

from . import DATA, network
from . import pool as practice
from .crew import Crew, Start, play_out
from .learn import GOAL, Track, Train, last, name, roll_on, saved
from .splits import EXAM, FRESH, train_root

FOLDER = DATA / "exams"
CALIBRATION = 191  # number of the training run whose openings calibrate uses


def player(run):
    return network.load(saved(run)["net"]).eval()


def blend(states):
    """The average of several sets of parameters."""
    return {k: torch.stack([s[k].double() for s in states]).mean(0).to(v.dtype) for k, v in states[0].items()}


def mean(new, runs):
    (DATA / new).mkdir(parents=True, exist_ok=True)
    torch.save({"net": blend([saved(r)["net"] for r in runs]), "from": runs}, DATA / new / "policy_1.pt")


# ---------------------------------------------------------------- calibration


def shift(told, true, steps=30):
    """One constant per Ante, added to the logits, that makes the average of the estimates equal to the average of the results. told, true: decisions × Antes.
    Antes already beaten are estimated as exactly 1 and do not count."""
    by = np.zeros(told.shape[1])
    for k in range(told.shape[1]):
        on = told[:, k] < 1
        p, y = told[on, k].clip(1e-6, 1 - 1e-6), true[on, k]
        logit = np.log(p) - np.log1p(-p)
        for _ in range(steps if len(y) else 0):
            p = 1 / (1 + np.exp(-logit - by[k]))
            by[k] += np.clip((y - p).mean() / max((p * (1 - p)).mean(), 1e-6), -1, 1)
    return by.clip(-3, 3)


def calibrate(run, games=320, batches=9):
    """Play usual games as in training, and adjust the value head to how they really ended. Nothing else changes, and the result is saved as RUN-fit."""
    state, net = saved(run), player(run)
    crew, tracks, told, true = Crew(), {"play": Track(60 * games), "shop": Track(250 * games)}, [], []
    for b in range(batches):
        crew.start([Start(train_root(CALIBRATION, b * games + i)) for i in range(games)])
        roll_on(net, crew, tracks, Train.heat, np.inf)
        passed = {i: r["stage"] // 3 for i, r in crew.results().items()}
        for track in tracks.values():
            told.append(torch.cat([r[2] for r in track.rows]).double().cpu().numpy())
            true.append(np.array([passed[i] for i in np.concatenate(track.who).tolist()])[:, None] > np.arange(GOAL))
    crew.close()
    by = shift(np.concatenate(told), np.concatenate(true).astype(float))
    print(f"{run}: added to the value head, Antes 1 to 8:", by.round(3).tolist())
    state["net"]["far.net.2.bias"] += torch.from_numpy(by).to(state["net"]["far.net.2.bias"])
    (DATA / f"{run}-fit").mkdir(exist_ok=True)
    torch.save({"net": state["net"], "from": [run]}, DATA / f"{run}-fit" / "policy_1.pt")


# ---------------------------------------------------------------- exams


def path(run, tail, fresh=False):
    return FOLDER / f"{run}{'-fresh' if fresh else ''}{tail}"


def games_of(run):
    """[(opening, actions)] of the exam."""
    return pickle.loads(gzip.decompress(path(run, "-games.pkl.gz").read_bytes()))


def exam(run, fresh=False):
    """Play the openings with the most likely action every time. Saves how many blinds each game beat, and all games action by action."""
    if path(run, ".npz", fresh).exists():
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    begun, roots = time.time(), [*(FRESH if fresh else EXAM)]
    logs, stage = play_out(player(run), roots)
    path(run, "-games.pkl.gz", fresh).write_bytes(gzip.compress(pickle.dumps(list(zip(roots, logs))), 4))
    np.savez_compressed(path(run, ".npz", fresh), root=np.array(roots), stage=stage)
    print(f"{run}: won {(stage == 24).mean():.2%}, {(stage // 3).mean():.3f} Antes on average, {time.time() - begun:.0f} s", flush=True)


def tell(runs, fresh=False):
    """Two tables: wins and Antes, each with the difference to the first run and its 95% margin; and how many games got past each Ante."""
    stages = {r: np.load(path(r, ".npz", fresh))["stage"] for r in runs}
    first = stages[runs[0]]
    table = lambda head, some: ["| " + " | ".join(head) + " |", "|---" + "|---:" * (len(head) - 1) + "|", *("| " + " | ".join(row) + " |" for row in some), ""]

    def versus(a, b, form):
        d = a * 1.0 - b
        return f"{d.mean():{form}} ±{1.96 * d.std(ddof=1) / len(d) ** 0.5:{form[1:]}}"

    rows = [[r, f"{(s == 24).mean():.2%}", "" if r == runs[0] else versus(100 * (s == 24), 100 * (first == 24), "+.2f"), f"{(s // 3).mean():.3f}", "" if r == runs[0] else versus(s // 3, first // 3, "+.3f")] for r, s in stages.items()]
    lines = table([f"{len(first):,} openings", "won", f"points more than {runs[0]}", "Antes", f"more than {runs[0]}"], rows)
    return lines + table(["beat Ante", *map(str, range(1, 9))], [[r, *(f"{(s >= 3 * a).mean():.1%}" for a in range(1, 9))] for r, s in stages.items()])


# ---------------------------------------------------------------- a whole round


def study(cfg, tries=5):
    """One training in a process of its own. If it breaks off, it continues from what it saved last."""
    run, log = name(cfg), DATA / f"{name(cfg)}.txt"
    for _ in range(tries):
        if (at := last(run)) >= cfg.updates:
            return run
        if (DATA / run).exists() and not at:  # nothing was saved yet
            (DATA / run).rename(DATA / f"{run}-broken-{time.time():.0f}")
        with log.open("a") as out:
            subprocess.run([sys.executable, "-m", "training.learn", cfg.start, cfg.tag, str(cfg.seed), "--pool", cfg.pool, "--resume", str(at)], stdout=out, stderr=out, check=False)
    raise SystemExit(f"{run} broke off {tries} times, see {log}")


def go(start, tag, seeds, pool):
    say = lambda text: print(time.strftime("%H:%M"), text, flush=True)
    exam(start)  # to compare with, and for practice positions
    if not practice.path(pool).exists():
        practice.build(pool, games_of(start))
    if not last(f"{start}-fit"):
        calibrate(start)
    runs = []
    for seed in seeds:
        runs.append(study(Train(f"{start}-fit", tag, seed, pool)))
        say(f"{runs[-1]} is done")
    mean(f"{tag}-mean", runs)
    exam(f"{tag}-mean")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["go", "calibrate", "mean", "exam", "tell"])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[], help="one number per training; it decides which openings are played, so never use one twice")
    parser.add_argument("--pool", default="pool", help="practice positions, see pool.py")
    parser.add_argument("--fresh", action="store_true", help="the openings kept for confirming a final version")
    args = parser.parse_args()
    if args.what == "go":
        go(*args.names, args.seeds, args.pool)
    elif args.what == "calibrate":
        calibrate(*args.names)
    elif args.what == "mean":
        mean(args.names[0], args.names[1:])
    elif args.what == "exam":
        for run in args.names:
            exam(run, args.fresh)
    else:
        print("\n".join(tell(args.names, args.fresh)))


if __name__ == "__main__":
    main()
