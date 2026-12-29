"""接力：前 4 个底注由一个策略打，第 5 底注开始换另一个接着打，看攒下的家底和后期的打法各值多少。只评估，不训练。

    python -m training.studies.relay play 111 --by plain    # 现在的曲线接手：接自己的、1.5 倍曲线的、三个投票的局面，每个局面打两遍
    python -m training.studies.relay play 111 --by steep    # 1.5 倍曲线接手
    python -m training.studies.relay play 111 112 113 --by vote   # 三个投票接手：接单个策略的、投票的局面
    python -m training.studies.relay                        # 只读存好的结果，打印汇总

局面取自存好的对局（confirm_curve、vote），走到第 5 底注第一次选盲注的都要，家底就是那一刻的牌组、等级、钱。
没看到的牌按同一个种子重抽，所以同一个局面交给两个策略打，运气是一样的。
"""

import argparse
import gzip
import multiprocessing
import pickle

import numpy as np
from balatro_rl import Env

from .. import vote
from ..ante_two import DATA
from ..crew import Crew, contest
from ..replay import goods, network, store
from ..splits import dev_branch
from ..text import table
from ..vote import Vote
from . import confirm_curve
from .confirm import interval
from .confirm_curve import PLAIN, STEEP

OUT, AT, REPEATS, BLOCK = DATA / "relay", 5, 2, 12288
VOTE = "三个投票"
TAKES = {"plain": (PLAIN, (PLAIN, STEEP, VOTE)), "steep": (STEEP, (PLAIN, STEEP)), "vote": (VOTE, (PLAIN, VOTE))}  # 谁接手 → 接哪几种局面


def handover(job):
    """走到第 AT 底注第一次选盲注之前走过的动作。没走到是 None。"""
    root, log = job
    env = Env(root)
    for i, action in enumerate(log):
        obs = env.observe()
        if obs["phase"] == "blind_select" and obs["ante"] == AT:
            return i
        env.step(action)
    return None


def states(seed, whose, pool):
    """[(第几局, 开局种子, 走过的动作)]。投票只打了每批的前 2,048 个开局。"""
    files = (vote.OUT / "plain" / f"{seed}.npz", vote.OUT / "plain" / f"{seed}-logs.pkl.gz") if whose == VOTE else (confirm_curve.path(seed, whose), confirm_curve.path(seed, whose, "-logs.pkl.gz"))
    roots, logs = np.load(files[0])["root"].tolist(), pickle.loads(gzip.decompress(files[1].read_bytes()))
    return [(g, r, log[:i]) for g, (r, log, i) in enumerate(zip(roots, logs, pool.map(handover, list(zip(roots, logs)), chunksize=64))) if i is not None]


def path(seed, whose, by):
    return OUT / f"{seed}-{whose}-{by}.npz"


def play(seeds, by, workers=6):
    OUT.mkdir(exist_ok=True)
    name, takes = TAKES[by]
    with multiprocessing.get_context("fork").Pool(12) as pool:
        some = {(s, w): [x for x in states(s, w, pool) if by != "vote" or x[0] < 2048] for s in seeds for w in takes if not path(s, w, name).exists()}
    if not some:
        return
    runs = [confirm_curve.cases(s)[PLAIN if by == "vote" else name] for s in (confirm_curve.RUNS if by == "vote" else seeds[:1])]
    assert by == "vote" or len(seeds) == 1, "单个策略只接自己那次训练的局面，一次给一个编号"
    crew = Crew(goods(runs[0]), 8, workers)
    nets = (Vote([network(r) for r in runs]).eval(), Vote([store(r, raw=True) for r in runs]).eval()) if by == "vote" else (network(runs[0]), store(runs[0], raw=True))
    jobs = [((r,), log, dev_branch(20_000_000 + (s - 111) * 100_000 + g * 10 + k), None) for (s, _), xs in some.items() for g, r, log in xs for k in range(REPEATS)]
    stage = np.concatenate([contest(*nets, crew, range(len(jobs[i : i + BLOCK])), jobs[i : i + BLOCK])["stage"] for i in range(0, len(jobs), BLOCK)]).reshape(-1, REPEATS)
    crew.close()
    at = 0
    for (s, w), xs in some.items():
        mine, at = stage[at : at + len(xs)], at + len(xs)
        np.savez_compressed(path(s, w, name), game=np.array([g for g, *_ in xs]), stage=mine)
        print(f"训练 {s}，{w}攒的家底，{name}接着打：{len(xs):,} 个局面，通关 {(mine == 24).mean():.1%}，平均打到过 {(mine // 3).mean():.2f} 个底注", flush=True)


def load(seed, whose, by):
    x = np.load(path(seed, whose, by))
    return x["game"], x["stage"]


def paired(a, b, by):
    """同样的开局，a 攒的家底和 b 攒的家底都由 by 接着打。三次训练各一行，都是 a 减 b，百分点：走到第 5 底注的，两边都走到的那些开局里通关的，摊到全部开局通关的。
    走到第 5 底注的局两边不一样多，直接比接手以后的通关率，会把“弱的局早就输了”算成家底好，所以看中间那个数。返回 (差, 标准误)。"""
    n = 2048 if VOTE in (a, b, by) else 4096  # 投票只打了每批的前 2,048 个开局
    out, error = [], []
    for s in confirm_curve.RUNS:
        on, won = np.zeros((2, n), bool), np.zeros((2, n))
        for k, who in enumerate((a, b)):
            game, stage = load(s, who, by)
            some = game < n
            on[k, game[some]], won[k, game[some]] = True, (stage[some] == 24).mean(1)
        gaps = on[0] * 1.0 - on[1], (won[0] - won[1])[on.all(0)], won[0] - won[1]
        out.append([100 * x.mean() for x in gaps]), error.append([100 * x.std() / len(x) ** 0.5 for x in gaps])
    return np.array(out), np.array(error)


def swapped(a, b, whose):
    """同样的家底，换 a 接手比 b 接手多通关几个百分点。只比两边都打过的局面。返回 (三次训练各一个数, 标准误)。"""
    out, error = [], []
    for s in confirm_curve.RUNS:
        (mine, x), (other, y) = load(s, whose, a), load(s, whose, b)
        _, i, j = np.intersect1d(mine, other, return_indices=True)
        gap = (x[i] == 24).mean(1) - (y[j] == 24).mean(1)
        out.append(100 * gap.mean()), error.append(100 * gap.std() / len(gap) ** 0.5)
    return np.array(out), np.array(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=["play"])
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--by", choices=list(TAKES), default="plain")
    args = parser.parse_args()
    if args.what:
        return play(args.seeds, args.by)
    rows = []
    for by, takes in TAKES.values():
        for whose in takes:
            if all(path(s, whose, by).exists() for s in confirm_curve.RUNS):
                x = np.array([[(load(s, whose, by)[1] == 24).mean(), (load(s, whose, by)[1] // 3).mean()] for s in confirm_curve.RUNS])
                rows.append([whose, by, "、".join(f"{v:.1%}" for v in x[:, 0]), "{:.1%} [{:.1%}, {:.1%}]".format(*interval(x[:, 0])), f"{x[:, 1].mean():.2f}"])
    print("\n".join(table(["谁打前 4 个底注", "谁接着打", "通关率（占接手的局）", "平均", "平均打到过几个底注"], rows)))
    rows = []
    for by, takes in TAKES.values():
        for a in takes[1:]:
            if all(path(s, w, by).exists() for s in confirm_curve.RUNS for w in (a, takes[0])):
                x, e = paired(a, takes[0], by)
                rows.append([f"{a} 减 {takes[0]}", by, *("{:+.1f} [{:+.1f}, {:+.1f}]".format(*interval(x[:, k], e[:, k])) for k in range(3))])
    print("\n".join(table(["谁的家底", "谁接着打", "走到第 5 底注的", "两边都走到的开局，通关", "全部开局，通关"], rows)))


if __name__ == "__main__":
    main()
