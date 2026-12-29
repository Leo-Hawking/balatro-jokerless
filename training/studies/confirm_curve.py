"""奖励曲线的确认实验：起点、现在的曲线、1.5 倍曲线，三个策略在同一批没用过的开局上成对比较。

    python -m training.studies.confirm_curve 111 112 113   # 每次训练 4,096 个开局，三个策略各打一遍。打过的跳过，所以可以分几次打
    python -m training.studies.confirm_curve               # 只读存好的结果，打印汇总

以下约定写在正式训练结束之前。三次独立训练各从上一阶段的一个最终策略（101–103）出发，各有两个版本，只差打过每个底注给多少分：
plain 是现在的曲线，第 1 到第 8 底注按 1、3、5……15 份给；steep 每个底注是前一个的 1.5 倍。两个版本都不指定改造打法，也没有额外的分；
每次更新 400 局普通开局，另外 80 局开局送改过的牌组；商店网络多看得到这个底注两次跳盲的奖励。

- 主指标是通关率，分母是全部开局；同时看平均过几个底注。
- 多练值不值：plain 减起点。多练 66 次更新、普通开局多了两倍、看得到跳盲奖励，这几样分不开。
- 曲线有没有用：steep 减 plain。通关率的区间不含 0 才算分出高下；分不出来就留现在的曲线。
区间按三次训练配对、用 t 分布算；各次训练的开局互不重复，所以也包含了牌局的运气。
"""

import argparse
import gzip
import pickle

import numpy as np

from ..ante_two import DATA
from ..splits import CONFIRM8
from ..text import table
from .confirm import interval
from .confirm_full import cleared
from .confirm_plans import play_out, take_apart
from .journey import ANTES

OUT, GAMES = DATA / "confirm8", len(CONFIRM8) // 3
START, PLAIN, STEEP = "起点", "现在的曲线", "1.5 倍曲线"
RUNS = {111: "T8-T891-s101-plans", 112: "T8-T892-s102-plans", 113: "T8-T893-s103-plans"}


def cases(seed):
    """{名目: 运行名}。"""
    return {START: RUNS[seed]} | {name: f"T8-T8{seed - 10}-s{seed}-{tag}" for name, tag in ((PLAIN, "plain"), (STEEP, "steep"))}


def openings(seed):
    return CONFIRM8[list(RUNS).index(seed) * GAMES :][:GAMES]


def path(seed, name, tail=".npz"):
    return OUT / f"{seed}-{name}{tail}"


def load(seed, name):
    return np.load(path(seed, name))["stage"]


def gather(name, minus=None, seeds=RUNS):
    """每次训练一行：过各底注的比例，最后一列是平均过几个。给了 minus 就是两者之差。"""
    x = np.array([cleared(load(s, name)) for s in seeds])
    return x if minus is None else x - np.array([cleared(load(s, minus)) for s in seeds])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--only", choices=[START, PLAIN, STEEP], help="只打其中一个策略。两个进程分着打时用")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for seed in args.seeds:
        roots = openings(seed)
        for name, run in cases(seed).items():
            if path(seed, name).exists() or args.only not in (None, name):
                continue
            logs, stage, _ = play_out(run, 0, [*roots])
            path(seed, name, "-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))
            path(seed, name, ".pkl").write_bytes(pickle.dumps(take_apart(roots, logs)))
            np.savez_compressed(path(seed, name), root=np.array(roots), stage=stage)
            print(f"训练 {seed} {name}：" + " ".join(f"{p:.1%}" for p in cleared(stage)[:-1]) + f"，平均过 {cleared(stage)[-1]:.2f} 个底注", flush=True)
    if args.seeds:
        return
    show = lambda x, sign="": [*("{:{s}.1%} [{:{s}.1%}, {:{s}.1%}]".format(*interval(c), s=sign) for c in x.T[:-1]), "{:{s}.2f} [{:{s}.2f}, {:{s}.2f}]".format(*interval(x[:, -1]), s=sign)]
    head = [*(f"过第 {a} 底注" for a in ANTES), "平均过几个"]
    print("\n".join(table(["", *head], [[n, *show(gather(n))] for n in (START, PLAIN, STEEP)])))
    print("\n".join(table(["谁减谁", *head], [[f"{a} 减 {b}", *show(gather(a, b), "+")] for a, b in ((PLAIN, START), (STEEP, START), (STEEP, PLAIN))])))


if __name__ == "__main__":
    main()
