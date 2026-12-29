"""一轮一轮接着练：三次独立训练取平均，用同一批开局考试，和别的版本成对地比。

    python -m training.calibrate 起点                              # 开练前先校准价值头，存成“起点-fit”
    python -m training.joint --start 起点-fit --seed 171 …          # 三次独立训练，参数见 docs/TRAINING.md
    python -m training.rounds mean 新名字 运行名1 运行名2 运行名3    # 参数取平均，存成一次运行
    python -m training.rounds exam 名目 运行名[,运行名,运行名]       # 考 8,192 局，写几个运行名就是一起投票；考过的不重考
    python -m training.rounds tell 名目 名目 …                      # 各自的成绩，和第一个比多几个百分点

考试的开局是 CONFIRM11 的前 8,192 个，每一轮都用这一批，好成对地比；攒了几轮以后，再用后一半（--fresh）确认一次，那一半只用一次。
规矩：一轮练完，成绩不比旧的差就换上；要说“涨了”，得在没用过的开局上，误差不含零。
"""

import argparse
import gzip
import pickle
import time

import numpy as np

from .ante_two import DATA
from .confirm_full import cleared
from .confirm_plans import play_out
from .report import table
from .schools import pair
from .splits import CONFIRM11
from .vote import merge

OUT, HALF = DATA / "rounds", 8192


def openings(fresh=False):
    return [*(CONFIRM11[HALF:] if fresh else CONFIRM11[:HALF])]


def path(name, fresh=False, tail=".npz"):
    return OUT / f"{name}{'-fresh' if fresh else ''}{tail}"


def exam(name, runs, fresh=False, workers=8):
    """考一遍，存下每局走到哪里和每一步的动作。runs 有几个就投票。"""
    if path(name, fresh).exists():
        return
    OUT.mkdir(exist_ok=True)
    begun, roots = time.time(), openings(fresh)
    logs, stage, _ = play_out(runs[0], 0, roots, workers=workers, block=4096, nets=pair(runs[0] if len(runs) == 1 else runs))
    path(name, fresh, "-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))
    np.savez_compressed(path(name, fresh), root=np.array(roots), stage=stage, runs=np.array(runs))
    print(f"{name}：通关 {(stage == 24).mean():.2%}，平均过 {cleared(stage)[-1]:.3f} 个底注，{time.time() - begun:.0f} 秒", flush=True)


def stage(name, fresh=False):
    return np.load(path(name, fresh))["stage"]


def versus(a, b, k=100):
    """同一批开局，a 比 b 多几个百分点：(平均, 95% 误差)。"""
    d = (a * 1.0 - b) * k
    return d.mean(), 1.96 * d.std(ddof=1) / len(d) ** 0.5


def tell(names, fresh=False):
    rows, first = [], stage(names[0], fresh)
    for n in names:
        s = stage(n, fresh)
        win, far = versus(s == 24, first == 24), versus(s // 3, first // 3, 1)
        rows.append([n, f"{(s == 24).mean():.2%}", *(["", ""] if n == names[0] else [f"{win[0]:+.2f} ±{win[1]:.2f}", f"{far[0]:+.3f} ±{far[1]:.3f}"]), *(f"{p:.1%}" for p in cleared(s)[:-1])])
    return table([f"{len(first):,} 个{'没用过的' if fresh else ''}开局", "通关", f"比 {names[0]} 多几个百分点", "多过几个底注", *(f"过第 {k} 底注" for k in range(1, 9))], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["mean", "exam", "tell"])
    parser.add_argument("name")
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--fresh", action="store_true", help="用 CONFIRM11 的后一半")
    args = parser.parse_args()
    if args.what == "mean":
        merge(args.name, args.runs)
    elif args.what == "exam":
        exam(args.name, args.runs[0].split(","), args.fresh)
    else:
        print("\n".join(tell([args.name, *args.runs], args.fresh)))


if __name__ == "__main__":
    main()
