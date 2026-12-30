"""一轮一轮接着练：校准起点，三次独立训练，参数取平均，用同一批开局考试，和别的版本成对地比。

    python -m training.rounds go 起点运行名 r2 --seeds 201 202 203   # 从头到尾一轮，约 95 分钟，存成 T8-r2-mean。做完的步骤再跑会跳过，断了重跑这一行就行。起点是合成一个的网络（onenet.py）就用 onelearn 练，一样写
    python -m training.rounds on 起点运行名 起点的名目 on --seeds 253 254 … 270    # 一轮接一轮，练到涨不动为止：三个编号一轮，存成 T8-on1-mean、T8-on2-mean……断了重跑这一行
    python -m training.rounds exam 名目 运行名[,运行名,运行名]        # 只考试：8,192 局，写几个运行名就是一起投票；考过的不重考
    python -m training.rounds mean 新名字 运行名1 运行名2 运行名3     # 只取平均，存成一次运行
    python -m training.rounds tell 名目 名目 …                       # 各自的成绩，和第一个比多几个百分点

考试的开局是 CONFIRM11 的前 8,192 个，每一轮都用这一批，好成对地比；最后定下来的版本再用一批没用过的（--fresh）确认一次。
CONFIRM11 的后一半确认第一版时用掉了，那次的结果在 *-fresh.npz；确认最终版用的是 CONFIRM12，结果在 *-final.npz。
规矩：一轮练完，成绩不比旧的差就换上；要说“涨了”，得在没用过的开局上，误差不含零。
"""

import argparse
import gzip
import pickle
import subprocess
import sys
import time

import numpy as np

from .ante_two import DATA, snapshot
from .joint import Config
from .onelearn import Train
from .schools import pair
from .splits import CONFIRM11, CONFIRM12
from .studies.confirm_full import cleared
from .studies.confirm_plans import play_out
from .text import table
from .vote import merge

OUT, HALF = DATA / "rounds", 8192
UPDATES, KEEP = 22, 11  # 每次训练更新几次，每隔几次存一份好接着练
RECIPE = (  # 第一版的练法：全部动作都放开，1.5 倍曲线，每次更新 200 局普通开局、40 局送牌组、约 2,000 场从半路打的
    f"--tarot 1 --standard 1 --spectral 1 --voucher 1 --skip 1 --handy 1 --goal 8 --curve exp1.5 --plans 1 --bonus 0 --practice 0 --recipe 3 --lam 0.9 --flow 1024 --brief 1 --dev pilot "
    f"--updates {UPDATES} --check 1000 --save {KEEP} --first 0 --warm 4 --ramp 5 --lr 0.001 --shop_lr 0.001 --games 200 --gift 40 --drill door:1600,ante:400,blue:60"
).split()


def last(run):
    """这次训练最近的存档是第几次更新，没有就是 0。"""
    return max((int(p.stem.split("_")[1]) for p in (DATA / run).glob("policy_*.pt")), default=0)


def study(start, seed, tag, pool, more=(), one=False):
    """一次训练，返回运行名。断了就从最近的存档接着练，最多试 5 次。one 是合成一个的网络，练法是 onelearn.Train 的默认值。"""
    if one:
        run, train, updates = f"T8-one-s{seed}-{tag}", ["training.onelearn", "train", start], Train.updates
    else:
        run, train, updates = Config(start=start, seed=seed, tag=tag, goal=8, tarot=1).name, ["training.joint", "--start", start, *RECIPE], UPDATES
    log = OUT / f"{tag}-{seed}.txt"
    for _ in range(5):
        at = last(run)
        if at >= updates:
            return run
        if (DATA / run).exists() and not at:  # 第一份存档之前就断了，挪开重来
            (DATA / run).rename(DATA / f"{run}-broken-{time.time():.0f}")
        with log.open("a") as out:
            subprocess.run([sys.executable, "-P", "-m", *train, "--seed", str(seed), "--tag", tag, "--pool", str(pool), *more, *(["--resume", str(at)] if at else [])], stdout=out, stderr=out, check=False)
    raise SystemExit(f"{run} 断了 5 次，看 {log}")


def go(start, tag, seeds, more=()):
    """完整的一轮，返回取平均以后的运行名。"""
    OUT.mkdir(exist_ok=True)
    say, new, one = lambda text: print(time.strftime("%H:%M"), text, flush=True), f"T8-{tag}-mean", "one" in snapshot(start)
    if not last(f"{start}-fit"):
        subprocess.run([sys.executable, "-P", "-m", "training.calibrate", start], check=True)
        say("起点的价值头校准好了")
    runs = []
    for k, seed in enumerate(seeds):
        runs.append(study(f"{start}-fit", seed, tag, 111 + k % 3, more, one))
        say(f"{runs[-1]} 练完")
    merge(new, runs)
    exam(tag, [new])
    return new


def on(start, name, tag, seeds):
    """从 start（考试名目是 name）一轮接一轮练，每三个编号一轮。最近两轮合起来涨的分不清是不是运气（95% 误差含零）就停，返回考过的名目，起点在最前。

    看两轮不看一轮：考试误差约 1.3 个百分点，一轮真涨 1 个也常常看不出来，两轮合起来涨 2 个就多半看得出来。"""
    names = [name]
    for k in range(len(seeds) // 3):
        names.append(f"{tag}{k + 1}")
        start = go(start, names[-1], seeds[3 * k : 3 * k + 3])
        print("\n".join(tell(names)), flush=True)
        if len(names) > 2:
            gain, error = versus(stage(names[-1]) == 24, stage(names[-3]) == 24)
            print(f"最近两轮合起来 {gain:+.2f} ±{error:.2f}", flush=True)
            if gain <= error:
                print("涨不动了，停下", flush=True)
                break
    else:
        print("编号用完了，还没有练到涨不动", flush=True)
    return names


def openings(fresh=False):
    """fresh：False 是每一轮都用的那批，True 是确认第一版的那批，"final" 是确认最终版的那批。"""
    return [*(CONFIRM12 if fresh == "final" else CONFIRM11[HALF:] if fresh else CONFIRM11[:HALF])]


def path(name, fresh=False, tail=".npz"):
    return OUT / f"{name}{'-final' if fresh == 'final' else '-fresh' if fresh else ''}{tail}"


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
    parser.add_argument("what", choices=["go", "on", "mean", "exam", "tell"])
    parser.add_argument("name")
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--seeds", type=int, nargs="+", help="每次训练一个编号，决定它打哪些开局。用过的不要再用")
    parser.add_argument("--more", default="", help='再加给 training.joint（合成一个的网络是 training.onelearn train）的参数，比如 "--handy 1 --last 12 --teach 12 --topic room"')
    parser.add_argument("--fresh", nargs="?", const="final", default=False, help="用没用过的那批开局")
    args = parser.parse_args()
    if args.what == "go":
        go(args.name, args.runs[0], args.seeds, args.more.split())
    elif args.what == "on":
        on(args.name, *args.runs, args.seeds)
    elif args.what == "mean":
        merge(args.name, args.runs)
    elif args.what == "exam":
        exam(args.name, args.runs[0].split(","), args.fresh)
    else:
        print("\n".join(tell([args.name, *args.runs], args.fresh)))


if __name__ == "__main__":
    main()
