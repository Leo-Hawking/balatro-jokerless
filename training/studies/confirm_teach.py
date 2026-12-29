"""把投票教给一个网络，再从它接着练：确认实验。

    python -m training.studies.confirm_teach first                 # 第一步：老师投票、两个学生、学生的起点，打同一批没用过的 6,144 局。--only 名目 只打其中一个
    python -m training.studies.confirm_teach choose                # 按下面的规则定从哪个学生接着练，记进 chosen.txt
    python -m training.studies.confirm_teach then 122 123 124      # 第二步：每次训练 4,096 局，起点、两个版本、两个合成一个
    python -m training.studies.confirm_teach last                  # 六个网络合成一个、三个合成的再投票，打上面那批开局，每次训练前 2,048 局
    python -m training.studies.confirm_teach                       # 只读存好的结果，打印汇总

以下约定写在训练开始之前。

第一步，教。老师是上一阶段三次训练各自合成的网络（两种奖励曲线的版本取平均），三个一起投票。两个学生从同一个网络出发，一个 30 万参数，一个加宽到 108 万；
自己打，每个局面跟着老师的打法和估价学，30 次更新，不看输赢，学习率从 0.003 降到 0。
- 学会没有：学生减老师投票。通关率和平均过几个底注的区间都含 0，就算追上。
- 参数够不够：大的减小的。先看通关率，区间含 0 再看平均过几个底注；都含 0 就算够用，接着练用小的。
每个学生只练一次，区间按局成对算，只包含牌局的运气，不包含“换一次训练会不会反过来”。

第二步，接着练。三次独立训练都从选中的学生出发，各有两种奖励曲线的版本，学习率 0.001，是以前的三分之一，66 次更新，别的和上一阶段一样。
- 主要看：两个版本合成一个，减学生，通关率。区间按三次训练配对、用 t 分布算。
- 也看：单个版本减学生；六个网络都从同一个起点来，全部合成一个，和三个合成的投票比。
"""

import argparse
import gzip
import pickle

import numpy as np

from ..ante_two import DATA
from ..splits import CONFIRM9
from ..text import table
from ..vote import merge, pool
from .confirm import interval
from .confirm_full import cleared
from .confirm_plans import play_out, take_apart
from .journey import ANTES

OUT = DATA / "confirm9"
TEACHER, FROM, SMALL, WIDE = "老师投票", "学生的起点", "30 万参数的学生", "108 万参数的学生"
FIRST = {TEACHER: [f"T8-T810{i}-s11{i}-mix" for i in (1, 2, 3)], FROM: ["T8-T8102-s112-mix"], SMALL: ["T8-T8112-s121-small"], WIDE: ["T8-T8112-s121-wide"]}
START, PLAIN, STEEP, MIX, ALL, TEAM = "起点", "现在的曲线", "1.5 倍曲线", "合成一个", "六个合成一个", "三个合成的投票"
SEEDS, N_FIRST, GAMES, LAST = (122, 123, 124), 6144, 4096, 2048


def openings(seed):
    return CONFIRM9[N_FIRST + SEEDS.index(seed) * GAMES :][:GAMES]


def chosen():
    return (OUT / "chosen.txt").read_text().strip()


def run_name(seed, tag):
    return f"T8-T8121-s{seed}-{tag}"


def path(part, name, tail=".npz"):
    return OUT / f"{part}-{name}{tail}"


def load(part, name):
    return np.load(path(part, name))["stage"]


def play(part, name, runs, roots):
    """runs 只有一个就是它自己打，几个就一起投票。打过的跳过。"""
    if path(part, name).exists():
        return
    OUT.mkdir(exist_ok=True)
    logs, stage, _ = play_out(runs[0], 0, [*roots], nets=pool(runs) if len(runs) > 1 else None)
    path(part, name, "-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))
    path(part, name, ".pkl").write_bytes(pickle.dumps(take_apart(roots, logs)))
    np.savez_compressed(path(part, name), root=np.array(roots), stage=stage)
    print(f"{part} {name}：" + " ".join(f"{p:.1%}" for p in cleared(stage)[:-1]) + f"，平均过 {cleared(stage)[-1]:.2f} 个底注", flush=True)


def paired(a, b):
    """两批成对的局：通关率之差、平均多过几个底注，各带 95% 误差（只含牌局的运气）。"""
    out = []
    for x in ((a == 24).astype(float) - (b == 24), (a // 3).astype(float) - b // 3):
        out.append((x.mean(), 1.96 * x.std(ddof=1) / len(x) ** 0.5))
    return out


def better(wide, small):
    """按约定，大的算不算更好。"""
    for mean, half in paired(wide, small):
        if abs(mean) > half:
            return mean > 0
    return False


def choose():
    name = WIDE if better(load("first", WIDE), load("first", SMALL)) else SMALL
    (OUT / "chosen.txt").write_text(FIRST[name][0] + "\n")
    print(f"接着练用{name}：{FIRST[name][0]}")


def blends():
    """每次训练的两个版本合成一个；六个再合成一个。"""
    for s in SEEDS:
        merge(run_name(s, "mix"), [run_name(s, "plain"), run_name(s, "steep")])
    merge("T8-T8121-all-mix", [run_name(s, tag) for s in SEEDS for tag in ("plain", "steep")])


def then(seed, only=None):
    some = {START: chosen(), PLAIN: run_name(seed, "plain"), STEEP: run_name(seed, "steep"), MIX: run_name(seed, "mix")}
    for name, run in some.items():
        if only in (None, name):
            play(seed, name, [run], openings(seed))


def last(only=None):
    roots = [r for s in SEEDS for r in openings(s)[:LAST]]
    for name, runs in ((ALL, ["T8-T8121-all-mix"]), (TEAM, [run_name(s, "mix") for s in SEEDS])):
        if only in (None, name):
            play("last", name, runs, roots)


def tell():
    head, show = [*(f"过第 {a} 底注" for a in ANTES), "平均过几个"], lambda c: [*(f"{v:.1%}" for v in c[:-1]), f"{c[-1]:.2f}"]
    if have := [n for n in FIRST if path("first", n).exists()]:
        print("\n".join(table([f"第一步，{N_FIRST:,} 局", *head], [[n, *show(cleared(load("first", n)))] for n in have])))
        for a, b in ((WIDE, SMALL), (SMALL, TEACHER), (WIDE, TEACHER), (SMALL, FROM), (WIDE, FROM)):
            if a in have and b in have:
                (won, w), (far, f) = paired(load("first", a), load("first", b))
                print(f"{a} 减 {b}：通关率 {100 * won:+.1f} ±{100 * w:.1f} 个百分点，平均 {far:+.2f} ±{f:.2f} 个底注")
    names = [n for n in (START, PLAIN, STEEP, MIX) if all(path(s, n).exists() for s in SEEDS)]
    if names:
        got, span = {n: np.array([cleared(load(s, n)) for s in SEEDS]) for n in names}, lambda x, k, f: "{:+{f}} [{:+{f}}, {:+{f}}]".format(*(k * v for v in interval(x)), f=f)
        print("\n".join(table([f"第二步，每次训练 {GAMES:,} 局", *head], [[n, *show(x.mean(0))] for n, x in got.items()])))
        for a, b in ((MIX, START), (PLAIN, START), (STEEP, START), (STEEP, PLAIN), (MIX, PLAIN)):
            if a in got and b in got:
                d = got[a] - got[b]
                print(f"{a} 减 {b}：通关率 {span(d[:, 7], 100, '.1f')} 个百分点，平均 {span(d[:, 8], 1, '.2f')} 个底注，三次通关率各差 {np.round(100 * d[:, 7], 1)}")
    for n in (ALL, TEAM):
        if path("last", n).exists():
            print(f"{n}：通关率 {(load('last', n) == 24).mean():.1%}，平均过 {(load('last', n) // 3).mean():.2f} 个底注")
            for b in (START, MIX, *((ALL,) if n == TEAM else ())):
                if b in names or b == ALL and path("last", ALL).exists():
                    (won, w), (far, f) = paired(load("last", n), load("last", ALL) if b == ALL else np.concatenate([load(s, b)[:LAST] for s in SEEDS]))
                    print(f"  减 {b}：通关率 {100 * won:+.1f} ±{100 * w:.1f} 个百分点，平均 {far:+.2f} ±{f:.2f} 个底注")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=["first", "choose", "blend", "then", "last"])
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--only", help="只打其中一个名目。两个进程分着打时用")
    args = parser.parse_args()
    if args.what == "first":
        for name, runs in FIRST.items():
            if args.only in (None, name):
                play("first", name, runs, CONFIRM9[:N_FIRST])
    elif args.what == "then":
        for seed in args.seeds or SEEDS:
            then(seed, args.only)
    elif args.what:
        {"choose": choose, "blend": blends, "last": lambda: last(args.only)}[args.what]()
    else:
        tell()


if __name__ == "__main__":
    main()
