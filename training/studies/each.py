"""每种塔罗牌值几个底注：开局、第 5 底注各白送 3 张同一种，用在最合适的牌上，看多走多远；再看价值头估得准不准。不训练。

    python -m training.studies.each guess              # 只问价值头，约半分钟
    python -m training.studies.each walk 101 102 103   # 真打，每格每次训练 256 局，一次训练约 6 分钟
    python -m training.studies.each tell               # 只读存好的结果

各种塔罗牌抢的是同样的钱和卡包名额，所以要比的是一张顶几张。目标照顺子流挑：打出去才有用的强化贴在 6 到 10 上，留在手里才有用的贴在两端，
删掉、盖掉的也是两端的牌（次序见 ends）。改花色的一张改 3 张牌，力量把 2、3、4 往上抬一点。钱和再生塔罗牌的（隐者、愚者、皇帝）没法这样送，没有量。
"""

import argparse
import pickle

import numpy as np
import torch
from balatro_rl import SUITS, Env

from ..crew import Crew, contest
from ..decks import PLAIN
from ..plans import NAMES
from ..replay import goods, network, store
from ..shopnet import visit
from ..text import table
from .confirm import interval
from .confirm_plans import OLD, RUNS, cases
from .ends import SPARE
from .headstart import MIDDLE, OUT

GAMES, ROOTS, MANY = 256, range(1_721_000, 1_721_256), 3
STAGES = {1: {}, 5: {"ante": 5, "levels": {"Straight": 9}, "dollars": 27}}  # 第 5 底注按现在走到那里的平均：主力 9 级，2 张玻璃，1 张钢铁，27 元
MARK = {"正义": ("m_glass", 1, True), "战车": ("m_steel", 1, False), "皇后": ("m_mult", 2, True), "教皇": ("m_bonus", 2, True), "魔术师": ("m_lucky", 2, True),
        "恋人": ("m_wild", 1, True), "恶魔": ("m_gold", 1, False)}  # 强化哪种，一张管几张牌，贴中间还是两端  # fmt: skip
KINDS = ("倒吊人", "死神", "力量", "改花色", *MARK, "星球牌")


def plain(deck, rng, end, n, ok=lambda c: True):
    """挑 n 张没强化过的：两端的从最没用的挑起，中间的在 6 到 10 里随机挑。"""
    some = [i for i in rng.permutation(len(deck)).tolist() if ok(deck[i]) and not any(deck[i][2:5]) and (end or deck[i][1] in MIDDLE)]
    return sorted(some, key=lambda i: -SPARE.get(deck[i][1], 0))[:n] if end else some[:n]


def put(deck, at, mark):
    for i in at:
        deck[i] = (*deck[i][:2], mark, *deck[i][3:])


def start(root, ante, kind, many=MANY):
    """这一局从哪开始：第几底注的平均家底，再加 many 张 kind。同一个 root 的各格底子一样。"""
    rng, deck, options = np.random.default_rng((root, ante)), list(PLAIN), dict(STAGES[ante])
    if ante > 1:
        put(deck, plain(deck, rng, False, 2), "m_glass"), put(deck, plain(deck, rng, True, 1), "m_steel")
    rng = np.random.default_rng((root, ante, 7))
    if kind == "倒吊人":
        gone = set(plain(deck, rng, True, 2 * many))
        deck = [c for i, c in enumerate(deck) if i not in gone]
    elif kind == "死神":
        strong = [c for c in deck if c[2] == "m_glass"] or [c for c in deck if c[1] in MIDDLE]
        for i in plain(deck, rng, True, many):
            deck[i] = strong[rng.integers(len(strong))]
    elif kind == "力量":
        for i in plain(deck, rng, True, 2 * many, lambda c: c[1] in (2, 3, 4)):
            deck[i] = (deck[i][0], deck[i][1] + 1, *deck[i][2:])
    elif kind == "改花色":
        suit = SUITS[rng.integers(4)]
        for i in [i for i in rng.permutation(len(deck)).tolist() if deck[i][0] != suit][: 3 * many]:
            deck[i] = (suit, *deck[i][1:])
    elif kind in MARK:
        mark, each, on = MARK[kind]
        put(deck, plain(deck, rng, not on, each * many), mark)
    elif kind == "星球牌":
        options["levels"] = {"Straight": options.get("levels", {}).get("Straight", 1) + many}
    return root, options | {"deck": deck}


CELLS = [(a, k) for a in STAGES for k in ("", *KINDS)]


def walk(seed, games=GAMES):
    """{(从第几底注开始, 送什么): 每局走到第几个盲注}。"""
    name = cases(seed)[f"{OLD}·{NAMES[0]}"][0]
    crew, starts = Crew(goods(name), 8, 8), [start(r, a, k) for a, k in CELLS for r in ROOTS[:games]]
    stage = contest(network(name), store(name, raw=True), crew, range(len(starts)), starts)["stage"]
    crew.close()
    return {c: stage[i * games : (i + 1) * games] for i, c in enumerate(CELLS)}


@torch.no_grad()
def guess(seeds=RUNS, games=128):
    """价值头估送这 3 张能多过几个底注：{(从第几底注开始, 送什么): 每次训练一个数}。"""
    out = {c: [] for c in CELLS}
    for seed in seeds:
        name = cases(seed)[f"{OLD}·{NAMES[0]}"][0]
        play, shop, stock = network(name), store(name, raw=True), goods(name)
        envs = [Env(*start(r, a, k)) for a, k in CELLS for r in ROOTS[:games]]
        obs = [e.observe() for e in envs]
        far = torch.cat([shop(visit(play, obs[i : i + 256], envs[i : i + 256], stock)[1]).view.chance[:, :8].sum(1) for i in range(0, len(obs), 256)])
        for c, x in zip(CELLS, far.view(len(CELLS), games).mean(1).tolist()):
            out[c].append(x)
    return {c: np.array(x) for c, x in out.items()}


def gather(seeds=RUNS):
    files = [OUT / f"each-{s}.pkl" for s in seeds]
    return [pickle.loads(f.read_bytes()) for f in files if f.exists()]


def tell(found, thought):
    """每个起点一张表，按真打的结果排（没打就按价值头估的排）。"""
    say = lambda x: "{:+.2f}（{:+.2f} 到 {:+.2f}）".format(*interval(x)).replace("-", "−") if len(x) > 1 else f"{x[0]:+.2f}"
    far = lambda c: np.array([(x[c] // 3).mean() for x in found])
    won = lambda c: np.mean([(x[c] == 24).mean() for x in found])
    for a in STAGES:
        more = {k: thought[a, k] - thought[a, ""] for k in KINDS}
        rows = [[k, f"{more[k].mean():+.2f}", *([say(far((a, k)) - far((a, ""))), f"{won((a, k)):.1%}"] if found else [])] for k in KINDS]
        rows.sort(key=lambda r: -float(r[2].split("（")[0].replace("−", "-")) if found else -float(r[1]))
        base = f"什么都不送：价值头估 {thought[a, ''].mean():.2f}" + (f"，真打 {far((a, '')).mean():.2f}，通关 {won((a, '')):.1%}" if found else "")
        yield f"从第 {a} 底注开始，白送 3 张同一种。{base}", table(["送什么", "价值头估多过几个", *(["真打多过几个", "通关"] if found else [])], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["guess", "walk", "tell"])
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--games", type=int, default=GAMES)
    args = parser.parse_args()
    if args.what == "walk":
        for seed in args.seeds:
            x = walk(seed, args.games)
            if args.games == GAMES:
                (OUT / f"each-{seed}.pkl").write_bytes(pickle.dumps(x))
            print(f"训练 {seed}：" + "；".join(f"第 {a} 底注{k or '不送'} {(s // 3).mean():.2f}" for (a, k), s in x.items()), flush=True)
        return
    for title, lines in tell([] if args.what == "guess" else gather(), guess(args.seeds or RUNS)):
        print(f"\n{title}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
