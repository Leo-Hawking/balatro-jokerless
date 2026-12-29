"""等级一样时，牌组里一种花色占几成，升同花才比升顺子好：同一副牌，3 张星球牌全给顺子或者全给同花，看各走多远。不训练。

    python -m training.studies.levels guess              # 只问价值头，约 20 秒
    python -m training.studies.levels walk 101 102 103   # 真打，每格每次训练 192 局，一次训练约 4 分钟
    python -m training.studies.levels tell               # 只读存好的结果

换流派测试（switch）是后面一路都按一种流派走；这里只定这 3 张星球牌给谁，后面全由网络自己打，所以量的就是“升哪种”这一个选择。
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
from .each import plain, put
from .headstart import OUT

GAMES, ROOTS, MORE = 192, range(1_722_000, 1_722_192), 3
STAGES = {3: (4, 22, 1, 0), 5: (7, 27, 2, 1)}  # 从第几底注开始：(顺子、同花都是几级, 几块钱, 几张玻璃, 几张钢铁)
SHARES = (13, 20, 26, 33)  # 52 张里有几张是同一种花色
CELLS = [(a, n, hand) for a in STAGES for n in SHARES for hand in ("Straight", "Flush")]


def start(root, ante, n, hand):
    """同一个 root、同样多的同花色牌，只差 3 张星球牌给谁。玻璃贴在两种打法都用得上的牌上：主花色里的 6 到 10。"""
    rng, deck, (level, cash, glass, steel) = np.random.default_rng((root, ante)), list(PLAIN), STAGES[ante]
    suit = SUITS[rng.integers(4)]
    for i in [i for i in rng.permutation(52).tolist() if deck[i][0] != suit][: n - 13]:
        deck[i] = (suit, *deck[i][1:])
    put(deck, plain(deck, rng, False, glass, lambda c: c[0] == suit), "m_glass")
    put(deck, plain(deck, rng, True, steel, lambda c: c[0] != suit), "m_steel")
    return root, {"ante": ante, "dollars": cash, "deck": deck, "levels": {h: level + MORE * (h == hand) for h in ("Straight", "Flush")}}


def walk(seed, games=GAMES):
    """{(从第几底注开始, 同花色几张, 升哪种): 每局走到第几个盲注}。"""
    name = cases(seed)[f"{OLD}·{NAMES[0]}"][0]
    crew, starts = Crew(goods(name), 8, 8), [start(r, *c) for c in CELLS for r in ROOTS[:games]]
    stage = contest(network(name), store(name, raw=True), crew, range(len(starts)), starts)["stage"]
    crew.close()
    return {c: stage[i * games : (i + 1) * games] for i, c in enumerate(CELLS)}


@torch.no_grad()
def guess(seeds=RUNS, games=128):
    """价值头估能过几个底注：{格子: 每次训练一个数}。"""
    out = {c: [] for c in CELLS}
    for seed in seeds:
        name = cases(seed)[f"{OLD}·{NAMES[0]}"][0]
        play, shop, stock = network(name), store(name, raw=True), goods(name)
        envs = [Env(*start(r, *c)) for c in CELLS for r in ROOTS[:games]]
        obs = [e.observe() for e in envs]
        far = torch.cat([shop(visit(play, obs[i : i + 256], envs[i : i + 256], stock)[1]).view.chance[:, :8].sum(1) for i in range(0, len(obs), 256)])
        for c, x in zip(CELLS, far.view(len(CELLS), games).mean(1).tolist()):
            out[c].append(x)
    return {c: np.array(x) for c, x in out.items()}


def tell(found, thought):
    say = lambda x: "{:+.2f}（{:+.2f} 到 {:+.2f}）".format(*interval(x)).replace("-", "−") if len(x) > 1 else f"{x[0]:+.2f}"
    far, rows = lambda c: np.array([(x[c] // 3).mean() for x in found]), []
    for a, (level, *_) in STAGES.items():
        for n in SHARES:
            s, f = (a, n, "Straight"), (a, n, "Flush")
            real = [f"{far(s).mean():.2f}", f"{far(f).mean():.2f}", say(far(f) - far(s))] if found else []
            rows.append([f"第 {a} 底注，两种都是 {level} 级", f"{n} 张，{n / 52:.0%}", f"{(thought[f] - thought[s]).mean():+.2f}", *real])
    return table(["什么时候", "最多的花色", "价值头估：升同花减升顺子", *(["真打：升顺子", "真打：升同花", "升同花减升顺子"] if found else [])], rows)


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
                (OUT / f"levels-{seed}.pkl").write_bytes(pickle.dumps(x))
            print(f"训练 {seed}：" + "；".join(f"第 {a} 底注 {n} 张 {'顺子' if h == 'Straight' else '同花'} {(s // 3).mean():.2f}" for (a, n, h), s in x.items()), flush=True)
        return
    files = [OUT / f"levels-{s}.pkl" for s in RUNS]
    found = [pickle.loads(f.read_bytes()) for f in files if f.exists()] if args.what == "tell" else []
    print("\n".join(tell(found, guess(args.seeds or RUNS))))


if __name__ == "__main__":
    main()
