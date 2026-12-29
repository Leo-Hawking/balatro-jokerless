"""投入同样多，哪个流派走得更远：从第 3、第 5、第 7 底注开始，送同样多的星球牌和塔罗牌，只是花法不同，看各走多远。

    python -m training.studies.builds walk 101 102 103   # 每格每次训练 256 局，一次训练约 4 分钟
    python -m training.studies.builds tell               # 只读存好的结果

网络偏爱顺子，可能是顺子真的强，也可能是它一直没走到同花、四条的好处那里。这里跳过“怎么走到”，直接给到位的家底：
星球牌全升主力牌型；塔罗牌按各流派最会用的办法花（同花先改花色，四条拿死神抄同一张玻璃牌）。数目照现在的策略走到那个底注时的平均来定。
后面的牌和商店都由网络自己打，所以量的是“以它现在的水平，这个流派值多少”。
"""

import argparse
import pickle

import numpy as np
from balatro_rl import SUITS

from ..crew import Crew, contest
from ..decks import PLAIN
from ..plans import NAMES
from ..replay import goods, network, store
from ..text import table
from .confirm import interval
from .confirm_plans import OLD, RUNS, cases
from .headstart import MIDDLE, OUT

GAMES, ROOTS = 256, range(1_720_000, 1_720_256)
STAGES = {3: (4, 3, 22), 5: (9, 7, 27), 7: (15, 12, 29)}  # 从第几底注开始：(几张星球牌, 几张塔罗牌, 几块钱)
# 流派 → (升哪种牌型, {几张塔罗牌: 怎么花})。改花色一张改 3 张牌，倒吊人一张删 2 张，死神一张抄 1 张
WAYS = {
    "顺子": ("Straight", {3: dict(glass=2, steel=1), 7: dict(glass=4, steel=3), 12: dict(glass=6, steel=6)}),
    "顺子，先集中点数": ("Straight", {3: dict(glass=1, death=1, hang=1), 7: dict(glass=2, steel=1, death=2, hang=2), 12: dict(glass=3, steel=3, death=3, hang=3)}),
    "同花，不改花色": ("Flush", {3: dict(glass=2, steel=1), 7: dict(glass=4, steel=3), 12: dict(glass=6, steel=6)}),
    "同花，先改花色": ("Flush", {3: dict(suit=2, glass=1), 7: dict(suit=4, glass=2, steel=1), 12: dict(suit=5, glass=4, steel=3)}),
    "四条": ("Four of a Kind", {3: dict(glass=1, death=2), 7: dict(glass=1, death=5, steel=1), 12: dict(glass=1, death=8, steel=3)}),
}


def build(rng, way, tarots):
    """按这个流派花掉 tarots 张塔罗牌以后的牌组。主花色、主点数、动哪几张都随机。"""
    hand, spend = WAYS[way][0], WAYS[way][1][tarots]
    deck, suit, rank = list(PLAIN), SUITS[rng.integers(4)], int(rng.choice(list(MIDDLE)))
    mine = {"Straight": lambda c: c[1] in MIDDLE, "Flush": lambda c: c[0] == suit, "Four of a Kind": lambda c: c[1] == rank}[hand]
    draw = lambda ok, n: rng.permutation([i for i, c in enumerate(deck) if ok(c) and not any(c[2:5])])[:n].tolist()
    for i in draw(lambda c: not mine(c), 3 * spend.get("suit", 0)):
        deck[i] = (suit, *deck[i][1:])
    for i in draw(mine, spend.get("glass", 0)):
        deck[i] = (*deck[i][:2], "m_glass", *deck[i][3:])
    strong = [c for c in deck if c[2] == "m_glass"]
    for i in draw(lambda c: not mine(c), spend.get("death", 0)):  # 死神：把不要的牌变成玻璃牌的复制品
        deck[i] = strong[rng.integers(len(strong))]
    for i in draw(lambda c: not mine(c), spend.get("steel", 0)):  # 钢铁放在不打出去的牌上
        deck[i] = (*deck[i][:2], "m_steel", *deck[i][3:])
    gone = set(draw(lambda c: not mine(c), 2 * spend.get("hang", 0)))
    return [c for i, c in enumerate(deck) if i not in gone]


def walk(seed, games=GAMES):
    """{(从第几底注开始, 流派): 每局走到第几个盲注}。"""
    name = cases(seed)[f"{OLD}·{NAMES[0]}"][0]
    crew, cells = Crew(goods(name), 8, 8), [(a, w) for a in STAGES for w in WAYS]
    starts = []
    for ante, way in cells:
        planets, tarots, cash = STAGES[ante]
        starts += [(r, {"deck": build(np.random.default_rng((r, ante)), way, tarots), "levels": {WAYS[way][0]: 1 + planets}, "dollars": cash, "ante": ante}) for r in ROOTS[:games]]
    stage = contest(network(name), store(name, raw=True), crew, range(len(starts)), starts)["stage"]
    crew.close()
    return {c: stage[i * games : (i + 1) * games] for i, c in enumerate(cells)}


def gather(seeds=RUNS):
    return [pickle.loads((OUT / f"builds-{s}.pkl").read_bytes()) for s in seeds]


def tell(found):
    far = lambda a, w: np.array([(x[a, w] // 3).mean() for x in found])
    won = lambda a, w: np.array([(x[a, w] == 24).mean() for x in found])
    say = lambda x: "{:+.2f}（{:+.2f} 到 {:+.2f}）".format(*interval(x)).replace("-", "−") if len(x) > 1 else f"{x[0]:+.2f}"
    base, rows = next(iter(WAYS)), []
    for a, (planets, tarots, _) in STAGES.items():
        for w in WAYS:
            spent = "、".join(f"{name}{n}" for k, name in (("suit", "改花色"), ("glass", "玻璃"), ("steel", "钢铁"), ("death", "死神"), ("hang", "倒吊人")) if (n := WAYS[w][1][tarots].get(k)))
            rows.append([f"第 {a} 底注，{w}", f"{1 + planets} 级，{spent}", f"{far(a, w).mean():.2f}", "" if w == base else say(far(a, w) - far(a, base)), f"{won(a, w).mean():.1%}"])
    return table(["从哪开始，什么流派", "主力牌型几级，塔罗牌怎么花", "平均过几个底注", f"比{base}多过几个", "通关"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["walk", "tell"])
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--games", type=int, default=GAMES)
    args = parser.parse_args()
    if args.what == "walk":
        for seed in args.seeds:
            x = walk(seed, args.games)
            if args.games == GAMES:
                (OUT / f"builds-{seed}.pkl").write_bytes(pickle.dumps(x))
            print(f"训练 {seed}：" + "；".join(f"第 {a} 底注 {w} {(s // 3).mean():.2f}" for (a, w), s in x.items()), flush=True)
        return
    print("\n".join(tell(gather())))


if __name__ == "__main__":
    main()
