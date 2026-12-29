"""一张特殊牌值多少：开局把几张牌换成某一种，看平均多打过几个底注；再看价值头自己估多少，差得多就是还没学到。

    python -m training.studies.cards T8-T862-s82-mlp                    # 每种强化、版本、蜡封各送 4 张，约 6 分钟
    python -m training.studies.cards T8-T862-s82-mlp --part 叠           # 同样几种强化，叠在一张牌上、分给几张牌、叠好再复制，各值多少
    python -m training.studies.cards T8-T862-s82-mlp --part 放           # 同一种强化放在不同的牌上，差多少

每局随机挑 4 张，各种强化挑的是同样 4 张，所以可以直接比。怎么用这些牌由策略自己定，没有为它们重新练过。
只看差值，不算成绩：用的是探路专用的开局（splits.PROBE），每次训练打自己的一批。
"""

import argparse
import json

import numpy as np
import torch
from balatro_rl import SUITS, Env

from ..ante_two import DATA
from ..crew import Crew, contest
from ..decks import FIELDS, PLAIN
from ..encoding import encode
from ..replay import goods, network, store
from ..runner import Game
from ..tarot import look
from ..text import table
from .tarot_evidence import block

NOTHING = "什么都不送"
KINDS = {
    "蓝封": {"seal": "Blue"}, "红封": {"seal": "Red"}, "金封": {"seal": "Gold"}, "紫封": {"seal": "Purple"},
    "闪箔": {"edition": "foil"}, "镭射": {"edition": "holo"}, "多彩": {"edition": "polychrome"},
    "玻璃": {"enhancement": "m_glass"}, "钢铁": {"enhancement": "m_steel"}, "加倍率": {"enhancement": "m_mult"}, "加筹码": {"enhancement": "m_bonus"},
    "幸运": {"enhancement": "m_lucky"}, "黄金": {"enhancement": "m_gold"}, "万能": {"enhancement": "m_wild"},
}  # fmt: skip


def put(deck, spots, *kinds):
    """把 deck 里第 spots 张换成这几种。kinds 是 KINDS 里的名字，多个就叠在同一张上。"""
    new = {k: v for name in kinds for k, v in KINDS[name].items()}
    for i in spots:
        deck[i] = tuple(new.get(k, x) for k, x in zip(FIELDS, deck[i]))
    return deck


def kinds(rng):
    """每种各送随机的 4 张。"""
    some = rng.permutation(52)[:4]
    return {f"4 张{name}": put(list(PLAIN), some, name) for name in KINDS}


def stacks(rng):
    """三种强化叠在一张上、分给三张，和叠好以后再复制几张。复制出来的顶掉随机的别的牌，牌组总是 52 张。"""
    out, some = {}, rng.permutation(52)
    for marks in (("玻璃", "多彩", "红封"), ("钢铁", "多彩", "红封"), ("加倍率", "镭射", "红封")):
        title = "、".join(marks)
        spread = list(PLAIN)
        for i, name in zip(some, marks):
            put(spread, [i], name)
        out[f"{title}：分给 3 张牌"] = spread
        for n in (1, 2, 4):
            deck = put(list(PLAIN), some[:1], *marks)
            for i in some[1:n]:
                deck[i] = deck[some[0]]
            out[f"{title}：叠在 1 张上" + (f"，再复制成 {n} 张" if n > 1 else "")] = deck
    return out


def places(rng):
    """同一种强化放在不同的 4 张牌上：随机的、同一种花色里挨着的、四张同点数的。"""
    spot = lambda s, r: PLAIN.index((s, r, None, None, None))
    suit = SUITS[rng.integers(4)]
    where = {
        "随机 4 张": rng.permutation(52)[:4], "同一种花色的 10 到 K": [spot(suit, r) for r in (10, 11, 12, 13)], "同一种花色的 2 到 5": [spot(suit, r) for r in (2, 3, 4, 5)],
        "4 张 K": [spot(s, 13) for s in SUITS], "4 张 8": [spot(s, 8) for s in SUITS], "4 张 2": [spot(s, 2) for s in SUITS],
    }  # fmt: skip
    return {f"{name}：{place}": put(list(PLAIN), some, name) for name in ("玻璃", "多彩", "钢铁", "蓝封", "紫封") for place, some in where.items()}


PARTS = {"种类": kinds, "叠": stacks, "放": places}


@torch.no_grad()
def guess(net, roots, starts):
    """开局第一手，价值头觉得能过几个底注，一局一个数。"""
    x = look(encode([Game(Env(r, s), None).obs for r, s in zip(roots, starts)]))
    return net(x).view.chance.sum(1).cpu().numpy()


def path(run, n):
    return DATA / run / f"cards-{n}.json"


def load(run, n):
    return json.loads(path(run, n).read_text()) if path(run, n).exists() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--part", choices=list(PARTS), default="种类")
    parser.add_argument("--games", type=int, default=1024)
    args = parser.parse_args()
    roots, done = block(args.run, args.games), load(args.run, args.games)
    each = [PARTS[args.part](np.random.default_rng(r)) for r in roots]  # 每局一份 {名目: 牌组}
    crew = Crew(goods(args.run), 8)  # 趁还没装网络就分进程，省内存
    nets = network(args.run), store(args.run, raw=True)
    for name in (NOTHING, *each[0]):
        if name not in done:
            starts = [{"deck": e[name]} if e.get(name) else None for e in each]
            stage = contest(*nets, crew, roots, list(zip(roots, starts)))["stage"]
            done[name] = {"stage": stage.tolist(), "guess": guess(nets[0], roots, starts).tolist()}
            path(args.run, args.games).write_text(json.dumps(done, ensure_ascii=False))
            print(name, f"平均过 {(stage // 3).mean():.2f} 个", flush=True)
    crew.close()
    base = {k: np.array(v) for k, v in done[NOTHING].items()}
    rows = []
    for name in each[0]:
        s, g = np.array(done[name]["stage"]), np.array(done[name]["guess"])
        d = s // 3 - base["stage"] // 3
        rows.append([name, f"{d.mean():+.2f} ±{1.96 * d.std() / len(d) ** 0.5:.2f}", f"{(g - base['guess']).mean():+.2f}", f"{(s >= 15).mean():.0%}", f"{(s >= 18).mean():.0%}", f"{(s >= 24).mean():.1%}"])
    b = base["stage"]
    print("\n".join(table([f"{args.run}，{args.games:,} 局", "平均多打过几个底注", "价值头自己估多几个", "过第 5 底注", "过第 6 底注", "通关"], [[NOTHING, "0", "0", f"{(b >= 15).mean():.0%}", f"{(b >= 18).mean():.0%}", f"{(b >= 24).mean():.1%}"], *rows])))


if __name__ == "__main__":
    main()
