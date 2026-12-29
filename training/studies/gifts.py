"""开局白送一副改过的牌组，看平均多打过几个底注：蓝封、改花色、版本、强化牌、五条各值多少。

    python -m training.studies.gifts T8-T41-s61-main                 # 全部，每样 512 局，约 4 分钟
    python -m training.studies.gifts T8-T41-s61-main --only 蓝封 --games 1024   # 只量名字里有这些字的，对照总是要打
    python -m training.studies.gifts T8-T41-s61-main --only 死神 --games 1024   # 开局送一张强牌和死神，会不会拿去抄；照规则抄还能多过几个

策略没有重新练过，怎么用这些牌由它自己定。所以数字小有两种可能：牌没用，或者它不会用。
名字里带“找蓝封”“拿出牌去找”“照规则抄”的，在出牌网络外面套了手写规则（dig.py），专门用来分清这两种可能。
只看差值，不算成绩：用的是探路专用的开局（splits.PROBE），每次训练打自己的一批。
"""

import argparse
import json
from functools import lru_cache

import numpy as np
import torch
from balatro_rl import HANDS

from ..ante_two import DATA
from ..crew import Crew, contest
from ..decks import PLAIN, altered, of_rank, of_suit
from ..dig import advise
from ..encoding import DEVICE, N_HAND, N_SUB, encode
from ..replay import HAND, goods, network, store
from ..text import table
from .full_evidence import gain
from .tarot_evidence import block

GAMES, GOAL = 512, 8
NOTHING = "什么都不送"

SPADES, MOSTLY = altered(of_suit("Hearts"), suit="Spades"), altered(of_suit("Hearts", "Clubs"), suit="Spades")
STARTS = {
    NOTHING: None,
    "1 张 2 带蓝封": altered(of_rank(2)[:1], seal="Blue"),
    "2 张 2 带蓝封": altered(of_rank(2)[:2], seal="Blue"),
    "4 张 2 带蓝封": altered(of_rank(2), seal="Blue"),
    "26 张黑桃": SPADES,
    "39 张黑桃": MOSTLY,
    "26 张黑桃，2 张方片 2 和 3 带蓝封": altered([("Diamonds", 2), ("Diamonds", 3)], SPADES, seal="Blue"),
    "4 张 7 变成玻璃牌": altered(of_rank(7), enhancement="m_glass"),
    "4 张 2 变成玻璃牌": altered(of_rank(2), enhancement="m_glass"),
    "4 张 7 闪箔": altered(of_rank(7), edition="foil"),
    "4 张 7 镭射": altered(of_rank(7), edition="holo"),
    "4 张 7 多彩": altered(of_rank(7), edition="polychrome"),
    "12 张 7": altered(of_rank(6, 8), rank=7),
    "少一种花色，只剩 39 张": [c for c in PLAIN if c[0] != "Diamonds"],
}
STRONG = {"enhancement": "m_steel", "edition": "polychrome", "seal": "Red"}
DEATHS = {  # 再送几张死神
    "1 张蓝封，1 张死神": (altered(of_rank(2)[:1], seal="Blue"), ["c_death"]),
    "2 张蓝封，2 张死神": (altered(of_rank(2)[:2], seal="Blue"), ["c_death"] * 2),
    "1 张强牌，2 张死神": (altered([("Spades", 8)], **STRONG), ["c_death"] * 2),
}
COPY = "，照规则抄"
RULES = {"，最后一击前弃牌找蓝封": {"spend": False}, "，还会拿出牌去找": {}, "，只学拿出牌去找": {"keep": False, "seek": False}}  # 名字后缀 → 用规则里的哪几条


def holding(choose, **ways):
    """出牌策略外面套一条规则：准备好最后一击时，把蓝封留在手里，再去找更多的，见 dig.advise。ways 选用规则里的哪几条，默认全用。"""

    @torch.no_grad()
    def act(obs):
        kinds, subs = map(list, choose(obs))
        todo = [i for i, k in enumerate(kinds) if k < 2 and len(obs[i]["hand"]) <= N_HAND]
        want = torch.tensor([kinds[i] * N_SUB + subs[i] for i in todo], device=DEVICE)
        for i, a in zip(todo, advise(encode([obs[i] for i in todo]), want, **ways).tolist() if todo else ()):
            if a >= 0:
                kinds[i], subs[i] = divmod(a, N_SUB)
        return kinds, subs

    return act


@lru_cache
def team(level):
    """推进对局的几个进程，同一种商店共用一组。"""
    return Crew(level, GOAL)


def travel(run, roots, starts, rule=None):
    """打完一批开局，每局一行。stage：打过几个盲注；blue：打过的盲注一共留住几张蓝封（放得下的才算）；hands：各种牌型打过几手，顺序见 HANDS。
    rule 不是 None 时外面套手写规则，内容见 RULES。"""
    crew = team(goods(run))
    contest(network(run), store(run, raw=True), crew, roots, list(zip(roots, starts, strict=True)), rule)
    done = crew.results()
    column = lambda f, kind: np.array([f(done[i]) for i in range(len(done))], kind)
    return {"stage": column(lambda r: r["stage"], np.int8), "blue": column(lambda r: r["blue"], np.int16), "hands": column(lambda r: [r["hands"][h] for h in HANDS], np.int16)}


def climb(run, roots, deck=None, rule=None, tools=()):
    """所有开局用同一副牌组，tools 是一起送的消耗牌。返回 stage：每局打过几个盲注；blue：每个打过的盲注平均留住几张蓝封；hands：各种牌型占出牌的比例。"""
    r = travel(run, roots, [{"deck": deck, "consumables": list(tools)} if deck else None] * len(roots), rule)
    played = r["hands"].sum(0)
    return {"stage": r["stage"].tolist(), "blue": float(r["blue"].sum() / max(r["stage"].sum(), 1)), "hands": {h: float(n / played.sum()) for h, n in zip(HANDS, played) if n}}


def path(run, n=GAMES):
    return DATA / run / f"decks-{n}.json"


def load(run, n=GAMES):
    return json.loads(path(run, n).read_text()) if path(run, n).exists() else {}


def tests():
    """{名目: climb 的参数}。第一项是对照。"""
    plain = {name: {"deck": deck} for name, deck in STARTS.items()}
    blue = {name + tail: {**how, "rule": rule} for tail, rule in RULES.items() for name, how in plain.items() if "蓝封" in name}
    return plain | blue | {name + tail: {"deck": deck, "tools": tools, "rule": rule} for name, (deck, tools) in DEATHS.items() for tail, rule in (("", None), (COPY, "copy"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=GAMES)
    parser.add_argument("--only", nargs="*", default=[""], help="只量名字里有这些字的，对照总是要打")
    parser.add_argument("--without", nargs="*", default=[], help="名字里有这些字的不量")
    args = parser.parse_args()
    done, roots = load(args.run, args.games), block(args.run, args.games)
    for name, how in tests().items():
        if name not in done and (name == NOTHING or any(word in name for word in args.only) and not any(word in name for word in args.without)):
            done[name] = climb(args.run, roots, **how)
            path(args.run, args.games).write_text(json.dumps(done, ensure_ascii=False))
    stages = {name: np.array(x["stage"]) for name, x in done.items()}
    rows = []
    for name, s in stages.items():
        hands = sorted(done[name]["hands"].items(), key=lambda x: -x[1])[:3]
        rows.append([name, "{:+.2f} ±{:.2f}".format(*(x * y for x, y in zip(gain(s, stages[NOTHING]), (1, 1.96)))), *(f"{(s >= 3 * a).mean():.0%}" for a in range(1, GOAL + 1)),
                     f"{done[name]['blue']:.2f}", "、".join(f"{HAND[h]} {x:.0%}" for h, x in hands)])  # fmt: skip
    print("\n".join(table([f"{args.run}，{args.games:,} 局", "平均多打过几个底注", *(f"过第 {a} 底注" for a in range(1, GOAL + 1)), "每盲留住几张蓝封", "打得最多的牌型"], rows)))


if __name__ == "__main__":
    main()
