"""已经成型的牌组，策略会不会打：从第 5 底注开始，送一副改好的牌，看它走多远、打什么、强化用没用上。

    python -m training.studies.formed walk 91 92 93      # 上一阶段的三次训练，每副牌每次训练打 512 局，一次训练约 5 分钟
    python -m training.studies.formed walk 101 102 103   # 指定过打法的三次训练，牌组是哪一路的就指定哪种打法
    python -m training.studies.formed tell               # 只读存好的结果，两批分开列

同一组里的牌组等级、钱、张数都一样，只差一处，所以差别就是那一处带来的。等级按“同样一手大约同样多分”配：同花 13 级、顺子 8 级、四条 7 级各约 7,000 分，
真实牌局走到第 5 底注时最高的牌型中位数正好 8 级。这些牌组是人工构造的，真实牌局里很少见。
“专打”是很笨的手写打法：有主力牌型就打分最高的那手，没有就把不相干的牌弃掉。策略连它都打不过，就是不会打这副牌。
"""

import argparse
import pickle
from collections import Counter

import numpy as np
import torch
from balatro_rl import HANDS, Env

from ..crew import Crew, contest
from ..decks import PLAIN
from ..encoding import DEVICE, GRID, HIDDEN, C, width
from ..plans import NAMES, PLANS
from ..replay import goods as stock
from ..replay import network, store
from ..text import table
from .confirm import interval
from .confirm_deck import OUT, cases
from .confirm_full import FULL
from .confirm_plans import OLD
from .confirm_plans import RUNS as PLANNED
from .confirm_plans import cases as planned

GAMES, ANTE = 512, 5
ROOTS = range(1_700_000, 1_700_000 + GAMES)
LEVELS = {"Flush": 13, "Straight": 8, "Four of a Kind": 7, "Full House": 10, "Three of a Kind": 12}


def recolor(n):
    """把 n 张别的花色换成红桃，挑点数错开的，免得某个点数特别多。"""
    others = [c for c in PLAIN if c[0] != "Hearts"]
    some = {others[i][:2] for i in range(0, 3 * n, 3)}
    return [("Hearts", *c[1:]) if c[:2] in some else c for c in PLAIN]


def rerank(counts):
    """把别的点数换成指定的几个点数：counts 是 {点数: 一共要几张}。从最小的点数换起。"""
    deck = list(PLAIN)
    for rank, want in counts.items():
        for i in sorted((i for i, c in enumerate(deck) if c[1] not in counts), key=lambda i: deck[i][1])[: want - 4]:
            deck[i] = (deck[i][0], rank, *deck[i][2:])
    return deck


def mark(deck, ok, n, **new):
    """给符合条件、还没改过的前 n 张加强化或蜡封，点数隔开挑。"""
    free = [i for i, c in enumerate(deck) if ok(c) and not any(c[2:])]
    step = max(1, len(free) // n)
    for i in free[::step][:n]:
        c = deck[i]
        deck[i] = (c[0], c[1], new.get("enhancement"), None, new.get("seal"))
    return deck


heart, other = (lambda c: c[0] == "Hearts"), (lambda c: c[0] != "Hearts")
glass = lambda deck, ok, n=5: mark(deck, ok, n, enhancement="m_glass")
steel = lambda deck, ok, n=3: mark(deck, ok, n, enhancement="m_steel")
blue = lambda deck, ok, n=2: mark(deck, ok, n, seal="Blue")
nine = lambda c: c[1] == 9

# 名目 → (牌组, 哪种专打规则)
DECKS = {
    "原样": (PLAIN, "Flush"),
    "25 张红桃": (recolor(12), "Flush"),
    "25 张红桃，玻璃在红桃上": (glass(recolor(12), heart), "Flush"),
    "25 张红桃，玻璃在杂色上": (glass(recolor(12), other), "Flush"),
    "再加钢铁、蓝封，在杂色上": (blue(steel(glass(recolor(12), heart), other), other), "Flush"),
    "再加钢铁、蓝封，在红桃上": (blue(steel(glass(recolor(12), heart), heart), heart), "Flush"),
    "10 张 9": (rerank({9: 10}), "Four of a Kind"),
    "10 张 9、8 张 5": (rerank({9: 10, 5: 8}), "Four of a Kind"),
    "10 张 9，玻璃在 9 上": (glass(rerank({9: 10}), nine), "Four of a Kind"),
    "6 到 10 各 7 张": (rerank({6: 7, 7: 7, 8: 7, 9: 7, 10: 7}), "Straight"),
}


def specialist(want):
    """专打一种牌型：手里有（或有更大的）就打分最高的一手；没有就弃掉不相干的，最多 5 张；弃不了就打分最高的。"""
    good = torch.tensor([h in (want, "Straight Flush", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five") for h in HANDS], device=DEVICE)

    def fight(x):
        w = width(x.cards)
        full, cards, SUBS = x.open(), x.cards[:, :w].long(), GRID[w].subs
        hit = good[full.kind] & full.valid
        play = torch.where(hit.any(1), full.score.masked_fill(~hit, -1).argmax(1), full.score.masked_fill(~full.valid, -1).argmax(1))
        deck = x.cards.long()
        what = C["fits" if want == "Flush" else "ranks"]
        need = what[cards].gather(2, what[deck].sum(1).argmax(1)[:, None, None].expand(-1, w, 1))[..., 0] > 0
        junk = ~need & (cards < HIDDEN)
        size = SUBS.sum(1)
        drop = (SUBS @ junk.float()[..., None])[..., 0]  # 每种选法里有几张是不相干的
        # 选得全是不相干的、越多越好；一样多时先弃筹码小的
        value = drop - 0.001 * (SUBS @ C["chips"][cards][..., None])[..., 0]
        fine = (drop == size) & full.valid  # 选得全是不相干的，也带上了被强制选中的牌（蔚蓝之铃）
        throw = value.masked_fill(~fine, -1e9).argmax(1)
        discard = ~hit.any(1) & full.can_discard & fine.any(1)
        return discard.long(), torch.where(discard, throw, play)

    return fight


def follow(starts, logs, stop=2):
    """头两个底注里：打了什么牌型，玻璃、钢铁、蓝封用没用上。"""
    n, hands = Counter(), Counter()
    for (root, start, *_), log in zip(starts, logs):
        env = Env(root, start)
        for a in log:
            o = env.observe()
            if o["ante"] >= ANTE + stop:
                break
            events = env.step(a)[2]
            n["discard"] += a[0] == "discard"
            if a[0] != "play":
                continue
            hand = [(c, a[1] >> i & 1) for i, c in enumerate(o["hand"]) if c]
            scored = next((e for e in events if e[0] == "hand_scored"), None)
            hands[scored[1] if scored else "作废"] += 1
            n["play"] += 1
            has = lambda what, on: sum(on == picked and what in c[2:5] for c, picked in hand)
            n["glass_hand"] += has("m_glass", 1) + has("m_glass", 0)
            n["glass_used"] += has("m_glass", 1)
            n["steel_hand"] += has("m_steel", 1) + has("m_steel", 0)
            n["steel_kept"] += has("m_steel", 0)
            if any(e[0] in ("blind_defeated", "won") for e in events):
                n["blind"] += 1
                n["blue_hand"] += has("Blue", 1) + has("Blue", 0)
                n["blue_kept"] += has("Blue", 0)
    return n, hands


@torch.no_grad()
def walk(seed):
    """每副牌：策略自己打、专打规则打，各 GAMES 局。返回 {牌组: {谁打: 成绩和统计}}。"""
    run = planned(seed)[f"{OLD}·{NAMES[0]}"][0] if seed in PLANNED else cases()[seed][FULL][0]
    play, shop, goods, out = network(run), store(run, raw=True), stock(run), {}
    crew, starts = Crew(goods, 8), {}
    for name, (deck, want) in DECKS.items():
        plan = PLANS.index({"Flush": "suit", "Four of a Kind": "rank"}.get(want, "free")) if seed in PLANNED and deck is not PLAIN else 0
        starts[name], out[name] = [(r, {"deck": deck, "levels": LEVELS, "dollars": 20, "ante": ANTE}, 1.0, plan) for r in ROOTS], {}
    wants = sorted({want for _, want in DECKS.values()})
    for who, rule, some in [("策略", None, list(DECKS)), *(("专打", specialist(w), [k for k, (_, want) in DECKS.items() if want == w]) for w in wants)]:  # 打法一样的牌组一起打，快得多
        stage = contest(play, shop, crew, [*ROOTS] * len(some), [x for name in some for x in starts[name]], rule=rule)["stage"]
        logs = crew.logs()
        for i, name in enumerate(some):
            out[name][who] = (stage[i * GAMES : (i + 1) * GAMES], *follow(starts[name][:256], [logs[i * GAMES + j] for j in range(256)]))
    for name in DECKS:
        s = {who: v[0] for who, v in out[name].items()}
        print(f"  训练 {seed} {name}：" + "；".join(f"{who} 过第 5 底注 {np.mean(v >= 15):.1%}，平均 {np.mean(v // 3):.2f}" for who, v in s.items()), flush=True)
    crew.close()
    return out


def within(xs, form):
    """几次训练的平均，和 95% 区间的一半。只有一次时不给区间。"""
    if len(xs) < 2:
        return form.format(xs[0])
    mean, low, _ = interval(xs)
    return form.format(mean) + " ±" + form.format(mean - low)


def tell(found):
    """三次训练各算一个数，再给 95% 区间。"""
    rows = []
    for name in DECKS:
        for who in ("策略", "专打"):
            got = [f[name][who] for f in found]
            n, hands = sum((x[1] for x in got), Counter()), sum((x[2] for x in got), Counter())
            share = lambda *k: f"{sum(hands[h] for h in k) / sum(hands.values()):.0%}"
            part = lambda a, b: f"{n[a] / n[b]:.0%}" if n[b] > 50 else "–"
            rows.append([name, who, *(within([float(np.mean(x[0] >= k)) for x in got], "{:.1%}") for k in (15, 18)), within([float(np.mean(x[0] // 3)) for x in got], "{:.2f}"),
                         share("Flush", "Straight Flush"), share("Straight"), share("Four of a Kind", "Five of a Kind"), share("Full House"), share("Three of a Kind"),
                         part("glass_used", "glass_hand"), part("steel_kept", "steel_hand"), part("blue_kept", "blue_hand"), f"{n['discard'] / max(n['blind'], 1):.1f}"])  # fmt: skip
    head = ["牌组", "谁打", "过第 5 底注", "过第 6 底注", "平均过几个底注", "同花", "顺子", "四条", "葫芦", "三条", "手里的玻璃打出去", "手里的钢铁留住", "过关时蓝封留住", "每过一个盲注弃几次"]
    return table(head, rows)


def stored(seeds):
    """这几次训练存好的结果，还没跑过的跳过。"""
    return [pickle.loads(f.read_bytes()) for s in seeds if (f := OUT / f"formed-{s}.pkl").exists()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["walk", "tell"])
    p.add_argument("seeds", type=int, nargs="*")
    a = p.parse_args()
    if a.what == "walk":
        for s in a.seeds or sorted(cases()):
            (OUT / f"formed-{s}.pkl").write_bytes(pickle.dumps(walk(s)))
    for title, seeds in (("上一阶段", sorted(cases())), ("指定过打法的", PLANNED)):
        if found := stored(seeds):
            print(f"\n{title}，{len(found)} 次训练\n" + "\n".join(tell(found)))


if __name__ == "__main__":
    main()
