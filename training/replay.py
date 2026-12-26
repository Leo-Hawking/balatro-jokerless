"""回放：冻结的策略打一批新局并记下每个动作，再从根种子逐步重放，核对结果，统计每个盲注怎么打、商店做了什么。

    python -m training.replay W-s8                      # 第一底注的策略，不购物，2,048 局，约 10 秒
    python -m training.replay A2-Ws8-s1                 # 第二底注的策略，按价值买星球，打两个底注，约 30 秒
    python -m training.replay A2-Ws8-s1 --root 1100003  # 逐步打印一局
    python -m training.replay J-Ws7warm50ks14long-s24-practice   # 联合训练的策略，商店由商店网络决定
    python -m training.replay chase --two               # 手写规则打两个底注；G2 是第一底注的手写规则
"""

import argparse
from collections import Counter

import numpy as np
from balatro_rl import Env

from .ante_two import snapshot
from .baselines import chase, rule
from .encoding import DEVICE, SLOTS
from .evaluate import greedy
from .models import PlayNet, adopt
from .report import card, table
from .runner import BUILDS, PLANET_HAND, Game, b0, b1, entry_name, play_all
from .shopnet import ShopNet, shopping
from .splits import DEV_PILOT

SLOT = {"Small": "小盲", "Big": "大盲", "Boss": "Boss", "Small2": "二底小盲", "Big2": "二底大盲", "Boss2": "二底 Boss"}
TO = {p: f"去{name}前".replace("Boss前", "Boss 前").replace("去Boss", "去 Boss") for p, name in SLOT.items()}  # 商店按接下来打哪个盲注来叫
HAND = {
    "Flush Five": "同花五条", "Flush House": "同花葫芦", "Five of a Kind": "五条", "Straight Flush": "同花顺", "Four of a Kind": "四条",
    "Full House": "葫芦", "Flush": "同花", "Straight": "顺子", "Three of a Kind": "三条", "Two Pair": "两对", "Pair": "对子", "High Card": "高牌",
}  # fmt: skip


def play(roots, choose, build=b0, task="ante", block=4096, shop=None):
    """打到任务结束。返回每局的完整动作记录和打过的盲注数。分块推进只为省内存。"""
    logs, stage = [], np.zeros(len(roots), int)
    for start in range(0, len(roots), block):
        games = [Game(Env(r), None if shop else build) for r in roots[start : start + block]]
        for i, before, _, _, cleared in play_all(games, choose, task, shop):
            if cleared:
                stage[start + i] = 3 * (before["ante"] - 1) + SLOTS[before["next_blind"]] + 1
        logs += [g.log for g in games]
    return logs, stage


def bought(obs, action):
    """这一步得到的星球（买明牌或从天体包里选），没有就是 None。"""
    if action[0] == "buy_and_use":
        return obs["shop"][action[1]][0]
    return obs["pack"][action[1]] if action[0] == "pick" else None


def tally(roots, logs, stages):
    """从根种子按记录逐步重放。动作不合法时引擎会报错，打过的盲注数对不上时断言会报错。

    返回 Counter，键是（位置，名目，…）。位置是 SLOT 里的盲注、某种 Boss（第二底注的后面加 2），或商店 shop-<下一个盲注>。
    """
    n = Counter()
    for root, log, stage in zip(roots, logs, stages):
        env, passed = Env(root), 0
        for action in log:
            obs, kind = env.observe(), action[0]
            shop, second = f"shop-{entry_name(obs)}", "2" * (obs["ante"] > 1)
            if kind == "leave_shop":
                n[shop, "visit"] += 1
                n[shop, "dollars"] += obs["dollars"]
                n[shop, "chance"] += len(b1(obs, env)) > 1  # 货架上还有买得起、对得上主牌型的星球
            events = env.step(action)[2]
            if item := bought(obs, action):
                n[shop, "buy"] += 1
                n[shop, "planet", PLANET_HAND.get(item, item)] += 1
            if kind == "buy_and_use":
                n[shop, "spent"] += obs["shop"][action[1]][1]
            elif kind == "open_pack":
                n[shop, "pack"] += 1
                n[shop, "spent"] += obs["shop_packs"][action[1]][1]
            elif kind == "play_blind":
                places = [entry_name(obs)] + [obs["blinds"][2] + second] * (obs["next_blind"] == "Boss")
                used = 0
                for p in places:
                    n[p, "games"] += 1
                    for h in ("Flush", "Straight"):
                        n[p, "level", h] += obs["levels"][h]
            elif kind in ("play", "discard"):
                hand = obs["hand"]
                kept = [c for i, c in enumerate(hand) if not action[1] >> i & 1]
                won = any(e[0] in ("blind_defeated", "won") for e in events)
                over = won or events[-1:] == [("lost",)]
                used += kind == "discard"
                passed += won
                for p in places:
                    n[p, kind] += 1
                    n[p, kind + "_cards"] += len(hand) - len(kept)
                    if kind == "discard":
                        n[p, "keep_suit", max(Counter(c[0] for c in kept if c and not c[6]).values(), default=0)] += 1
                        n[p, "keep_pair"] += max(Counter(c[1] for c in kept if c).values(), default=0) > 1
                    for e in events:
                        if e[0] == "hand_scored":
                            n[p, "hand", e[1]] += 1
                            n[p, "points", e[1]] += e[4]
                    if over:
                        n[p, "won"] += won
                        n[p, "used", used] += 1
                        n[p, "spare"] += won * (obs["hands_left"] - 1)
        assert passed == stage, f"根 {root}：重放打过 {passed} 盲，原记录 {stage}"
    return n


def describe(n):
    """把计数写成几张表。"""
    places = [p for p in SLOT if n[p, "games"]]
    names = [SLOT[p] for p in places]
    per = lambda p, key, over="games": n[p, key] / max(n[p, over], 1)
    keep = lambda p, k: sum(v for key, v in n.items() if key[:2] == (p, "keep_suit") and key[2] >= k) / max(n[p, "discard"], 1)
    rows = [
        ["开打局数", *(f"{n[p, 'games']:,}" for p in places)],
        ["通过率", *(f"{per(p, 'won'):.1%}" for p in places)],
        *([f"开打时{HAND[h]}的平均等级", *(f"{n[p, 'level', h] / max(n[p, 'games'], 1):.2f}" for p in places)] for h in ("Flush", "Straight")),
        ["出牌次数", *(f"{per(p, 'play'):.2f}" for p in places)],
        ["弃牌次数", *(f"{per(p, 'discard'):.2f}" for p in places)],
        *([f"弃 {k} 次的局", *(f"{n[p, 'used', k] / max(n[p, 'games'], 1):.0%}" for p in places)] for k in range(4)),
        ["每次出几张", *(f"{per(p, 'play_cards', 'play'):.2f}" for p in places)],
        ["每次弃几张", *(f"{per(p, 'discard_cards', 'discard'):.2f}" for p in places)],
        ["弃牌时留着 ≥3 张同花色", *(f"{keep(p, 3):.0%}" for p in places)],
        ["弃牌时留着 ≥4 张同花色", *(f"{keep(p, 4):.0%}" for p in places)],
        ["弃牌时留着对子", *(f"{per(p, 'keep_pair', 'discard'):.0%}" for p in places)],
        ["过关时还剩的出牌次数", *(f"{per(p, 'spare', 'won'):.2f}" for p in places)],
    ]
    text = ["### 每个盲注", "", *table(["", *names], rows)]
    total = {p: (n[p, "play"], sum(v for k, v in n.items() if k[:2] == (p, "points"))) for p in places}
    share = lambda x: f"{x:.1%}" if x < 0.01 else f"{x:.0%}"
    rows = [
        [name, *(f"{share(n[p, 'hand', h] / max(total[p][0], 1))} / {n[p, 'points', h] / max(n[p, 'hand', h], 1):.0f} / {n[p, 'points', h] / max(total[p][1], 1):.0%}" for p in places)]
        for h, name in HAND.items() if any(n[p, "hand", h] for p in places)
    ]  # fmt: skip
    text += ["### 打出的牌型", "", "每格依次是：占出牌次数的比例 / 平均得分 / 占总得分的比例。", "", *table(["牌型", *names], rows)]
    rows = []
    for b in sorted({k[0] for k in n if k[0].startswith("bl_")}, key=lambda b: (b.endswith("2"), b)):
        top = sorted(((v, k[2]) for k, v in n.items() if k[:2] == (b, "hand")), reverse=True)[:3]
        rows.append([("二底 " if b.endswith("2") else "") + b[3:].rstrip("2"), f"{n[b, 'games']:,}", f"{per(b, 'won'):.1%}", f"{per(b, 'play'):.2f}", f"{per(b, 'discard'):.2f}", "、".join(f"{HAND[h]} {v / n[b, 'play']:.0%}" for v, h in top)])
    text += ["### 各种 Boss", "", *table(["Boss", "开打", "通过率", "出牌次数", "弃牌次数", "最常打的牌型"], rows)]
    rows = []
    for p in places[1:]:
        s = f"shop-{p}"
        got = sorted(((v, k[2]) for k, v in n.items() if k[:2] == (s, "planet")), reverse=True)[:4]
        rows.append([
            TO[p], f"{n[s, 'visit']:,}", f"{per(s, 'dollars', 'visit'):.1f}", f"{per(s, 'chance', 'visit'):.0%}", f"{per(s, 'buy', 'visit'):.2f}",
            f"{per(s, 'pack', 'visit'):.2f}", f"{per(s, 'spent', 'visit'):.2f}", "、".join(f"{HAND.get(h, h)} {v / max(n[s, 'visit'], 1):.2f}" for v, h in got),
        ])  # fmt: skip
    text += ["### 商店", "", *table(["商店", "进店次数", "离店时的钱", "还买得到主牌型的星球", "每店得到几张星球", "每店开几个天体包", "每店花几元", "最多的几种（每店几张）"], rows)]
    return text


def show(root, log):
    """逐步打印一局。"""
    env, write = Env(root), lambda c: card(c) if c else "暗牌"
    lines = [f"根 {root}。括号里的牌已失效。"]
    for action in log:
        obs, kind = env.observe(), action[0]
        events = env.step(action)[2]
        if kind == "play_blind":
            total = 0
            boss = f"（{obs['blinds'][2][3:]}）" if obs["next_blind"] == "Boss" else ""
            lines += ["", f"{SLOT[entry_name(obs)]}{boss}，目标 {events[0][2]:.0f}"]
        elif kind in ("play", "discard"):
            picked = " ".join(write(c) for i, c in enumerate(obs["hand"]) if action[1] >> i & 1)
            line = f"  手牌 {' '.join(map(write, obs['hand']))}  {'出' if kind == 'play' else '弃'} {picked}"
            for e in events:
                if e[0] == "hand_scored":
                    total += e[4]
                    line += f"  {HAND[e[1]]} {e[4]:.0f} 分，累计 {total:.0f}"
                elif e[0] in ("blind_defeated", "won"):
                    line += "，过关"
                elif e[0] == "lost":
                    line += "，失败"
            lines.append(line)
        elif kind == "leave_shop":
            lines.append(f"  商店：带着 {obs['dollars']} 元离开")
        elif item := bought(obs, action):
            hand = PLANET_HAND.get(item)
            lines.append(f"  商店：{'买' if kind == 'buy_and_use' else '包里选'}{HAND[hand]}星球，升到 {obs['levels'][hand] + 1} 级" if hand else f"  商店：{item}")
        else:
            lines.append(f"  商店：花 {obs['shop_packs'][action[1]][1]} 元开天体包" if kind == "open_pack" else f"  商店：{action}")
    return "\n".join(lines)


def network(name):
    """运行名 → 训练完的出牌网络。"""
    x = snapshot(name)
    return adopt(PlayNet(x["config"]["width"]).to(DEVICE), x["net"]).eval()


def policy(name):
    """运行名或规则名 → 出牌函数。"""
    if name in ("G2", "chase"):
        return rule(True) if name == "G2" else chase
    return greedy(network(name), snapshot(name)["config"]["draws"])


def store(name, raw=False):
    """联合训练的运行名 → 它的商店策略（raw 时返回网络本身）；其他名字没有商店网络，返回 None。"""
    if not name.startswith("J-"):
        return None
    net = ShopNet().to(DEVICE)
    net.load_state_dict(snapshot(name)["shop"])
    return net.eval() if raw else shopping(net.eval())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="运行名，如 W-s8、A2-Ws8-s1；或规则名 G2、chase")
    parser.add_argument("--root", type=int, help="只看这一局")
    parser.add_argument("--two", action="store_true", help="打两个底注，商店按价值买星球。第二底注的策略默认就是这样")
    parser.add_argument("--build", choices=list(BUILDS), help="换一种商店规则")
    args = parser.parse_args()
    two = args.two or args.run.startswith(("A2-", "J-"))
    build = BUILDS[args.build or ("value" if two else "b0")]
    roots = [args.root] if args.root else DEV_PILOT
    logs, stages = play(roots, policy(args.run), build, "ante2" if two else "ante", shop=None if args.build else store(args.run))
    n = tally(roots, logs, stages)
    print(show(args.root, logs[0]) if args.root else "\n".join(describe(n)))


if __name__ == "__main__":
    main()
