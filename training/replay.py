"""回放：冻结的策略打一批新局并记下每个动作，再从根种子逐步重放，核对结果，统计每个盲注怎么打、商店做了什么。

    python -m training.replay W-s8                      # 第一底注的策略，不购物，2,048 局，约 10 秒
    python -m training.replay A2-Ws8-s1                 # 第二底注的策略，按价值买星球，打两个底注，约 30 秒
    python -m training.replay A2-Ws8-s1 --root 1100003  # 逐步打印一局
    python -m training.replay J-Ws7warm50ks14long-s24-practice   # 联合训练的策略，商店由商店网络决定
    python -m training.replay chase --two               # 手写规则打两个底注；G2 是第一底注的手写规则
    python -m training.replay T8-T43-s51-line2 --root 1100003    # 整局训练的策略，打到输为止。各底注的统计用 training.studies.journey
"""

import argparse
import re
from collections import Counter

import numpy as np
from balatro_rl import Env

from . import ROOT
from . import onenet
from .ante_two import snapshot
from .baselines import chase, rule
from .evaluate import greedy, place
from .models import PlayNet, revive
from .text import card, table
from .runner import BUILDS, PLANET_HAND, Game, Stock, b0, b1, entry_name, play_all
from .shopnet import ShopNet, shopping
from .splits import DEV_PILOT

SLOT = {"Small": "小盲", "Big": "大盲", "Boss": "Boss", "Small2": "二底小盲", "Big2": "二底大盲", "Boss2": "二底 Boss"}
TO = {p: f"去{name}前".replace("Boss前", "Boss 前").replace("去Boss", "去 Boss") for p, name in SLOT.items()}  # 商店按接下来打哪个盲注来叫
HAND = {
    "Flush Five": "同花五条", "Flush House": "同花葫芦", "Five of a Kind": "五条", "Straight Flush": "同花顺", "Four of a Kind": "四条",
    "Full House": "葫芦", "Flush": "同花", "Straight": "顺子", "Three of a Kind": "三条", "Two Pair": "两对", "Pair": "对子", "High Card": "高牌",
}  # fmt: skip
_ZH = ROOT / "vendor/balatro_src/localization/zh_CN.lua"  # 原版的中文语言文件，只读取，不进仓库
MARK = {"m_glass": "玻", "m_steel": "钢", "m_mult": "倍", "m_bonus": "筹", "m_lucky": "运", "m_wild": "万", "m_gold": "金", "m_stone": "石"}  # 逐步记录里跟在牌后面的一个字
_BOSS_NAME = dict(re.findall(r'\b(bl_\w+)=\{\s*name="([^"]+)"', _ZH.read_text("utf-8"))) if _ZH.exists() else {}
boss_name = lambda key: _BOSS_NAME.get(key, key[3:])  # Boss 的中文译名；没有原版文件时用英文代号


TAROT_NAME = {
    "c_fool": "愚者（复制上一张用过的塔罗或星球牌）", "c_magician": "魔术师（2 张变幸运牌）", "c_high_priestess": "女祭司（给 2 张星球牌）", "c_empress": "皇后（2 张加 4 倍率）",
    "c_emperor": "皇帝（给 2 张塔罗牌）", "c_heirophant": "教皇（2 张加 30 筹码）", "c_lovers": "恋人（1 张变万能花色）", "c_chariot": "战车（1 张变钢铁牌）", "c_justice": "正义（1 张变玻璃牌）",
    "c_hermit": "隐者（钱翻倍，最多加 20）", "c_wheel_of_fortune": "命运之轮（无作用）", "c_strength": "力量（2 张点数加 1）", "c_hanged_man": "倒吊人（摧毁 2 张）", "c_death": "死神（1 张变成另 1 张）",
    "c_temperance": "节制（无作用）", "c_devil": "恶魔（1 张变黄金牌）", "c_tower": "高塔（1 张变石头牌）", "c_star": "星星（3 张变方片）", "c_moon": "月亮（3 张变梅花）", "c_sun": "太阳（3 张变红桃）",
    "c_judgement": "审判（禁用）", "c_world": "世界（3 张变黑桃）",
}  # fmt: skip


GHOST_NAME = {
    "c_talisman": "护身符（1 张加金色蜡封）", "c_deja_vu": "既视感（1 张加红色蜡封）", "c_trance": "入迷（1 张加蓝色蜡封）", "c_medium": "灵媒（1 张加紫色蜡封）",
    "c_aura": "光环（1 张加随机版本）", "c_cryptid": "神秘生物（1 张多复制 2 张）", "c_sigil": "符印（手牌全变成同一种花色）", "c_ouija": "占卜（手牌全变成同一种点数，手牌上限少 1）",
    "c_immolate": "火祭（摧毁 5 张，得 20 元）", "c_familiar": "使魔（毁 1 张，加 3 张强化的人头牌）", "c_grim": "严峻（毁 1 张，加 2 张强化的 A）", "c_incantation": "咒语（毁 1 张，加 4 张强化的数字牌）",
}  # fmt: skip


def play(roots, choose, build=b0, task="ante", block=4096, shop=None, begin=None, stock=0):
    """打到任务结束。返回每局的完整动作记录和打过的盲注数。分块推进只为省内存。begin 是每局的开局状态，不给就是普通开局。
    stock 是商店开放到哪一档（见 goods），有商店网络、开放到优惠券以上时要给。"""
    logs, stage = [], np.zeros(len(roots), int)
    for start in range(0, len(roots), block):
        games = [Game(Env(r, begin[start + j] if begin else None), None if shop else build, goods=stock) for j, r in enumerate(roots[start : start + block])]
        for i, before, _, _, cleared in play_all(games, choose, task, shop):
            stage[start + i] = place(before, cleared)
        logs += [g.log for g in games]
    return logs, stage


def item_of(obs, action):
    """这一步买、拿、用、卖的是什么。没有就是 None。"""
    zone = {"buy_and_use": "shop", "buy_card": "shop", "open_pack": "shop_packs", "use": "consumables", "sell": "consumables", "pick": "pack"}.get(action[0])
    return None if zone is None else obs[zone][action[1]] if zone == "pack" else obs[zone][action[1]][0]


def bought(obs, action):
    """这一步得到的星球（买明牌或从天体包里选），没有就是 None。女祭司、愚者给的不算，那是另外用掉的。"""
    item = item_of(obs, action)
    return item if action[0] in ("buy_and_use", "pick") and item in PLANET_HAND else None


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
                n[shop, "planet", PLANET_HAND[item]] += 1
            if kind in ("buy_and_use", "buy_card"):
                n[shop, "spent"] += obs["shop"][action[1]][1]
            elif kind == "open_pack":
                n[shop, "pack"] += "celestial" in item_of(obs, action)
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


TRIM = {"foil": "闪箔", "holo": "镭射", "polychrome": "多彩", "Gold": "金封", "Red": "红封", "Blue": "蓝封", "Purple": "紫封"}


def full_card(c):
    """一张牌的全称：花色点数，加上强化、版本、蜡封各一两个字。暗牌只写“暗牌”。"""
    return card(c) + "".join(names[x] for names, x in zip((MARK, TRIM, TRIM), c[2:5]) if x) if c else "暗牌"


def show(root, log):
    """逐步打印一局。"""
    env, write = Env(root), full_card
    place = lambda obs: SLOT[entry_name(obs)] if obs["ante"] <= 2 else f"第 {obs['ante']} 底注{SLOT[obs['next_blind']]}"
    lines = [f"开局种子 {root}。括号里的牌已失效。"]
    for action in log:
        obs, kind = env.observe(), action[0]
        events = env.step(action)[2]
        if kind == "play_blind":
            total = 0
            boss = f"（{boss_name(obs['blinds'][2])}）" if obs["next_blind"] == "Boss" else ""
            lines += ["", f"{place(obs)}{boss}，目标 {events[0][2]:.0f}"]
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
        elif kind == "reroll":
            lines.append(f"  商店：花 {obs['reroll_cost']} 元刷新")
        elif kind == "skip_pack":
            lines.append("  商店：包里剩下的都不要")
        else:
            item, hand = item_of(obs, action), PLANET_HAND.get(item_of(obs, action))
            pack = lambda key: next(name for kind, name in (("celestial", "天体包"), ("arcana", "塔罗包"), ("standard", "标准包"), ("spectral", "幻灵包")) if kind in key)
            what = f"{HAND[hand]}星球，升到 {obs['levels'][hand] + 1} 级" if hand else full_card(item) if isinstance(item, tuple) else (TAROT_NAME | GHOST_NAME).get(item) or pack(item)
            verb = {"buy_and_use": "买下就用", "buy_card": "买下留着", "open_pack": "打开", "pick": "包里选", "use": "用掉", "sell": "卖掉"}[kind]
            aim = action[2] if len(action) > 2 else None
            on = [obs["hand"][i] for i in aim] if isinstance(aim, tuple) else [c for i, c in enumerate(obs["hand"]) if aim >> i & 1] if aim else []
            where = "把 {} 变成 {}".format(*map(write, on)) if isinstance(aim, tuple) else f"用在 {' '.join(map(write, on))}" if on else ""
            lines.append(f"  {'战斗中' if obs['phase'] == 'hand' else '商店'}：{verb}{what}" + (f"，{where}" if where else ""))
    return "\n".join(lines)


def network(name):
    """运行名 → 训练完的出牌网络。"""
    x = snapshot(name)
    if "one" in x:  # 出牌和商店是同一个网络
        return onenet.load(x["one"]).eval()
    return revive(PlayNet, x["net"]).eval()


def policy(name):
    """运行名或规则名 → 出牌函数。"""
    if name in ("G2", "chase"):
        return rule(True) if name == "G2" else chase
    return greedy(network(name), snapshot(name)["config"]["draws"])


def goods(name):
    """这次训练的商店开放到哪一档：0 只有星球，1 加塔罗牌，2 加标准包，3 加幻灵包，4 加优惠券，5 加跳盲，6 加拆包时用手里的牌，7 全部放开。"""
    c = snapshot(name)["config"]
    return Stock(sum(c.get(k, 0) for k in ("tarot", "standard", "spectral", "voucher", "skip", "handy", "open")), c.get("ban", ""), c.get("one", 0))


def store(name, raw=False):
    """联合训练的运行名 → 它的商店策略（raw 时返回网络本身）；其他名字没有商店网络，返回 None。"""
    if not name.startswith(("J-", "T-", "T8-")):
        return None
    x = snapshot(name)
    net = onenet.load(x["one"]).eval() if "one" in x else revive(ShopNet, x["shop"]).eval()
    return net if raw else shopping(net, network(name), goods(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="运行名，如 W-s8、A2-Ws8-s1；或规则名 G2、chase")
    parser.add_argument("--root", type=int, help="只看这一局")
    parser.add_argument("--two", action="store_true", help="打两个底注，商店按价值买星球。第二底注的策略默认就是这样")
    parser.add_argument("--build", choices=list(BUILDS), help="换一种商店规则")
    args = parser.parse_args()
    full = args.run.startswith("T8-")
    assert args.root or not full, "整局训练的统计请用 python -m training.studies.journey"
    two = args.two or args.run.startswith(("A2-", "J-", "T-"))
    build = BUILDS[args.build or ("value" if two else "b0")]
    roots = [args.root] if args.root else DEV_PILOT
    logs, stages = play(roots, policy(args.run), build, "ante8" if full else "ante2" if two else "ante", shop=None if args.build else store(args.run), stock=0 if args.build else goods(args.run))
    n = tally(roots, logs, stages)
    print(show(args.root, logs[0]) if args.root else "\n".join(describe(n)))


if __name__ == "__main__":
    main()
