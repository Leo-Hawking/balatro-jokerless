"""完整对局的统计，按底注分开：每个阶段怎么打牌、怎么花钱、牌组长成什么样，好看出前期、中期、后期的打法是不是不同。

    python -m training.studies.journey T8-T43-s51-line2 --games 2048

先让策略打一批新局，再从种子逐步重放，数字全部来自重放。
"""

import argparse
from collections import Counter
from math import comb

import numpy as np
from balatro_rl import ENHANCEMENTS, HANDS, SUITS, Env

from ..encoding import BOSS, SLOTS, TAROTS, H
from ..replay import GHOST_NAME, HAND, SLOT, TAROT_NAME, TRIM, boss_name, full_card, goods, item_of, play, policy, store
from ..runner import PLANET_HAND
from ..tarot import EFFECT
from ..text import table
from .study import BLINDS, GOODS, full_name

ANTES = range(1, 9)
MARK_NAME = {
    "m_glass": "玻璃牌", "m_steel": "钢铁牌", "m_mult": "加倍率的牌", "m_bonus": "加筹码的牌", "m_lucky": "幸运牌",
    "m_wild": "万能牌", "m_gold": "黄金牌", "m_stone": "石头牌",
}  # fmt: skip
assert set(MARK_NAME) == set(ENHANCEMENTS)
SHOP = ("planet", "celestial", "tarot", "arcana", "standard", "spectral", "reroll")
INCOME = {"base": "盲注奖励", "spare": "剩余出牌次数", "interest": "利息", "cards": "战斗中牌和 Boss 带来的得失", "hermit": "隐者翻倍", "burn": "火祭", "extra": "卖牌"}
GIVES = {"c_hermit": "hermit", "c_immolate": "burn"}  # 用掉就给钱的牌


def whole_deck(obs):
    return [c for zone in ("hand", "unseen", "discard") for c in obs[zone] if c]


def main_hand(obs):
    """当时等级最高的牌型；还没分出高下时算顺子，因为它后来最常成为主牌型。"""
    return max(obs["levels"], key=lambda h: (obs["levels"][h], h == "Straight"))


def missed(kind, picked, kept):
    """打顺子或同花时，手里有几张没打出去的玻璃牌本来能换进去：顺子看点数和打出的某张普通牌相同，同花看花色相同。盖着的牌不算。"""
    plain = [c for c in picked if c and c[2] != "m_glass"]
    suits = Counter(c[0] for c in picked if c and c[2] != "m_wild").most_common(1)  # 同花的花色
    fits = lambda c: any(c[1] == p[1] for p in plain) if kind == "Straight" else bool(plain and suits) and c[0] == suits[0][0]
    return sum(c[2] == "m_glass" and not c[6] and fits(c) for c in kept if c)


def sort_of(item, main):
    """货架上、包里的一样东西算哪一类：主牌型的星球、别的星球、塔罗牌、游戏牌，或者哪种卡包。"""
    if isinstance(item, tuple):
        return "card"
    if item.startswith("p_"):
        return item.split("_")[1]
    return "tarot" if item not in PLANET_HAND else "main" if PLANET_HAND[item] == main else "other"


def copied(obs, action):
    """死神、神秘生物照着抄的是哪张牌：(用的什么, 那张牌)。别的动作是 None。"""
    aim, item = action[2] if len(action) > 2 else None, item_of(obs, action)
    if isinstance(aim, tuple):  # 只有死神要说清把哪张变成哪张
        return item, obs["hand"][aim[1]]
    return (item, obs["hand"][aim.bit_length() - 1]) if item == "c_cryptid" else None


def onto(obs, action):
    """用塔罗牌给手牌加强化时，手里正好有带版本或蜡封、还没强化过的牌，有没有贴到它身上。
    返回 (哪种塔罗牌, 贴上了没有, 随便选会贴上的机会)。不是加强化，或者没得比的，是 None。"""
    aim, item = action[2] if len(action) > 2 else None, item_of(obs, action)
    if not isinstance(aim, int) or not aim or not isinstance(item, str) or EFFECT.get(item, "?")[0] != "enhance":
        return None
    free = [i for i, c in enumerate(obs["hand"]) if c and not c[2]]
    ours = [i for i in free if obs["hand"][i][3] or obs["hand"][i][4]]
    if not 0 < len(ours) < len(free):
        return None
    return item, any(aim >> i & 1 for i in ours), 1 - comb(len(free) - len(ours), aim.bit_count()) / comb(len(free), aim.bit_count())


def journey(roots, logs, scale=1.0, begin=None):
    """返回 Counter，键的第一项是第几底注。打过的盲注数另外返回，好和对局时的记录核对。begin 是每局的开局状态，不给就是普通开局。

    钱按底注记账：打过 Boss 以后的那家店算下一个底注，那场 Boss 战的收入也跟着算下一个底注。每局的账都要对得上。
    """
    n, stages = Counter(), []
    for root, log, start in zip(roots, logs, begin or [None] * len(roots)):
        env, stage, shopping, fight, built = Env(root, start, scale), 0, False, {}, {}
        cash, look, top = env.observe()["dollars"], False, 1  # look：货架是新的，还没数过；top：上次开打时最高的牌型等级
        source = "tarot"  # 槽位里的星球牌是谁给的：过关时的蓝封，或者女祭司、愚者
        for action in log:
            obs, kind = env.observe(), action[0]
            a, slot, phase, money = obs["ante"], obs["next_blind"], obs["phase"], obs["dollars"]
            if kind == "play_blind":
                n[a, slot, "games"] += 1
                n[a, "grown"] += max(obs["levels"].values()) - top
                top = max(obs["levels"].values())
                fight = Counter()
                if slot == "Small":
                    cards = whole_deck(obs)
                    n[a, "start"] += 1
                    n[a, "size"] += len(cards)
                    stars = sum(sum(x is not None for x in c[2:5]) > 1 for c in cards)  # 叠了两种以上的牌
                    n[a, "stacked"] += stars
                    built[a] = min(sum(c[4] == "Blue" for c in cards), 3), min(stars, 2)
                    n[a, "suit"] += max(sum(c[0] == s and c[2] != "m_stone" for c in cards) for s in SUITS) / len(cards)
                    n[a, "cash"] += money
                    n[a, "top level"] += max(obs["levels"].values())
                    for h, level in obs["levels"].items():
                        n[a, "level", h] += level
                    marks = Counter(c[2] for c in cards)
                    for m, k in (marks + Counter(x for c in cards for x in c[3:5])).items():
                        n[a, "deck", m] += k
                    for c in cards:
                        if c[2] in ("m_glass", "m_steel"):  # 做在什么点数上
                            n[a, "rank", c[2], c[1]] += 1
                    home = (max(obs["levels"].values()), marks["m_glass"], marks["m_steel"])  # 这个底注开打时的家底
                    n[a, "home", home, "games"] += 1
            elif phase in ("shop", "planet_pack", "tarot_pack", "standard_pack", "spectral_pack"):
                main = main_hand(obs)
                if not shopping:
                    shopping = look = True
                    for item, _ in obs["shop_packs"]:
                        n[a, "offer", sort_of(item, main)] += 1
                    n[a, "visits"] += 1
                    n[a, "enter"] += money
                if look:
                    look = False
                    for item, _ in obs["shop"]:
                        n[a, "offer", sort_of(item, main)] += 1
                        n[a, "seen", item] += item in TAROT_NAME
                if kind == "leave_shop":
                    shopping = False
                    n[a, "leave"] += money
                elif kind == "reroll":
                    look = True
                    n[a, "buy", "reroll"] += 1
                    n[a, "spent"] += obs["reroll_cost"]
                    n[a, "paid", "reroll"] += obs["reroll_cost"]
                    cash -= obs["reroll_cost"]
                elif kind in ("buy_and_use", "buy_card", "open_pack"):
                    item, zone = item_of(obs, action), "shop_packs" if kind == "open_pack" else "shop"
                    what = item.split("_")[1] if kind == "open_pack" else "planet" if item in PLANET_HAND else "tarot"
                    n[a, "buy", what] += 1
                    n[a, "take", sort_of(item, main)] += 1
                    n[a, "got", item] += what == "tarot"
                    n[a, "spent"] += obs[zone][action[1]][1]
                    n[a, "paid", what] += obs[zone][action[1]][1]
                    cash -= obs[zone][action[1]][1]
                    if kind == "buy_and_use" and what == "tarot":
                        n[a, "used", item, "shop"] += 1
                elif kind == "pick" and phase == "planet_pack":
                    n[a, "drawn", sort_of(item_of(obs, action), main)] += 1
                elif kind == "pick" and phase == "standard_pack":
                    n[a, "added"] += 1
                    for x in item_of(obs, action)[2:5]:
                        n[a, "added", x] += 1
                elif kind == "skip_pack" and phase == "standard_pack":
                    n[a, "passed"] += 1  # 包里剩下的都不要
                elif kind in ("pick", "skip_pack") and phase == "spectral_pack":
                    n[a, "ghost", "got" if kind == "pick" else "passed", item_of(obs, action)] += 1
                elif kind == "pick" and phase == "tarot_pack":
                    n[a, "used", item_of(obs, action), "pack"] += 1
                    n[a, "got", item_of(obs, action)] += 1
                elif kind == "use" and item_of(obs, action) in TAROT_NAME:
                    n[a, "used", item_of(obs, action), "shop"] += 1
                elif kind == "sell":
                    n[a, "sold"] += 1
            elif kind == "use" and item_of(obs, action) in TAROT_NAME:
                n[a, "used", item_of(obs, action), "hand"] += 1
            if kind in ("buy_and_use", "pick", "use") and item_of(obs, action) == "c_fool":  # 愚者复制了什么
                n[a, "fool", sort_of(obs["last_used"], main_hand(obs))] += 1
            if copy := copied(obs, action):
                n[a, "copy", copy[0]] += 1
                for x in copy[1][2:5] if any(copy[1][2:5]) else ("plain",):
                    n[a, "copy", copy[0], x] += x is not None
                n[a, "copy", copy[0], "star"] += sum(x is not None for x in copy[1][2:5]) > 1
            if put := onto(obs, action):
                for what, x in (("times", 1), ("hit", put[1]), ("luck", put[2])):
                    n[a, "onto", put[0], what] += x
            events = env.step(action)[2]
            source = "blue" if kind == "play" else source if kind == "use" and item_of(obs, action) in PLANET_HAND else "tarot"
            for e in events:
                if e[0] == "level_changed" and kind != "play":  # 升级从哪来。The Arm 降级发生在出牌时，不算
                    n[a, "raised", "pack" if kind == "pick" else "shelf" if kind == "buy_and_use" else source] += 1
                elif e[0] == "consumable_created" and kind in ("play", "discard"):
                    n[a, slot, "blue made" if kind == "play" else "purple made"] += 1
            if kind not in ("play", "discard"):
                after = env.observe()
                if kind == "open_pack" and after["phase"] == "tarot_pack":
                    for item in after["pack"]:
                        n[a, "seen", item] += 1
                if kind == "open_pack" and after["phase"] == "spectral_pack":
                    for item in after["pack"]:
                        n[a, "ghost", "seen", item] += 1
                gained = after["dollars"] - cash  # 花掉的已经减过，剩下的是隐者翻倍、火祭、卖牌
                n[a, "income", "extra" if kind == "sell" else GIVES.get(item_of(obs, action), "extra")] += gained
                cash += gained
                continue
            after, paid = env.observe(), sum(e[2] for e in events if e[0] == "blind_defeated")
            fight["cards"] += after["dollars"] - cash - paid
            cash = after["dollars"]
            for e in events:
                if e[0] == "blind_defeated":
                    base, spare = BLINDS[e[1]]["dollars"], obs["hands_left"] - 1
                    for name, x in (("base", base), ("spare", spare), ("interest", e[2] - base - spare), ("cards", fight["cards"])):
                        n[after["ante"], "income", name] += x
            hand = obs["hand"]
            picked = [c for i, c in enumerate(hand) if action[1] >> i & 1]
            kept = [c for i, c in enumerate(hand) if not action[1] >> i & 1]
            n[a, slot, kind] += 1
            n[a, kind + " cards"] += len(picked)
            count = lambda cards, mark: sum(c is not None and c[2] == mark and not c[6] for c in cards)
            if kind == "play":
                for m in ("m_glass", "m_steel"):
                    n[a, "in hand", m] += count(hand, m)
                    n[a, "out", m] += count(picked, m)
                n[a, slot, "glass out"] += count(picked, "m_glass")
            for e in events:
                if e[0] == "hand_scored":
                    n[a, "hand", e[1]] += 1
                    n[a, slot, "hand", e[1]] += 1
                    n[a, "points", e[1]] += e[4]
                    if e[1] in ("Straight", "Flush"):  # 手里的玻璃牌：几张、打出几张、几张能换进去却没打
                        for way, x in (("in", count(hand, "m_glass")), ("out", count(picked, "m_glass")), ("missed", missed(e[1], picked, kept))):
                            n[a, slot, "line", way] += x
                    if e[1] != "High Card":  # 正经牌型：打了几手，手里的强化牌用上多少
                        n[a, slot, "real"] += 1
                        for m in ("m_glass", "m_steel"):
                            n[a, slot, "real in", m] += count(hand, m)
                            n[a, slot, "real out", m] += count(picked, m)
                    if e[1] == "High Card":  # 是在凑牌，还是没别的可打
                        for what, x in (("spare", obs["hands_left"] > 1), ("no discards", obs["discards_left"] == 0), ("cards", len(picked))):
                            n[a, "high", what] += x
                    fight["best"] = max(fight["best"], e[4] / obs["target"])
                elif e[0] == "card_destroyed" and kind == "play" and e[1][2] == "m_glass":
                    n[a, "broke"] += 1
            won = any(e[0] in ("blind_defeated", "won") for e in events)
            if won or events[-1:] == [("lost",)]:
                n[a, "unsettled"] += 0 if won else fight["cards"]
                n[a, slot, "won"] += won
                n[a, slot, "best"] += min(fight["best"], 1)
                n[a, slot, "spare"] += won * (obs["hands_left"] - 1)
                n[a, slot, "blue there"] += won * sum(c is not None and c[4] == "Blue" for zone in ("hand", "unseen", "discard") for c in obs[zone])
                n[a, slot, "blue held"] += won * sum(c is not None and c[4] == "Blue" and not c[6] for c in kept)
                if won:
                    stage = 3 * (a - 1) + SLOTS[slot] + 1
                if slot == "Boss":
                    n[a, "home", home, "won"] += won
                    n[a, "boss", obs["blinds"][2], "games"] += 1
                    n[a, "boss", obs["blinds"][2], "won"] += won
        for a, key in built.items():  # 每个底注开打时有几张蓝封、几张强牌，后来打到了哪里
            for what, x in (("games", 1), ("antes", stage // 3), ("clear", stage == 3 * len(ANTES))):
                n[a, "built", *key, what] += x
        stages.append(stage)
    return n, np.array(stages)


def tale(root, log, scale=1.0):
    """一局的流水，每个盲注一行：(盲注, 目标分, 打出的牌, 弃牌几次, 得分, 开打前在商店里做了什么)。"""
    env, out, did, up = Env(root, None, scale), [], Counter(), {}

    def shopping():
        """上一个盲注以来做的事，说完就清空。升级的牌型只写从几级到几级。"""
        text = [f"{HAND[h]} {a}→{b} 级" for h, (a, b) in up.items()] + [k + f" ×{v}" * (v > 1) for k, v in did.items()]
        did.clear(), up.clear()
        return "、".join(text)

    for action in log:
        obs, kind = env.observe(), action[0]
        item = item_of(obs, action)
        events = env.step(action)[2]
        for h, level in env.observe()["levels"].items():
            if kind not in ("play", "discard") and level != obs["levels"][h]:
                up[h] = (up.get(h, (obs["levels"][h],))[0], level)
        if kind == "play_blind":
            boss = f"（{boss_name(obs['blinds'][2])}）" if obs["next_blind"] == "Boss" else ""
            row = [f"{obs['ante']} {SLOT[obs['next_blind']]}{boss}", f"{events[0][2]:,.0f}", [], 0, 0, shopping()]
            out.append(row)
        elif kind in ("play", "discard"):
            row[3] += kind == "discard"
            for e in events:
                if e[0] == "hand_scored":
                    row[2].append(f"{HAND[e[1]]} {e[4]:,.0f}")
                    row[4] += e[4]
        elif kind == "reroll":
            did["刷新"] += 1
        elif isinstance(item, tuple):
            did["加入" + full_card(item)] += 1
        elif item in TAROT_NAME | GHOST_NAME and kind != "buy_card":
            what = {"sell": "卖掉", "use": "", "buy_and_use": "", "pick": ""}[kind] + (TAROT_NAME | GHOST_NAME)[item].split("（")[0]
            if obs["phase"] == "hand":
                row[2].append(f"用{what}")
            else:
                did[what] += 1
    return [[name, target, "，".join(hands), used, f"{total:,.0f}", bought] for name, target, hands, used, total, bought in out]


def reached(n, least=20):
    """有足够多局走到的底注。"""
    return [a for a in ANTES if n[a, "start"] >= least]


def overview(n, total):
    """每个底注：几局进来、各盲过了多少、打法、牌组、花钱。"""
    antes = reached(n)
    each = lambda f, form="{:.1f}": [form.format(f(a)) for a in antes]
    per = lambda key, over="start": lambda a: n[(a, *(key if isinstance(key, tuple) else (key,)))] / max(n[a, over], 1)
    plays = lambda a: max(sum(n[a, s, "play"] for s in SLOTS), 1)
    rate = lambda s: lambda a: n[a, s, "won"] / max(n[a, s, "games"], 1)
    big = [h for h in HANDS if sum(n[a, "hand", h] for a in antes) > 0.01 * sum(plays(a) for a in antes)]
    marks = [m for m in (*MARK_NAME, *TRIM) if any(n[a, "deck", m] for a in antes)]
    kept = lambda a: sum(n[a, s, "blue made"] for s in SLOTS) / max(sum(n[a, s, "won"] for s in SLOTS), 1)
    lost = lambda a: 1 - sum(n[a, s, "blue made"] for s in SLOTS) / max(sum(n[a, s, "blue held"] for s in SLOTS), 1)
    return table(["", *(f"第 {a} 底注" for a in antes)], [
        ["进来几局", *each(lambda a: n[a, "start"], "{:,}")],
        ["打过 Boss 的占全部开局", *each(lambda a: n[a, "Boss", "won"] / total, "{:.1%}")],
        ["小盲 / 大盲 / Boss 通过率", *(" / ".join(f"{rate(s)(a):.0%}" for s in SLOTS) for a in antes)],
        ["出牌次数，小盲 / 大盲 / Boss", *(" / ".join(f"{n[a, s, 'play'] / max(n[a, s, 'games'], 1):.1f}" for s in SLOTS) for a in antes)],
        ["弃牌次数，小盲 / 大盲 / Boss", *(" / ".join(f"{n[a, s, 'discard'] / max(n[a, s, 'games'], 1):.1f}" for s in SLOTS) for a in antes)],
        ["Boss 战最高一手占目标分", *each(lambda a: n[a, "Boss", "best"] / max(n[a, "Boss", "games"], 1), "{:.0%}")],
        *([f"打出{HAND[h]}的比例", *each(lambda a, h=h: n[a, "hand", h] / plays(a), "{:.0%}")] for h in sorted(big, key=lambda h: H[h])),
        ["开打时最高的牌型等级", *each(per("top level"))],
        ["开打时同花等级", *each(per(("level", "Flush")))],
        ["牌组张数", *each(per("size"))],
        ["最多的花色占牌组", *each(per("suit"), "{:.0%}")],
        *([f"牌组里的{MARK_NAME.get(m) or TRIM[m] + '牌'}", *each(per(("deck", m)), "{:.2f}")] for m in marks),
        ["叠了两种以上强化的牌", *each(per("stacked"), "{:.2f}")],
        *([["每个打过的盲注，蓝封给几张星球", *each(kept, "{:.2f}")], ["留住了蓝封，槽位却满了", *(f"{max(lost(a), 0):.0%}" if any(n[a, s, "blue held"] for s in SLOTS) else "" for a in antes)]] if any(map(kept, antes)) else []),
        ["每次出牌打出的玻璃牌", *each(lambda a: n[a, "out", "m_glass"] / plays(a), "{:.2f}")],
        ["手里的玻璃牌打出去的比例", *each(lambda a: n[a, "out", "m_glass"] / max(n[a, "in hand", "m_glass"], 1), "{:.0%}")],
        ["手里的钢铁牌留着的比例", *each(lambda a: 1 - n[a, "out", "m_steel"] / max(n[a, "in hand", "m_steel"], 1), "{:.0%}")],
    ])  # fmt: skip


def fights(n):
    """小盲、大盲、Boss 分别打什么牌：各种牌型占这个盲注里出牌的比例，和出牌、弃牌次数。"""
    antes = reached(n)
    big = [h for h in HANDS if any(n[a, s, "hand", h] > 0.03 * n[a, s, "play"] for a in antes for s in SLOTS)]
    rows = []
    for s in SLOTS:
        per = lambda what: [f"{n[a, s, what] / max(n[a, s, 'games'], 1):.1f}" for a in antes]
        rows += [[f"{SLOT[s]}：出牌几次", *per("play")], [f"{SLOT[s]}：弃牌几次", *per("discard")]]
        rows += [[f"{SLOT[s]}：打{HAND[h]}", *(f"{n[a, s, 'hand', h] / max(n[a, s, 'play'], 1):.0%}" for a in antes)] for h in sorted(big, key=lambda h: H[h])]
    return table(["", *(f"第 {a} 底注" for a in antes)], rows)


def ledger(n):
    """每个底注的账，每家店平均。"""
    antes = [a for a in reached(n) if n[a, "visits"]]
    row = lambda name, *key: [name, *(f"{n[(a, *key)] / n[a, 'visits']:.1f}" for a in antes)]
    buy = lambda k: "刷新" if k == "reroll" else GOODS[k]
    return table(["每家店平均，元", *(f"第 {a} 底注" for a in antes)], [
        ["几家店", *(f"{n[a, 'visits']:,}" for a in antes)],
        *(row(f"收入：{name}", "income", k) for k, name in INCOME.items()),
        row("进店时的钱", "enter"),
        *(row(f"花在{buy(k)}", "paid", k) for k in SHOP if any(n[a, "paid", k] for a in antes)),
        row("离店时的钱", "leave"),
    ])  # fmt: skip


SORTS = {"main": "主牌型的星球", "other": "别的星球", "tarot": "塔罗牌", "celestial": "天体包", "arcana": "塔罗包", "standard": "标准包", "spectral": "幻灵包"}


def supply(n):
    """货源：每家店平均出现几样、买了几样。刷新出来的也算。"""
    antes = [a for a in reached(n) if n[a, "visits"]]
    each = lambda what, k: [f"{n[a, what, k] / n[a, 'visits']:.2f}" for a in antes]
    rows = [[f"{name}{verb}", *each(what, k)] for k, name in SORTS.items() for verb, what in (("出现", "offer"), ("买了", "take")) if any(n[a, what, k] for a in antes)]
    opened = lambda a: n[a, "drawn", "main"] + n[a, "drawn", "other"]
    return table(["每家店平均几样", *(f"第 {a} 底注" for a in antes)], [["刷新几次", *(f"{n[a, 'buy', 'reroll'] / n[a, 'visits']:.2f}" for a in antes)], *rows, ["天体包里拿到主牌型的比例", *(f"{n[a, 'drawn', 'main'] / max(opened(a), 1):.0%}" for a in antes)]])


def added(n):
    """标准包里拿了什么牌，每家店平均几张；整包都不要的占开了的几成。一张牌可以同时有强化、版本、蜡封，所以各行加起来会超过总数。"""
    antes = [a for a in reached(n) if n[a, "visits"]]
    names = MARK_NAME | {k: v + "牌" for k, v in TRIM.items()}
    each = lambda *key: [f"{n[(a, *key)] / n[a, 'visits']:.2f}" for a in antes]
    skipped = [f"{n[a, 'passed'] / max(n[a, 'take', 'standard'], 1):.0%}" for a in antes]
    return table(["每家店平均加入几张", *(f"第 {a} 底注" for a in antes)], [["总共", *each("added")], *([name, *each("added", k)] for k, name in names.items() if any(n[a, "added", k] for a in antes)), ["开了包却有没要的", *skipped]])


def ghosts(n):
    """每种幻灵牌：平均每局在拆开的包里见到几次，见到时拿下的比例。包里只能选 1 到 2 张，所以不会都拿。"""
    total = lambda what, k: sum(n[a, "ghost", what, k] for a in ANTES)
    games, order = n[1, "start"], sorted(GHOST_NAME, key=lambda k: -total("got", k) / max(total("seen", k), 1))
    return table(["幻灵牌", "每局见到几次", "拿下的比例"], [[GHOST_NAME[k], f"{total('seen', k) / games:.2f}", f"{total('got', k) / total('seen', k):.0%}"] for k in order if total("seen", k)])


def copies(n):
    """死神、神秘生物都抄了什么牌：平均每局用几次，抄的牌里有多少带这种强化、版本、蜡封。一张牌可以同时算进几列。"""
    total = lambda *key: sum(n[(a, "copy", *key)] for a in ANTES)
    kinds = [k for k in ("c_death", "c_cryptid") if total(k)]
    marks = [m for m in (*MARK_NAME, *TRIM) if any(total(k, m) for k in kinds)]
    name = lambda m: MARK_NAME.get(m) or TRIM[m] + "牌"
    return table(["抄的是什么牌", "每局用几次", "叠了两种以上强化的", "普通牌", *map(name, marks)], [[(TAROT_NAME | GHOST_NAME)[k].split("（")[0], f"{total(k) / n[1, 'start']:.2f}", *(f"{total(k, m) / total(k):.0%}" for m in ("star", "plain", *marks))] for k in kinds])


def layers(n):
    """手里正好有带版本或蜡封、还没强化过的牌时，塔罗牌的强化有没有贴到它身上。只有真的有得选才算。"""
    total = lambda t, what: sum(n[a, "onto", t, what] for a in ANTES)
    kinds = sorted((t for t in TAROTS if total(t, "times")), key=lambda t: -total(t, "times"))
    return table(["强化贴在哪", "每局几次", "贴在已经有版本或蜡封的牌上", "随便选会有"], [[TAROT_NAME[t], f"{total(t, 'times') / n[1, 'start']:.2f}", f"{total(t, 'hit') / total(t, 'times'):.0%}", f"{total(t, 'luck') / total(t, 'times'):.0%}"] for t in kinds])


RAISED = {"shelf": "货架上的星球牌", "pack": "天体包", "blue": "蓝封", "tarot": "女祭司、愚者"}


def raised(n):
    """升级从哪来：平均每个底注升几级。"""
    antes = reached(n)
    return table(["每局平均升几级", *(f"第 {a} 底注" for a in antes)], [[name, *(f"{n[a, 'raised', k] / n[a, 'start']:.2f}" for a in antes)] for k, name in RAISED.items()])


def tarots(n):
    """每种塔罗牌：平均每局出现几次（货架上和塔罗包里），出现时拿下的比例，每个底注用掉几张（买下即用、包里拿、商店里用、战斗中用都算）。按用掉的总数从多到少。"""
    antes = reached(n)
    used = lambda a, t: sum(n[a, "used", t, where] for where in ("hand", "shop", "pack"))
    order = sorted((t for t in TAROTS if sum(used(a, t) for a in antes)), key=lambda t: -sum(used(a, t) for a in antes))
    total = lambda what, t: sum(n[a, what, t] for a in ANTES)
    rows = [[TAROT_NAME[t], f"{total('seen', t) / n[1, 'start']:.2f}", f"{total('got', t) / max(total('seen', t), 1):.0%}", *(f"{used(a, t) / n[a, 'start']:.2f}" for a in antes), f"{sum(n[a, 'used', t, 'hand'] for a in antes) / sum(used(a, t) for a in antes):.0%}"] for t in order]
    return table(["塔罗牌", "每局出现几次", "拿下的比例", *(f"第 {a} 底注" for a in antes), "其中在战斗中用"], rows)


def bosses(n, least=20, counts=True):
    """每种 Boss 在各个底注的通过率，不到 least 场的格子空着。counts：括号里写上场数。"""
    antes = [a for a in reached(n, least) if any(n[a, "boss", b, "games"] >= least for b in BOSS)]

    def cell(a, b):
        won, games = n[a, "boss", b, "won"], n[a, "boss", b, "games"]
        return "" if games < least else f"{won / games:.0%}" + (f"（{games}）" if counts else "")

    order = sorted((b for b in BOSS if any(cell(a, b) for a in antes)), key=lambda b: -sum(n[a, "boss", b, "games"] for a in antes))
    return table(["Boss（限制）", *(f"第 {a} 底注" for a in antes)], [[full_name(b), *(cell(a, b) for a in antes)] for b in order])


def homes(n, ante, groups):
    """这个底注开打时家底不同的局，各有多少打过了这个底注。groups: {名字: 判断 (最高牌型等级, 玻璃牌张数, 钢铁牌张数) 的函数}。返回 {名字: (打过, 局数)}。"""
    all_of = lambda inside, what: sum(v for k, v in n.items() if k[:2] == (ante, "home") and k[3] == what and inside(*k[2]))
    return {name: (all_of(inside, "won"), all_of(inside, "games")) for name, inside in groups.items()}


LEVELS = {"1 到 4 级": lambda top, *_: top < 5, "5 到 7 级": lambda top, *_: 5 <= top < 8, "8 到 11 级": lambda top, *_: 8 <= top < 12, "12 级以上": lambda top, *_: top >= 12}
FORGED = {"没有": lambda _, g, s: g + s == 0, "1 张": lambda _, g, s: g + s == 1, "2 张以上": lambda _, g, s: g + s >= 2}


def equal_levels(n, ante):
    """等级相同的局里，多一张玻璃牌、钢铁牌对打过这个底注的帮助，相当于多升几级：[(几级, 95% 区间的一半), …]。

    对“打过没打过”做逻辑回归，自变量是开打时最高的牌型等级、玻璃牌张数、钢铁牌张数。只控制了等级，别的差别（比如钱）没有控制，所以只是参考。
    """
    rows = [(k[2], v, n[(*k[:3], "won")]) for k, v in n.items() if k[:2] == (ante, "home") and k[3] == "games"]
    x, games, won = (np.array(c, float) for c in zip(*(((1, *home), v, w) for home, v, w in rows)))
    beta = np.zeros(4)
    for _ in range(30):
        p = 1 / (1 + np.exp(-x @ beta))
        curve = x.T @ (x * (games * p * (1 - p))[:, None])
        beta += np.linalg.solve(curve, x.T @ (won - games * p))
    spread = np.linalg.inv(curve)
    out = []
    for j in (2, 3):  # 两个系数之比的误差，用一阶近似
        slope = np.zeros(4)
        slope[j], slope[1] = 1 / beta[1], -beta[j] / beta[1] ** 2
        out.append((beta[j] / beta[1], 1.96 * (slope @ spread @ slope) ** 0.5))
    return out


def wealth(n, least=20):
    """开打时的家底和打过这个底注的比例。只是把两类局放在一起比，不能当成因果。"""
    antes = [a for a in reached(n) if a > 1]
    write = lambda won, games: f"{won / games:.0%}（{games:,}）" if games >= least else ""
    rows = [[f"{head}{name}", *(write(*homes(n, a, {name: f})[name]) for a in antes)] for head, group in (("最高的牌型 ", LEVELS), ("玻璃牌和钢铁牌：", FORGED)) for name, f in group.items()]
    return table(["开打这个底注时", *(f"第 {a} 底注" for a in antes)], rows)


GROUPS = {"没有蓝封": lambda blue, _: blue == 0, "1 张蓝封": lambda blue, _: blue == 1, "2 张以上蓝封": lambda blue, _: blue >= 2,
          "没有强牌": lambda _, star: star == 0, "1 张强牌": lambda _, star: star == 1, "2 张以上强牌": lambda _, star: star >= 2}  # fmt: skip


def fate(n, ante, group):
    """这个底注开打时牌组属于这一类（见 GROUPS）的局：(几局, 最后平均过几个底注, 通关的比例)。"""
    games, antes, clear = (sum(v for k, v in n.items() if k[:2] == (ante, "built") and GROUPS[group](*k[2:4]) and k[4] == what) for what in ("games", "antes", "clear"))
    return games, antes / max(games, 1), clear / max(games, 1)


def fortunes(n, antes=(3, 5), least=50):
    """开打时牌组里有没有蓝封、强牌（叠了两种以上强化），和最后打到哪里。拿得到这些牌的局往往也更有钱，所以不能当成因果。"""
    antes = [a for a in antes if n[a, "start"] >= least]
    write = lambda games, mean, clear: [f"{games:,}", f"{mean:.2f}", f"{clear:.1%}"] if games >= least else [f"{games:,}", "", ""]
    return table(["开打时牌组里", *(x for a in antes for x in (f"第 {a} 底注，几局", "平均过几个", "通关"))], [[g, *(x for a in antes for x in write(*fate(n, a, g)))] for g in GROUPS])


def main():
    from .tarot_evidence import block

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=2048)
    args = parser.parse_args()
    roots = block(args.run, args.games)
    logs, stage = play(roots, policy(args.run), None, "ante8", shop=store(args.run), stock=goods(args.run))
    n, again = journey(roots, logs)
    assert (stage == again).all()
    print("\n\n".join("\n".join(x) for x in (overview(n, len(roots)), fights(n), ledger(n), supply(n), added(n), ghosts(n), copies(n), layers(n), raised(n), wealth(n), fortunes(n), tarots(n), bosses(n))))


if __name__ == "__main__":
    main()
