"""统计报告用的细账，全部从动作记录逐步重放得到：钱从哪来、花到哪去，网络爱买什么，Boss 的限制触发了几次。

    python -m training.studies.study J-Ws7warm50ks14long-s24-practice   # 打 4,096 个新局再逐步重放，约 40 秒
    python -m training.studies.study A2-Ws7warm50k-s14-long             # 第二底注的旧策略，按价值买星球
"""

import argparse
from collections import Counter

import numpy as np
from balatro_rl import Env

from ..encoding import table as original
from ..replay import HAND, SLOT, TO, boss_name, bought, item_of, play, policy, store
from ..runner import PLANET_HAND, by_value, entry_name
from ..splits import DEV
from ..text import table

BLINDS = {b["key"]: b for b in original("blinds")}
NEXT = dict(zip(SLOT, [*list(SLOT)[1:], None]))  # 打过这个盲注后的商店叫“去哪个盲注前”
GOODS = {"planet": "星球牌", "celestial": "天体包", "tarot": "塔罗牌", "arcana": "塔罗包", "standard": "标准包", "spectral": "幻灵包", "voucher": "优惠券"}
BOSS = {
    "bl_hook": "每出一手随机弃掉 2 张手牌", "bl_house": "首手全是暗牌", "bl_wall": "目标分翻倍", "bl_wheel": "每张牌有 1/7 是暗牌", "bl_arm": "打出的牌型先降一级",
    "bl_club": "梅花失效", "bl_fish": "每出一手后补的牌是暗牌", "bl_psychic": "必须出满 5 张", "bl_goad": "黑桃失效", "bl_water": "没有弃牌", "bl_window": "方片失效",
    "bl_manacle": "手牌上限少 1 张", "bl_mouth": "只能打同一种牌型", "bl_pillar": "本底注打过的牌失效", "bl_needle": "只有 1 次出牌", "bl_head": "红桃失效",
    "bl_flint": "基础筹码和倍率减半", "bl_mark": "人头牌是暗牌",
    # 第 3 底注以后才出现的
    "bl_eye": "每种牌型只能打一次", "bl_tooth": "每打出一张牌扣 1 元", "bl_plant": "人头牌失效", "bl_serpent": "出牌或弃牌后固定补 3 张", "bl_ox": "打出最常用的牌型，钱就清零",
    "bl_final_vessel": "目标分是别的 Boss 的 3 倍", "bl_final_bell": "每次强制选中 1 张牌",
}  # fmt: skip
full_name = lambda b: f"{boss_name(b)}（{BOSS[b]}）"  # 燧石（基础筹码和倍率减半）


def shelf(obs):
    """这家店里现在摆着的每样东西：(类别, 牌型或 None, 价格)。"""
    for item, cost in obs["shop"]:
        if item in PLANET_HAND:
            yield "planet", PLANET_HAND[item], cost
        elif isinstance(item, str):
            yield "tarot", None, cost
    for pack, cost in obs["shop_packs"]:
        yield pack.split("_")[1], None, cost
    for _, cost in obs["shop_vouchers"]:
        yield "voucher", None, cost


def study(roots, logs):
    """返回 Counter，键是（位置，名目，…）。商店的位置是下一个盲注，Boss 战的位置是 (底注, Boss, 是否打过)。"""
    n = Counter()
    for root, log in zip(roots, logs):
        env, looked, visit, fight = Env(root), None, None, None
        for action in log:
            obs, kind = env.observe(), action[0]
            place, money = entry_name(obs), obs["dollars"]
            if kind == "play_blind":
                earned = 0
                fight = Counter() if obs["next_blind"] == "Boss" else None
            elif obs["phase"] in ("shop", "planet_pack", "tarot_pack"):
                if visit is None:
                    visit = Counter()
                    n[place, "visit"] += 1
                    n[place, "enter"] += money
                if obs["phase"] == "shop" and looked != visit["reroll"]:  # 刚进店，或刚刷新过：记下新摆出来的东西
                    for what, hand, cost in shelf(obs):
                        if visit["reroll"] == 0 or what in ("planet", "tarot"):  # 刷新不换卡包和优惠券
                            n[place, "seen", what, hand] += 1
                            n[place, "offer", what, hand] += cost <= money
                    looked = visit["reroll"]
                if kind == "leave_shop":
                    n[place, "leave"] += money
                    n[place, "left", min(money // 5, 5)] += 1
                    n[place, "nothing"] += not visit
                    n[place, "rerolled"] += visit["reroll"] > 0
                    n[place, "could reroll"] += money >= obs["reroll_cost"] + 3  # 刷新后还买得起一张星球
                    for what in {what for what, _, cost in shelf(obs) if cost <= money}:
                        n[place, "missed", what] += 1  # 离店时还买得起
                    visit = looked = None
                elif kind == "reroll":
                    n[place, "reroll"] += 1
                    n[place, "spent", "reroll"] += obs["reroll_cost"]
                    visit["reroll"] += 1
                elif kind == "pick" and obs["phase"] == "planet_pack":
                    for item in obs["pack"]:
                        n[place, "pack seen", PLANET_HAND.get(item, item)] += 1
                    n[place, "pack pick", PLANET_HAND.get(bought(obs, action), "c_black_hole")] += 1
                elif kind in ("buy_and_use", "buy_card", "open_pack"):
                    item, zone = item_of(obs, action), "shop_packs" if kind == "open_pack" else "shop"
                    what = item.split("_")[1] if kind == "open_pack" else "planet" if item in PLANET_HAND else "tarot"
                    n[place, "buy", what, PLANET_HAND.get(item)] += 1
                    n[place, "spent", what] += obs[zone][action[1]][1]
                    visit["buy"] += 1
            events = env.step(action)[2]
            if kind not in ("play", "discard"):
                if kind in ("use", "sell", "pick", "buy_and_use"):  # 隐者翻倍的钱、卖掉塔罗牌的钱。货架上买下当场用掉的隐者也算
                    n[place, "extra"] += env.observe()["dollars"] - money + (obs["shop"][action[1]][1] if kind == "buy_and_use" else 0)
                continue
            income = sum(e[2] for e in events if e[0] == "blind_defeated")
            from_cards = env.observe()["dollars"] - money - income  # 幸运牌、黄金牌给的钱
            earned += from_cards
            over = None
            for e in events:
                if e[0] == "blind_defeated":
                    over, base, spare = True, BLINDS[e[1]]["dollars"], obs["hands_left"] - 1
                    interest = e[2] - base - spare
                    assert interest == min(max(money + from_cards, 0) // 5, 5), (root, obs["blinds"], money, e)  # 账要对得上
                    for name, x in (("base", base), ("spare", spare), ("interest", interest), ("cards", earned)):
                        n[NEXT[place], name] += x
                elif e[0] == "lost":
                    over = False
            if fight is not None:
                used = [c for i, c in enumerate(obs["hand"]) if action[1] >> i & 1]
                fight[kind] += 1
                fight["dark", kind] += used.count(None)
                fight["dead", kind] += sum(c is not None and c[6] for c in used)
                for e in events:
                    if e[0] == "hand_scored":
                        fight["zero"] += e[4] == 0
                        fight["score"] += e[4]
                        fight["hand", e[1]] += 1
                    fight["arm"] += e[0] == "level_changed"
                    fight["hook"] += e[1] if e[0] == "hook_discarded" else 0
                if over is not None:
                    where = (obs["ante"], obs["blinds"][2], over)
                    n[where, "fights"] += 1
                    n[where, "reach"] += min(fight["score"] / obs["target"], 1)
                    n[where, "level"] += obs["levels"]["Flush"] + fight["arm"] * (obs["blinds"][2] == "bl_arm")
                    for k, v in fight.items():
                        n[(where, *k) if isinstance(k, tuple) else (where, k)] += v
                    fight = None
    return n


def money(n):
    """每家店的账。"""
    places = [p for p in SLOT if n[p, "visit"]]
    per = lambda p, *k: n[(p, *k)] / n[p, "visit"]
    earned, tarot = lambda p: sum(per(p, k) for k in ("base", "spare", "interest", "cards")), any(n[p, "buy", k, None] for p in places for k in ("tarot", "arcana"))
    rows = [
        ["进店次数", *(f"{n[p, 'visit']:,}" for p in places)],
        ["刚打完的盲注带来的收入", *(f"{earned(p):.1f}" for p in places)],
        ["　其中：盲注奖励", *(f"{per(p, 'base'):.1f}" for p in places)],
        ["　其中：剩余出牌次数（每次 1 元）", *(f"{per(p, 'spare'):.1f}" for p in places)],
        ["　其中：利息（每 5 元得 1 元，最多 5 元）", *(f"{per(p, 'interest'):.1f}" for p in places)],
        *([["　其中：幸运牌、黄金牌给的钱", *(f"{per(p, 'cards'):.1f}" for p in places)]] if tarot else []),
        ["进店时的钱", *(f"{per(p, 'enter'):.1f}" for p in places)],
        ["花在明牌星球", *(f"{per(p, 'spent', 'planet'):.1f}" for p in places)],
        ["花在天体包", *(f"{per(p, 'spent', 'celestial'):.1f}" for p in places)],
        *([[f"花在{GOODS[k]}", *(f"{per(p, 'spent', k):.1f}" for p in places)] for k in ("tarot", "arcana")] if tarot else []),
        ["花在刷新", *(f"{per(p, 'spent', 'reroll'):.1f}" for p in places)],
        *([["隐者翻倍、卖牌得到的钱", *(f"{per(p, 'extra'):.1f}" for p in places)]] if tarot else []),
        ["离店时的钱", *(f"{per(p, 'leave'):.1f}" for p in places)],
        ["什么都没买的店", *(f"{per(p, 'nothing'):.0%}" for p in places)],
        ["刷新过的店", *(f"{per(p, 'rerolled'):.0%}" for p in places)],
        ["每店刷新几次", *(f"{per(p, 'reroll'):.2f}" for p in places)],
        ["离店时还够刷新一次再买一张星球", *(f"{per(p, 'could reroll'):.0%}" for p in places)],
        *([f"离店时还买得起{name}", *(f"{per(p, 'missed', k):.0%}" for p in places)] for k, name in GOODS.items()),
    ]
    return table(["", *(TO[p] for p in places)], rows)


def habits(n):
    """看见并且买得起时，买下的比例，合计后面的括号是见过多少次。网络没被告知哪种值钱，这张表就是它自己学到的偏好。

    没有黑洞：这个挑战里它不会出现（docs/MECHANICS.md 第 1 条）。
    """
    places = [p for p in SLOT if n[p, "visit"]]
    total = lambda *k: sum(n[(p, *k)] for p in places)
    share, rate = (lambda a, b: f"{a / b:.0%}" if b else ""), (lambda a, b: f"{a / b:.0%}（{b:,}）" if b else "")
    rows = [
        [HAND[h] + "星球", *(share(n[p, "buy", "planet", h], n[p, "offer", "planet", h]) for p in places), rate(total("buy", "planet", h), total("offer", "planet", h)), rate(total("pack pick", h), total("pack seen", h))]
        for h in HAND if total("offer", "planet", h) + total("pack seen", h)
    ]  # fmt: skip
    rows.append(["天体包", *(share(n[p, "buy", "celestial", None], n[p, "offer", "celestial", None]) for p in places), rate(total("buy", "celestial", None), total("offer", "celestial", None)), ""])
    return table(["", *(TO[p] for p in places), "五家店合计", "在天体包里拿它"], rows)


def limits(n, ante=2):
    """每种 Boss 的限制在一场战斗里触发几次，按打过和没打过分开。"""
    rows = []
    for b in BOSS:
        won, lost = ((ante, b, x) for x in (True, False))
        k = n[won, "fights"] + n[lost, "fights"]
        if not k:
            continue
        per = lambda *key: " / ".join(f"{n[(w, *key)] / max(n[w, 'fights'], 1):.1f}" for w in (won, lost))
        hits = {
            "bl_hook": ("hook",), "bl_house": ("dark", "play"), "bl_wheel": ("dark", "play"), "bl_fish": ("dark", "play"), "bl_mark": ("dark", "play"),
            "bl_arm": ("arm",), "bl_club": ("dead", "play"), "bl_goad": ("dead", "play"), "bl_window": ("dead", "play"), "bl_head": ("dead", "play"), "bl_pillar": ("dead", "play"),
            "bl_psychic": ("zero",), "bl_mouth": ("zero",),
        }.get(b)  # fmt: skip
        name = {"hook": "被弃掉的牌", "dark": "打出的暗牌", "arm": "掉的等级", "dead": "打出的失效牌", "zero": "得 0 分的出牌"}
        rows.append([
            full_name(b), f"{k:,}", f"{n[won, 'fights'] / k:.0%}", f"{name[hits[0]]} {per(*hits)}" if hits else "一直有效",
            per("play"), per("discard"), f"{n[lost, 'reach'] / max(n[lost, 'fights'], 1):.0%}",
        ])  # fmt: skip
    rows.sort(key=lambda r: float(r[2][:-1]))
    return table(["Boss（限制）", "场数", "通过率", "每场触发（打过 / 没打过）", "出牌次数", "弃牌次数", "没打过时的得分占目标"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=len(DEV))
    args = parser.parse_args()
    shop, roots = store(args.run), DEV[: args.games]
    logs, stage = play(roots, policy(args.run), by_value, "ante2", shop=shop)
    n = study(roots, logs)
    print(f"{args.run}：{len(roots):,} 局，过第一底注 {np.mean(stage >= 3):.1%}，过第二底注 {np.mean(stage == 6):.1%}\n")
    print("\n".join(["### 钱（每店平均，单位元）", "", *money(n), "### 买得起时买下的比例（括号里是次数）", "", *habits(n), "### 第二底注的 Boss", "", *limits(n)]))


if __name__ == "__main__":
    main()
