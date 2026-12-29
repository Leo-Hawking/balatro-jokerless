"""量东西值多少：出牌策略不变，只改开局或商店规则，看过第二底注 Boss 的比例（P2）变多少。

    python -m training.studies.probe goods A2-Ws7warm50k-s14-long    # 开局送一份某样东西，18 组，约 5 分钟
    python -m training.studies.probe vouchers T-J31-s41-main         # 开局送一张优惠券，12 组
    python -m training.studies.probe shop A2-Ws7warm50k-s14-long     # 换商店规则，6 组，约 2 分钟
    python -m training.studies.probe planets J-Ws2s11long-s21-practice   # 9 种星球各送一级，看哪种牌型最值得升，约 2 分钟
    python -m training.studies.probe duel J-Ws2s11long-s21-practice      # 天体包里同花、顺子星球都有时，拿哪张更好，约 1 分钟
    python -m training.studies.probe goods chase --games 1024        # 局数少就快，误差也大

同一批开局成对比较，第一行是对照。± 是 95% 区间的一半。联合训练的策略（J-、T-）用它自己的商店网络，其余按价值买星球。
"""

import argparse

import numpy as np
from balatro_rl import HANDS, Env

from ..decks import PLAIN
from ..replay import HAND, TO, policy, store
from ..runner import PLANET_HAND, Game, b0, b1, by_value, entry_name, play_all
from ..splits import PROBE, dev_branch


def changed(cards, enhancement=None, edition=None, suit=None):
    """把标准牌组里指定的几张改掉。"""
    return {"deck": [(suit or s, r, enhancement, edition, None) if (s, r) in cards else (s, r, None, None, None) for s, r, *_ in PLAIN]}


HIGH = [("Spades", 14), ("Spades", 13)]
GOODS = {
    "什么都不送": None,
    "星球：同花升一级": {"levels": {"Flush": 2}},
    "星球：对子升一级": {"levels": {"Pair": 2}},
    "幻灵：所有牌型各升一级": {"levels": {h: 2 for h in HANDS}},
    "多 3 元": {"dollars": 7},
    "多 6 元": {"dollars": 10},
    "塔罗：2 张加倍率": changed(HIGH, "m_mult"),
    "塔罗：2 张加筹码": changed(HIGH, "m_bonus"),
    "塔罗：2 张幸运": changed(HIGH, "m_lucky"),
    "塔罗：1 张玻璃": changed(HIGH[:1], "m_glass"),
    "塔罗：1 张钢铁": changed([("Diamonds", 2)], "m_steel"),
    "塔罗：1 张万能": changed([("Diamonds", 14)], "m_wild"),
    "塔罗：3 张方片换成黑桃": changed([("Diamonds", r) for r in (12, 13, 14)], suit="Spades"),
    "塔罗：删掉 2 张小牌": {"deck": [c for c in PLAIN if c[:2] not in (("Diamonds", 2), ("Diamonds", 3))]},
    "标准包：多一张普通 A": {"deck": [*PLAIN, ("Spades", 14, None, None, None)]},
    "标准包：多一张红封玻璃 A": {"deck": [*PLAIN, ("Spades", 14, "m_glass", None, "Red")]},
    "幻灵：1 张多彩": changed(HIGH[:1], edition="polychrome"),
    "幻灵：8 张方片换成黑桃": changed([("Diamonds", r) for r in range(7, 15)], suit="Spades"),
}

VOUCHERS = {"什么都不送": None} | {  # 不含两张改变任务本身的：多 1 张手牌（出牌网络只看 8 张）、底注减 1
    f"优惠券：{name}": {"vouchers": [key]}
    for name, key in {
        "每盲注多 1 次出牌": "v_grabber", "每盲注多 1 次弃牌": "v_wasteful", "商店多 1 格": "v_overstock_norm", "商店打 75 折": "v_clearance_sale", "刷新便宜 2 元": "v_reroll_surplus",
        "多 1 个空位": "v_crystal_ball", "天体包必有最常打牌型的星球": "v_telescope", "塔罗牌更常见": "v_tarot_merchant", "星球牌更常见": "v_planet_merchant", "利息上限 10 元": "v_seed_money", "货架上有游戏牌": "v_magic_trick",
    }.items()
}  # fmt: skip


def reroll(keep, limit=99):
    """按价值买完以后，钱够“刷新 + 一张星球 + 留下 keep 元”就刷新货架，每店至多 limit 次（每刷一次贵 1 元）。"""

    def build(obs, env):
        actions = by_value(obs, env)
        afford = obs["dollars"] >= obs["reroll_cost"] + 3 + keep and obs["reroll_cost"] < 5 + limit
        return [("reroll",)] if actions == [("leave_shop",)] and afford and ("reroll",) in env.legal_actions() else actions

    return build


PLANETS = {"什么都不送": None} | {f"{HAND[h]}升一级": {"levels": {h: 2}} for h in ("Flush", "Straight", "Pair", "Two Pair", "Three of a Kind", "Full House", "High Card", "Four of a Kind", "Straight Flush")}


def ranked(order, first, keep=None):
    """按给定的牌型排序买：前 first 名的明牌最先买，再开天体包，再买前五名的其他明牌。给了 keep 就留下 keep 元，其余拿去刷新。"""
    order = ("c_black_hole", *order)
    rank = lambda item: order.index(h) if (h := PLANET_HAND.get(item, item)) in order else 99

    def build(obs, env):
        if obs["phase"] == "planet_pack":
            return [("pick", min(range(len(obs["pack"])), key=lambda i: rank(obs["pack"][i])), None)]
        legal = env.legal_actions()
        planets = sorted((rank(item), i) for i, (item, _) in enumerate(obs["shop"]) if ("buy_and_use", i) in legal and rank(item) <= 5)
        packs = [("open_pack", i) for i, (pack, _) in enumerate(obs["shop_packs"]) if "celestial" in pack and ("open_pack", i) in legal]
        if packs and not (planets and planets[0][0] <= first):
            return packs[:1]
        if planets:
            return [("buy_and_use", planets[0][1])]
        spare = keep is not None and obs["dollars"] >= obs["reroll_cost"] + 3 + keep and ("reroll",) in legal
        return [("reroll",) if spare else ("leave_shop",)]

    return build


_REST = ("Two Pair", "Full House", "Three of a Kind", "High Card")
STRAIGHTS = {  # 商店网络比手写规则好在哪：一次只改一处
    "原来的规则": by_value, "只加刷新（留 5 元）": reroll(5), "只把顺子提到第二": ranked(("Flush", "Straight", "Pair", *_REST), 2),
    "两处都改": ranked(("Flush", "Straight", "Pair", *_REST), 2, 5), "两处都改，顺子排第一": ranked(("Straight", "Flush", "Pair", *_REST), 2, 5),
}  # fmt: skip
SHOPS = {
    "按价值，不刷新": by_value, "按价值，钱够就刷新": reroll(0), "按价值，每店至多刷新 1 次": reroll(0, 1), "按价值，留 5 元再刷新": reroll(5),
    "按价值，留 10 元再刷新": reroll(10), "只买最常打牌型的明牌（B1）": b1, "不买（B0）": b0,
}  # fmt: skip


def measure(roots, choose, start=None, build=by_value, shop=None):
    """返回每局是否过了第一、第二底注的 Boss，n × 2；以及每局平均刷新几次、升级几次。"""
    games, won = [Game(Env(r, start), None if shop else build) for r in roots], np.zeros((len(roots), 2), bool)
    begin = [sum(g.env.observe()["levels"].values()) for g in games]
    for i, before, *_, cleared in play_all(games, choose, "ante2", shop):
        if cleared and before["next_blind"] == "Boss":
            won[i, before["ante"] - 1] = True
    rolls = np.mean([sum(a[0] == "reroll" for a in g.log) for g in games])
    return won, rolls, np.mean([sum(g.env.observe()["levels"].values()) - b for g, b in zip(games, begin)])


def duel(name, roots, cards=("c_jupiter", "c_saturn"), futures=4):
    """天体包（选一张）里两张星球都有时，同一个局面、同一批未来，各拿一次再由这个策略自己打到底。

    返回 局面 × 2 张 × futures 的胜负，每个局面在哪家店，以及策略自己选了哪张（0、1，都没选是 2）。
    """
    choose, net, found = policy(name), store(name), []
    shop = net or (lambda obs, envs: [by_value(o, e)[0] for o, e in zip(obs, envs)])

    def look(obs, envs):
        picks = shop(obs, envs)
        for o, env, a in zip(obs, envs, picks):
            if o["phase"] == "planet_pack" and o["pack_choices"] == 1 and set(cards) <= set(o["pack"]):
                item = o["pack"][a[1]]
                found.append((env.clone(), entry_name(o), cards.index(item) if item in cards else 2))
        return picks

    for _ in play_all([Game(Env(r), None) for r in roots], choose, "ante2", look):
        pass
    games = []
    for i, (env, *_) in enumerate(found):
        for card in cards:
            for f in range(futures):
                e = env.clone()
                e.resample_hidden(dev_branch(i * futures + f))
                game = Game(e, None)
                game.shop(("pick", e.observe()["pack"].index(card), None))
                games.append(game)
    won = np.zeros(len(games), bool)
    for i, before, *_, cleared in play_all(games, choose, "ante2", shop):
        won[i] |= cleared and before["ante"] == 2 and before["next_blind"] == "Boss"
    return won.reshape(len(found), len(cards), futures), np.array([p for _, p, _ in found]), np.array([k for *_, k in found])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("goods", "planets", "vouchers", "shop", "duel"))
    parser.add_argument("run", help="运行名，或规则名 chase")
    parser.add_argument("--games", type=int, default=8192, help=f"局数，至多 {len(PROBE):,}")
    parser.add_argument("--only", nargs="*", default=[""], help="只量名字里有这些字的，对照总是要打")
    args = parser.parse_args()
    choose, shop, roots, base = policy(args.run), store(args.run), PROBE[: args.games], None
    if args.what == "duel":
        won, place, own = duel(args.run, roots)
        for p in (None, *(p for p in TO if p in place)):
            k = place == p if p else np.ones(len(place), bool)
            d = (won[k, 1].mean(1) - won[k, 0].mean(1))
            print(f"{TO[p] if p else '全部':<12} {k.sum():>5} 个局面  自己拿同花 {(own[k] == 0).mean():.0%}、拿顺子 {(own[k] == 1).mean():.0%}  过第二底注：拿同花 {won[k, 0].mean():.1%}，拿顺子 {won[k, 1].mean():.1%}  差 {d.mean():+.1%} ±{1.96 * d.std() / k.sum() ** 0.5:.1%}")
        return
    for name, value in {"goods": GOODS, "planets": PLANETS, "vouchers": VOUCHERS, "shop": SHOPS}[args.what].items():
        if base is not None and not any(word in name for word in args.only):
            continue
        won, rolls, ups = measure(roots, choose, build=value) if args.what == "shop" else measure(roots, choose, value, shop=shop)
        base = won if base is None else base
        d = won[:, 1].astype(float) - base[:, 1]
        print(f"P1 {won[:, 0].mean():6.1%}  P2 {won[:, 1].mean():6.1%}  变化 {d.mean():+6.1%} ±{1.96 * d.std() / len(d) ** 0.5:.1%}  每局刷新 {rolls:.1f} 次、升级 {ups:.1f} 次  {name}", flush=True)


if __name__ == "__main__":
    main()
