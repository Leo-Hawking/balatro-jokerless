"""商店网络（Build）：每次从“买哪张明牌、开哪个卡包、刷新货架、离店……”里选一个；拆包时选拿哪一张。

它只看公开信息：各牌型等级和打过的次数、钱、下一个盲注、本底注的 Boss 和两张跳过标签、货架和价格、槽位里的牌、牌组的构成。
没有告诉它哪种星球、哪张塔罗牌更值钱，也没有存钱或买东西的奖励，全靠最后有没有打过 Boss 自己学。
goods 是商店里开放到哪一类：0 只有星球牌，1 加上塔罗牌，2 再加上标准包（里面是游戏牌），3 再加上幻灵包，
4 再加上优惠券、槽位里的星球牌用掉还是卖掉、重抽 Boss，5 再加上跳过盲注，6 再加上拆塔罗包、幻灵包时用手里的消耗牌。列数少的旧策略补 0 后，原有选项之间的比例不变。
7 是引擎允许的动作全部放开，只有合成一个的网络用，见 unrestricted。
"""

import math
from functools import cache
from typing import NamedTuple

import numpy as np
import torch
from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS
from torch import Tensor, nn

from .encoding import BOSS, BOSS_KINDS, CARDS as LOOKS, CODE, DEVICE, N_DECK, N_PLANS, PAD, PER_SUIT, SLOTS, TAROTS, TICKETS, H, T, decks, encode, table
from .models import Foresight, Mix, View, zoomed
from .plans import built
from .plans import whole as everything
from .runner import FREE, HANDY, PLANET_HAND, VOUCHERS, doors, roomy
from .spectral import CHOSEN, GHOSTS, GROW, RANDOM, SHELF_AT, SPECTRAL, aim_ghosts, dealt, to_try
from .tarot import AIMED, AIMS, EFFECT, USELESS, search

N_SHELF, N_PACKS, N_PICKS = 4, 2, 5
# 商店：即买即用 4 格、卡包 2 格、刷新、离店，然后是买下留着 4 格、用掉槽位里的 2 格、卖掉 2 格，最后是槽位第 3 格的用掉和卖掉、优惠券 2 格。
# 拆包：前 5 格是包里的牌，第 6 格是不要了，“用掉槽位里的”那 3 格也在塔罗包、幻灵包里开放（goods 到 HANDY）。选盲注：前 3 格是打、跳过、重抽 Boss。
# goods 到 FREE 以后，用掉、卖掉槽位里的牌在哪里都行，占的格子不变
BUY_AT, USE_AT, SELL_AT, TICKET_AT = (8, 9, 10, 11), (12, 13, 16), (14, 15, 17), (18, 19)
N_CHOICES = 20
assert BUY_AT[0] == SHELF_AT
KINDS = {"buy_and_use": 0, "open_pack": 1, "reroll": 2, "leave_shop": 3, "pick": 4}
NEW_KINDS = {"buy_card": 0, "use": 1, "sell": 2, "skip_pack": 3}
LAST_KINDS = {"buy_voucher": 0, "play_blind": 1, "skip_blind": 2, "reroll_boss": 3}
TAGS = [t["key"] for t in table("tags")]
# goods 到 FREE 以前不给买的优惠券：空白券没有用；魔术戏法、错觉让货架上出现游戏牌，欧米伽球让塔罗包里出现幻灵牌，天文台要留着星球牌不用，这几样那时还没教网络看
CLOSED = ("v_blank", "v_antimatter", "v_magic_trick", "v_illusion", "v_omen_globe", "v_observatory")
POINTLESS = ("v_blank", "v_antimatter", *USELESS)  # 全部放开以后仍然不给的：买了、用了都没有任何效果。空白、反物质两张优惠券，三张要靠小丑牌的塔罗牌（已经在槽位里的可以卖）
BIGGER = ("v_paint_brush", "v_palette")  # 手牌上限加 1，最多加到网络看得下的张数
PACKS = {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == "Celestial"}  # 几张、选几张
ARCANA = {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == "Arcana"}
STANDARD = {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == "Standard"}
REROLL_BOSS = 10  # 重抽 Boss 的价钱，引擎 game.rs 里的常数
FULL_DECK = N_DECK  # 牌组最多加到几张。The House 开局整手都是暗牌，暗牌也算没见过的牌，所以不能比出牌网络看得下的多
_FLUSH = next(h for h in table("hands") if h["key"] == "Flush")
_PLANETS = list(PLANET_HAND)

OLD_ITEM_F = len(KINDS) + len(HANDS) + 1 + 6
OLD_GLOB_F = 2 * len(HANDS) + 3 + 8 + len(BOSS_KINDS) + 6 + 3
BOSS_COL = 2 * len(HANDS) + 2  # 下一个盲注是 Boss
ANTE_COLS = slice(2 * len(HANDS) + 3, 2 * len(HANDS) + 3 + 8)  # 现在是第几底注
AWAY_COL = OLD_GLOB_F - 5  # 不在店里：在拆包，或者在选盲注
FRESH = OLD_ITEM_F  # 这一列标出加塔罗牌时加的选项
MID_ITEM_F = OLD_ITEM_F + 1 + len(NEW_KINDS) + len(TAROTS) + 5
LATE_ITEM_F = MID_ITEM_F + 2 + 13 + len(ENHANCEMENTS) + len(EDITIONS) + len(SEALS) + 4 + 2 + 4
GHOST_ITEM_F = LATE_ITEM_F + 1 + len(GHOSTS) + 1
ITEM_F = GHOST_ITEM_F + len(LAST_KINDS) + len(TICKETS) + len(TAGS)
LAST = slice(GHOST_ITEM_F, GHOST_ITEM_F + len(LAST_KINDS))  # 加优惠券时加的几种选项
TICKET_COLS = slice(LAST.stop, LAST.stop + len(TICKETS))  # 买的是哪张优惠券
MID_GLOB_F = OLD_GLOB_F + 2 * len(TAROTS) + 1 + len(_PLANETS) + 4 + 13 + len(ENHANCEMENTS) + 1
LATE_GLOB_F = MID_GLOB_F + 1 + len(EDITIONS) + len(SEALS)
GHOST_GLOB_F = LATE_GLOB_F + 4
OWNED_COLS, DOOR_COL = slice(GHOST_GLOB_F, GHOST_GLOB_F + len(TICKETS)), GHOST_GLOB_F + len(TICKETS) + len(TAGS) + 4  # 已经买下的优惠券；在选盲注
PLAN_COLS = slice(GHOST_GLOB_F + len(TICKETS) + len(TAGS) + 8, GHOST_GLOB_F + len(TICKETS) + len(TAGS) + 8 + N_PLANS - 1)  # 指定的是哪种打法，照常打全是 0
OFFER_COLS = slice(PLAN_COLS.stop, PLAN_COLS.stop + 2 * (len(TAGS) + len(HANDS)))  # 本底注小盲、大盲跳过能拿哪张标签，轨道标签给哪种牌型升级
GLOB_F = OFFER_COLS.stop
BLOCKED = -1e9
LATER = "目标稍后再挑"
LOOKED = (*range(N_PICKS), *USE_AT)  # 拆包时要往后看一步的选项占哪几格：前面是包里的牌，后面是手里的
PENDING = [(LATER, 0.0)] * len(LOOKED)


class Visit(NamedTuple):
    """一批商店决策。"""

    glob: Tensor  # n × GLOB_F
    item: Tensor  # n × N_CHOICES × ITEM_F
    valid: Tensor  # n × N_CHOICES
    cards: Tensor  # n × 整副牌，每张牌的编号，花色按张数从多到少重新编号


def choices(obs, env, goods=0, aims=()):
    """allowed 里去掉这次训练不给的东西（见 runner.Stock）。"""
    return barred(unrestricted(obs, env, goods) if goods >= FREE else allowed(obs, env, goods, aims), obs, getattr(goods, "ban", ()))


def barred(slots, obs, ban):
    """选项里去掉 ban 点名的。天体包里全是不给的，也只能拿一张，那就照旧。"""
    left = [None if a and called(a, obs) in ban else a for a in slots] if ban else slots
    return left if any(left) else slots


def called(action, obs):
    """这个选项碰的是哪样东西，写在 Stock 的 ban 里就不给它选：牌、卡包、优惠券是代号，标准包里的游戏牌按蜡封叫（比如 Blue）；
    刷新、跳过盲注这类没有对象的，就是动作自己的名字。用掉、卖掉手里的牌不拦。"""
    zone = {"buy_and_use": "shop", "buy_card": "shop", "open_pack": "shop_packs", "buy_voucher": "shop_vouchers", "pick": "pack"}.get(action[0])
    if not zone:
        return action[0]
    item = obs[zone][action[1]]
    return item if isinstance(item, str) else item[4] if action[0] == "pick" else item[0]


def unrestricted(obs, env, goods):
    """引擎允许的动作全部给出，各占固定的格子（goods 到 FREE）。要选目标的牌，目标由 crew.priced 往后看一步再补上。

    只少两类。没有任何效果的（POINTLESS）。网络看不下的：牌组超过 FULL_DECK 张，手牌上限超过 WIDE 张；
    同时摆着三张以上优惠券时先看前两张，买掉一张就看到下一张（14 万家店里遇到过 2 次）。"""
    slots, size, tickets = [None] * N_CHOICES, sum(len(obs[zone]) for zone in ("hand", "unseen", "discard")), iter(TICKET_AT)
    useful = lambda key: key not in POINTLESS and size + (1 if isinstance(key, tuple) else GROW.get(key, 0)) <= FULL_DECK
    for a in doors(obs, env, goods) if obs["phase"] == "blind_select" else ():
        slots[LAST_KINDS[a[0]] - 1] = a
    seen = set()
    for a in env.legal_actions():
        if a[:2] in seen:  # 同一张牌换个目标，只占一格
            continue
        seen.add(a[:2])
        kind, i = (*a, None)[:2]
        if kind == "sell":
            slots[SELL_AT[i]] = a
        elif kind == "use" and useful(obs["consumables"][i][0]):
            slots[USE_AT[i]] = ("use", i, None)
        elif kind == "pick" and useful(obs["pack"][i]):
            slots[i] = ("pick", i, None)
        elif kind == "skip_pack":
            slots[N_PICKS] = a
        elif kind in ("buy_and_use", "buy_card") and useful(obs["shop"][i][0]):
            slots[i if kind == "buy_and_use" else BUY_AT[i]] = a
        elif kind == "open_pack" and (size < FULL_DECK or obs["shop_packs"][i][0] not in STANDARD):
            slots[N_SHELF + i] = a
        elif kind in ("reroll", "leave_shop"):
            slots[N_SHELF + N_PACKS + (kind == "leave_shop")] = a
        elif kind == "buy_voucher" and (key := obs["shop_vouchers"][i][0]) not in POINTLESS and (key not in BIGGER or roomy(obs, 1)):
            if (at := next(tickets, None)) is not None:
                slots[at] = a
    return slots


def allowed(obs, env, goods=0, aims=()):
    """这一刻允许商店网络选的动作，各占固定的格子，没有的格子是 None。aims 是给包里每张牌挑的目标，从第 N_PICKS 个起是手里的牌，
    次序和 LOOKED 一样。目标写成 LATER 的先占着格子，挑好了再补上（crew.py）。

    只少几类没有意义的：起不了作用的三张塔罗牌不买也不拿；货架上的星球牌不留着；网络还看不懂的优惠券不买（CLOSED）。
    """
    slots, legal = [None] * N_CHOICES, set(env.legal_actions())
    if obs["phase"] == "blind_select":
        for a in doors(obs, env, goods):
            slots[LAST_KINDS[a[0]] - 1] = a
        return slots
    if obs["phase"] == "planet_pack":
        for i in range(len(obs["pack"])):
            slots[i] = ("pick", i, None)
        return slots
    size = sum(len(obs[zone]) for zone in ("hand", "unseen", "discard"))
    if obs["phase"] in ("tarot_pack", "spectral_pack"):
        for i, (key, (aim, _)) in enumerate(zip(obs["pack"], aims)):
            aimed, pick = key in AIMED or key in CHOSEN, ("pick", i, None if aim is LATER else aim)
            if size + GROW.get(key, 0) <= FULL_DECK and (aimed and aim is LATER or (aim is not None if aimed else key in RANDOM or key in T and key not in USELESS) and pick in legal):
                slots[i] = pick
        slots[N_PICKS] = ("skip_pack",)
        for i, ((key, _), at) in enumerate(zip(obs["consumables"] if goods >= HANDY else (), USE_AT)):
            aim = aims[N_PICKS + i][0] if key in AIMED else None
            use = ("use", i, None if aim is LATER else aim)
            if aim is not None if key in AIMED else key not in USELESS and use in legal:
                slots[at] = use
        return slots
    if obs["phase"] == "standard_pack":
        slots[: len(obs["pack"])] = [("pick", i, None) if size < FULL_DECK else None for i in range(len(obs["pack"]))]
        slots[N_PICKS] = ("skip_pack",)
        return slots
    opens = {**PACKS, **(ARCANA if goods else {}), **(STANDARD if goods > 1 and size < FULL_DECK else {}), **(SPECTRAL if goods > 2 else {})}
    for i, (item, _) in enumerate(obs["shop"][:N_SHELF]):
        if item in PLANET_HAND:
            slots[i] = ("buy_and_use", i)
        elif goods and item in T and item not in USELESS:
            slots[i], slots[BUY_AT[i]] = ("buy_and_use", i), ("buy_card", i)  # 要选牌的不能即买即用，下面会筛掉
    for i, (pack, _) in enumerate(obs["shop_packs"][:N_PACKS]):
        slots[N_SHELF + i] = ("open_pack", i) if pack in opens else None
    slots[N_SHELF + N_PACKS : N_SHELF + N_PACKS + 2] = ("reroll",), ("leave_shop",)
    if goods:
        for i, ((key, _), use, sell) in enumerate(zip(obs["consumables"], USE_AT, SELL_AT)):
            slots[use] = ("use", i, None) if key not in USELESS else None
            slots[sell] = ("sell", i)
    if goods >= VOUCHERS:
        for at, i in zip(TICKET_AT, (i for i, (key, _) in enumerate(obs["shop_vouchers"]) if key not in CLOSED and (key not in BIGGER or roomy(obs, 1)))):  # 攒了几个代金券标签时会有三张以上，只看前两张
            slots[at] = ("buy_voucher", i)
    return [a if a in legal else None for a in slots]


@cache
def _one_hot(i, n):
    return tuple(float(i == j) for j in range(n))


def _offers(o):
    """小盲、大盲跳过各能拿哪张标签，已经走过的盲注全写 0。上一个 Boss 打完，标签和 Boss 就定了，所以每个底注的第一家店就看得到。
    轨道标签给哪种牌型升级，引擎要到第一次选盲注时才定，在那之前不写。"""
    open_ = [i >= SLOTS[o["next_blind"]] for i in range(2)]
    tags = [_one_hot(TAGS.index(t) if on else -1, len(TAGS)) for t, on in zip(o["skip_tags"], open_)]
    return *tags[0], *tags[1], *(x for h, t, on in zip(o["orbital"], o["skip_tags"], open_) for x in _one_hot(H[h] if on and h and t == "tag_orbital" else -1, len(HANDS)))


# 每个选项的列：做什么、哪种牌型的星球（最后一项是黑洞）｜ 等级、价格、买完剩的钱、利息档 ｜ 卡包几选几 ｜ 以下是加塔罗牌时加的：新选项、做什么、哪张塔罗牌、是不是塔罗包、改花色 ｜ 那种花色有几张、是不是 Boss 点名的、用了价值涨多少
# ｜ 以下是加标准包时加的：是不是标准包、是不是游戏牌、点数、强化、版本、蜡封 ｜ 它的花色在牌组里排第几多、这种花色有几张、这种点数有几张 ｜ 塔罗牌要改成的花色排第几多
# ｜ 以下是加幻灵包时加的：是不是幻灵包、哪张幻灵牌 ｜ 标准包里的这张牌加进牌组，出牌网络觉得价值涨多少（见 spectral.joined）
# ｜ 以下是加优惠券时加的：买优惠券、打、跳过、重抽 Boss ｜ 哪张优惠券 ｜ 跳过能拿的标签
MONEY = slice(OLD_ITEM_F - 6, OLD_ITEM_F - 2)
SUIT_COLS, GAIN_COL = slice(MID_ITEM_F - 3, MID_ITEM_F - 1), MID_ITEM_F - 1
CARDS = slice(MID_ITEM_F, MID_ITEM_F + 2)  # 标准包，或者里面的一张牌
MATCH_COLS, AIM_COLS, GHOST_COLS, PRICE_COL = slice(LATE_ITEM_F - 10, LATE_ITEM_F - 4), slice(LATE_ITEM_F - 4, LATE_ITEM_F), slice(LATE_ITEM_F, GHOST_ITEM_F - 1), GHOST_ITEM_F - 1


@cache
def _fixed(kind, key):
    """选项里只由“做什么、对象是什么”决定的列，其余先空着。key 是商品、手里的牌、卡包，或者标准包里的一张游戏牌（元组），没有就是 None。"""
    tarot, hand, card = T.get(key, -1), PLANET_HAND.get(key), key if isinstance(key, tuple) else None
    pick, ghost = PACKS.get(key) or ARCANA.get(key) or STANDARD.get(key) or SPECTRAL.get(key) or (0, 0), GHOSTS.index(key) if key in GHOSTS else -1
    _, rank, enhancement, edition, seal = card[:5] if card else (None,) * 5
    which = lambda names, x: _one_hot(names.index(x) if x else -1, len(names))
    return np.array([
        *_one_hot(KINDS.get(kind, -1), len(KINDS)), *_one_hot(H.get(hand, -1), len(HANDS)), float(key in PLANET_HAND and hand is None),
        0, 0, 0, 0, pick[0] / 5, pick[1] / 2,
        float(tarot >= 0 or key in ARCANA or kind in NEW_KINDS or kind in LAST_KINDS or key in STANDARD or card is not None or key in SPECTRAL or ghost >= 0), *_one_hot(NEW_KINDS.get(kind, -1), len(NEW_KINDS)), *_one_hot(tarot, len(TAROTS)),
        float(key in ARCANA), float(tarot >= 0 and EFFECT[key][0] == "suit"), 0, 0, 0,
        float(key in STANDARD), float(card is not None), *_one_hot(rank - 2 if card and enhancement != "m_stone" else -1, 13),
        *which(ENHANCEMENTS, enhancement), *which(EDITIONS, edition), *which(SEALS, seal), *(0,) * 10,
        float(key in SPECTRAL), *_one_hot(ghost, len(GHOSTS)), 0,
        *_one_hot(LAST_KINDS.get(kind, -1), len(LAST_KINDS)), *which(TICKETS, key if kind == "buy_voucher" else None), *which(TAGS, key if kind == "skip_blind" else None),
    ], np.float32)  # fmt: skip


def by_count(suits):
    """每种花色按张数排第几多，一样多的按花色的次序。"""
    return [sum(n > m or (n == m and i < k) for i, n in enumerate(suits)) for k, m in enumerate(suits)]


def outlook(o, suits, ranks, marks, trims, size):
    """一个局面的全局输入，GLOB_F 个数，后面五项是 decks 的一行。合成一个网络时，盲注里也用这一份（onenet.digits），所以两边看到的东西含义完全一样。"""
    money, up = o["dollars"], [level - 1 for level in o["levels"].values()]
    f = up[H["Flush"]]
    flush = (_FLUSH["s_chips"] + _FLUSH["l_chips"] * f + 40) * (_FLUSH["s_mult"] + _FLUSH["l_mult"] * f)  # 一手同花大约多少分
    held, (boss, boss_suit), place = [k for k, _ in o["consumables"]], BOSS[o["blinds"][2]], by_count(suits)
    return [
        *(u / 3 for u in up), *(min(n / 10, 2) for n in o["times_played"].values()),
        *_one_hot(SLOTS[o["next_blind"]], 3), *_one_hot(min(max(o["ante"], 1), 8) - 1, 8), *_one_hot(boss, len(BOSS_KINDS)),
        money / 25, min(max(money, 0) // 5, 5) / 5, money % 5 / 5, o["reroll_cost"] / 10, float(o["phase"] != "shop"), o["pack_choices"] / 2,
        *(math.log1p(t / flush) / 3 for t in o["targets"]),
        # ---- 以下是加塔罗牌时加的列
        *map(held.count, TAROTS), (o["consumable_slots"] - len(held)) / 2, *_one_hot(T.get(o["last_used"], -1), len(TAROTS)),
        *_one_hot(_PLANETS.index(o["last_used"]) if o["last_used"] in PLANET_HAND else -1, len(_PLANETS)),
        *(s / 13 - 1 for s in sorted(suits, reverse=True)), *(r / 4 - 1 for r in ranks), *(m / 4 for m in marks), size / 52 - 1,
        math.log2(o["score_scale"]) / 4,  # 打完整对局时加的：目标分调低了几倍
        *(x / 4 for x in trims),  # 加标准包时加的：各种版本、各种蜡封的张数，Boss 点名的花色排第几多
        *_one_hot(place[boss_suit] if boss_suit >= 0 else -1, 4),
        # ---- 以下是加优惠券时加的列：已经买下的优惠券、手里的标签、每回合的出牌和弃牌次数、手牌上限、道具槽、是不是在选盲注、Boss 重抽过没有、第几底注（象形文字能退到第 0 底注）
        *(float(v in o["vouchers"]) for v in TICKETS), *(sum(k == t for k, _ in o["tags"]) for t in TAGS),
        o["round_hands"] / 4 - 1, o["round_discards"] / 3 - 1, o["hand_size"] / 8 - 1, o["consumable_slots"] / 2 - 1,
        float(o["phase"] == "blind_select"), float(o["boss_rerolled"]), float(o["ante"] < 1), o["ante"] / 8,
        *(x * (1 + built(everything(o), o.get("plan", 0))) for x in _one_hot(o.get("plan", 0), N_PLANS)[1:]),  # 加打法条件时加的：指定的那种写 1 + 现在改到几成
        *_offers(o),  # 原版在店里翻“牌局信息”就能看到这个底注的两张标签，以前只在选盲注时才告诉网络
    ]  # fmt: skip


def tally(obs, slots, aims=None):
    """一批商店局面 → Visit 的四项，numpy 数组。不碰显卡，子进程里也能用。"""
    glob = np.zeros((len(obs), GLOB_F), np.float32)
    item = np.zeros((len(obs), N_CHOICES, ITEM_F), np.float32)
    valid = np.array([[a is not None for a in row] for row in slots], bool).reshape(-1, N_CHOICES)
    cards = np.full((len(obs), N_DECK), PAD, np.int32)
    for j, (o, row, suits, ranks, marks, trims, size) in enumerate(zip(obs, slots, *(x.tolist() for x in decks(obs)))):
        money, up = o["dollars"], [level - 1 for level in o["levels"].values()]
        boss_suit, place = BOSS[o["blinds"][2]][1], by_count(suits)
        whole = [CODE[c] for zone in ("hand", "unseen", "discard") for c in o[zone] if c][:N_DECK]
        cards[j, : len(whole)] = [place[c // PER_SUIT] * PER_SUIT + c % PER_SUIT for c in whole]
        glob[j] = outlook(o, suits, ranks, marks, trims, size)
        for k, a in enumerate(row):
            if a is None:
                continue
            key, cost, cell = None, 0, item[j, k]
            if a[0] in ("buy_and_use", "buy_card"):
                key, cost = o["shop"][a[1]]
            elif a[0] == "pick":
                key = o["pack"][a[1]]
            elif a[0] == "open_pack":
                key, cost = o["shop_packs"][a[1]]
            elif a[0] == "reroll":
                cost = o["reroll_cost"]
            elif a[0] in ("use", "sell"):
                key, price = o["consumables"][a[1]]
                cost = -price if a[0] == "sell" else 0
            elif a[0] == "buy_voucher":
                key, cost = o["shop_vouchers"][a[1]]
            elif a[0] == "skip_blind":
                key = o["skip_tags"][SLOTS[o["next_blind"]]]
            elif a[0] == "reroll_boss":
                cost = REROLL_BOSS
            cell[:], left, hand = _fixed(a[0], key), money - cost, PLANET_HAND.get(key)
            if key == "tag_orbital":  # 这个标签给哪种牌型升 3 级
                cell[len(KINDS) + H[o["orbital"][SLOTS[o["next_blind"]]]]] = 1
            cell[MONEY] = up[H[hand]] / 3 if hand else 0, cost / 10, left / 25, min(max(left, 0) // 5, 5) / 5
            if key in T and EFFECT[key][0] == "suit":
                cell[SUIT_COLS] = suits[EFFECT[key][1]] / 13 - 1, EFFECT[key][1] == boss_suit
                cell[AIM_COLS] = _one_hot(place[EFFECT[key][1]], 4)
            if a[0] in ("pick", "use") and aims and aims[j]:
                cell[PRICE_COL if isinstance(key, tuple) else GAIN_COL] = aims[j][a[1] + (a[0] == "use") * N_PICKS][1] * 10
            if isinstance(key, tuple) and key[2] != "m_stone":
                suit = SUITS.index(key[0])
                cell[MATCH_COLS] = *_one_hot(place[suit], 4), suits[suit] / 13 - 1, ranks[key[1] - 2] / 4 - 1
    return glob, item, valid, cards


def encode_visits(obs, slots, aims=None) -> Visit:
    return Visit(*(torch.from_numpy(x).to(DEVICE) for x in tally(obs, slots, aims)))


def wanted(obs, goods=0):
    """拆开塔罗包、幻灵包时，哪些牌要请出牌网络往后看：(当成哪张塔罗牌来试, 用了以后手里少掉哪张, [拿了包里的一张以后包还开着])，前两样次序和 LOOKED 一样。
    不用看的是 -1，没有这一格的是 -2；都不用看就返回 None。幻灵牌另外试，见 spectral.trials。
    愚者会变成最近用过的那张，变出来当场就能用，所以照那张来试，看它现在值多少；目标不用挑，等变出来再说。"""
    if obs["phase"] not in ("tarot_pack", "spectral_pack"):
        return None
    held = [k for k, _ in obs["consumables"][: len(USE_AT)]] if goods >= HANDY else []
    look = lambda keys, n: ([T[k] if k in AIMED else -1 for k in keys] + [-2] * n)[:n]
    tarot = look(obs["pack"] if obs["phase"] == "tarot_pack" else [], N_PICKS) + look([obs["last_used"] if k == "c_fool" else k for k in held], len(USE_AT))
    if obs["phase"] == "spectral_pack" and max(tarot) < 0:
        return None
    return tarot, [-1] * N_PICKS + ([T.get(k, -1) for k in held] + [-1] * len(USE_AT))[: len(USE_AT)], [int(goods >= HANDY and obs["pack_choices"] > 1)]


def linked(tarot, gone, more):
    """哪两张要连着看：n × k × k，先用第二维那张，再用第三维那张。先用的得是手里的，不然拿走一张包就关了，除非这个包能拿两张（more）。
    只连有死神的搭配（先强化再照着抄，先抄再强化）；别的两张各涨各的，分开看就行。愚者变出什么来才知道往哪用，不连。没有一对要连就返回 None。"""
    ready, death = (tarot >= 0) & (gone != T["c_fool"]), tarot == T["c_death"]
    both = (ready & ((gone >= 0) | (more > 0)))[:, :, None] & ready[:, None] & (death[:, :, None] | death[:, None]) & ~np.eye(tarot.shape[1], dtype=bool)
    return torch.from_numpy(both).to(DEVICE) if both.any() else None


@torch.no_grad()
def scout(play, opening, tarot, gone, more, heat=0.0):
    """请出牌网络给包里和手里的塔罗牌挑目标。opening 是发出来的牌（spectral.dealt），tarot、gone、more 见 wanted，一行一个包。
    返回三样，次序和 LOOKED 一样：目标（AIMS 的下标，不用挑的是 -1）、价值涨多少（接得上死神的，是连着用两张一共涨多少，见 linked）、给不给选。"""
    aim, gain, can = (torch.full(tarot.shape, x, device=DEVICE) for x in (-1, 0.0, True))
    if len(at := np.flatnonzero((tarot > -2).any(0))):
        tried, left = (torch.from_numpy(x[:, at]).to(DEVICE) for x in (tarot, gone))
        best, gain[:, at] = search(play, opening, tried, heat, left if (gone >= 0).any() else False, linked(tarot[:, at], gone[:, at], more))
        fool = left == T["c_fool"]
        aim[:, at], can[:, at] = torch.where(fool, -1, best), (tried < 0) | fool | (best >= 0)
    return aim, gain, can


def visit(play, obs, envs, goods=0, heat=0.0):
    """一批商店局面 → (各格子的动作, 网络输入)。拆塔罗包、幻灵包、标准包时先请出牌网络给每张牌挑目标、估价。"""
    aims, nothing = [()] * len(obs), [(None, 0.0)] * len(LOOKED)
    if packs := [(i, x) for i, o in enumerate(obs) if (x := wanted(o, goods))]:
        aim, gain, _ = scout(play, encode([dealt(obs[i]) for i, _ in packs]), *(np.array([x[k] for _, x in packs]) for k in range(3)), heat)
        for (i, _), a, g in zip(packs, aim.tolist(), gain.tolist()):
            aims[i] = [(AIMS[x] if x >= 0 else None, y) for x, y in zip(a, g)]
    if ghosts := [i for i, o in enumerate(obs) if to_try(o)]:
        for i, a in zip(ghosts, aim_ghosts(play, [obs[i] for i in ghosts], heat)):
            aims[i] = a + (aims[i] or nothing)[len(a) :]
    slots = [choices(o, e, goods, a) for o, e, a in zip(obs, envs, aims)]
    return slots, encode_visits(obs, slots, aims)


class Choice(NamedTuple):
    logp: Tensor  # n × N_CHOICES
    value: Tensor
    view: View | None = None  # 打完整对局时，价值按底注分开，见 models.View

    def joint(self):
        return self.logp

    def entropy(self):
        return -(self.logp.exp() * self.logp.clamp(min=-50)).sum(-1)


class ShopNet(nn.Module):
    """每样东西先单独看一遍，再结合局面和其他东西打分。默认约 6 万个参数。

    后来加的选项单独打分，按类各自汇总（塔罗牌一类，标准包和里面的牌一类，幻灵牌一类，优惠券和选盲注一类），汇总的权重从 0 开始：旧策略装进来以后，
    原有选项之间的比例一点不变，新选项各按 START、BEGIN 给一个起始的机会，好让它们都被试到。

    整副牌每张单独看一遍再加起来（和出牌网络一样）。glob 里只有各花色、各点数、各种强化分别几张，看不出“红桃的玻璃牌有几张”。
    """

    NEW = ("fresh.", "start", "far.", "mix.", "novel.", "begin", "card.")
    BLOCKS = {
        "trunk.0": lambda d: [OLD_GLOB_F, d, d, MID_GLOB_F - OLD_GLOB_F, d, d, LATE_GLOB_F - MID_GLOB_F, d, d, GHOST_GLOB_F - LATE_GLOB_F, d, d, PLAN_COLS.stop - GHOST_GLOB_F, d, d, d, d, GLOB_F - PLAN_COLS.stop],
        "score.0": lambda d: [d, d], "fresh.0": lambda d: [d, d], "novel.0": lambda d: [d, d],
    }  # fmt: skip
    START = (-1.0, -1.0, -3.0, 0.0)  # 买下留着、用掉、卖掉、不要了。卖掉的机会给得少，不然还没学会用就卖光了
    BEGIN = (-2.0, 0.0, -3.0, -1.5)  # 买优惠券、打、跳过、重抽 Boss。随手买券、跳盲平均都是亏的，起始的机会给得少

    def __init__(self, d=64, goal=0, layers=0, plans=False):
        super().__init__()
        self.d, self.mix = d, nn.ModuleList(Mix(d) for _ in range(layers))  # 注意力：货架上的东西互相比较
        self.far = Foresight(d, d, goal, plans) if goal else None
        self.register_buffer("zoom", zoomed(GLOB_F, PLAN_COLS), persistent=False)
        self.item = nn.Sequential(nn.Linear(ITEM_F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.card = nn.Sequential(nn.Linear(LOOKS.shape[1], d), nn.ReLU(), nn.Linear(d, d))
        self.trunk = nn.Sequential(nn.Linear(GLOB_F + 12 * d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.fresh = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.novel = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.start, self.begin = nn.Parameter(torch.tensor(self.START)), nn.Parameter(torch.tensor(self.BEGIN))
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        with torch.no_grad():  # 开始时在合法动作里接近均匀地乱选
            for last in (self.score[-1], self.fresh[-1], self.novel[-1]):
                last.weight.mul_(0.01)
                last.bias.zero_()
            self.trunk[0].weight[:, PLAN_COLS.stop - GLOB_F - 2 * d :] = 0  # 整副牌的汇总、两张跳过标签从 0 开始用起

    def forward(self, x: Visit) -> Choice:
        new, last_kinds = x.valid & (x.item[..., FRESH] > 0), x.item[..., LAST]
        old, novel, e = x.valid & ~new, new & (last_kinds.sum(-1) > 0), self.item(x.item)
        for layer in self.mix:
            e = layer(e, x.valid)
        pool = lambda on: [(e * on[..., None]).sum(1) / on.sum(1, keepdim=True).clamp(min=1), (e * on[..., None]).amax(1)]
        cards, ghosts = (new & (x.item[..., cols] > 0).any(-1) for cols in (CARDS, GHOST_COLS))
        # 旧输入在前、新输入在后，旧策略才能直接补 0
        old_glob, mid, late, spirit, last, offers = (x.glob * self.zoom).tensor_split((OLD_GLOB_F, MID_GLOB_F, LATE_GLOB_F, GHOST_GLOB_F, PLAN_COLS.stop), 1)
        there = x.cards < PAD
        deck = (self.card(LOOKS[x.cards.long()]) * there[..., None]).sum(1)
        parts = [old_glob, *pool(old), mid, *pool(new & ~cards & ~ghosts & ~novel), late, *pool(cards), spirit, *pool(ghosts), last, *pool(novel), deck / 52, deck / there.sum(1, keepdim=True).clamp(min=1), offers]
        z = self.trunk(torch.cat(parts, 1))
        both = torch.cat([e, z[:, None].expand(-1, N_CHOICES, -1)], -1)
        logp = self.score(both)[..., 0].masked_fill(~old, BLOCKED).log_softmax(-1)
        if new.any():  # 旧选项先归一，新选项相对它们打分。没有旧选项（拆塔罗包）时只在新选项里选
            kinds = x.item[..., FRESH + 1 : FRESH + 1 + len(NEW_KINDS)]
            start = kinds @ self.start + (kinds.sum(-1) == 0) * -1.0
            fresh = torch.where(novel, self.novel(both)[..., 0] + last_kinds @ self.begin, self.fresh(both)[..., 0] + start)
            score = torch.where(new, fresh, logp.masked_fill(~old, BLOCKED))
            logp = torch.where(new.any(1, keepdim=True), score.log_softmax(-1), logp)
        return Choice(logp, *(self.far(z, x.glob[:, ANTE_COLS], x.glob[:, PLAN_COLS]) if self.far else (self.value(z)[:, 0],)))


def shopping(net, play=None, goods=0):
    """商店网络的贪心策略，给 play_all 用。play 是给塔罗包挑目标的出牌网络。"""

    @torch.no_grad()
    def shop(obs, envs):
        slots, x = visit(play, obs, envs, goods)
        best = net(x).logp.argmax(1).tolist()
        return [row[i] for row, i in zip(slots, best)]

    return shop
