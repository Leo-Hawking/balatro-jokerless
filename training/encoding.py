"""公开观察 → 张量 → 每个候选动作的特征。只读 observe()，规则数值全部来自 tables/。

看得懂：牌型升级、强化、版本、蜡封、暗牌、全部 Boss、槽位里的塔罗牌。槽位里有别的道具、一手超过 16 张时直接报错，不会悄悄算错。
平时一手最多 8 张。打巨蟒、有画笔或者跳过盲注拿到杂耍标签时会更多，这些局面单独分出来，用更大的选法表算（见 GRID、by_width）。
第一底注训练时的输入（卡牌 20 列、全局 77 列、候选 46 列）排在最前面，含义不变，后来加的都接在后面，
所以那时的策略补上全 0 的新列就能接着用（见 models.adopt）。
"""

import itertools
import json
from typing import NamedTuple

import numpy as np
import torch
from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS
from torch import Tensor
from torch.nn.functional import one_hot
from torch.utils._pytree import tree_map

from . import ROOT
from .plans import FULL

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TABLES = ROOT / "tables"


def table(name):
    return json.loads((TABLES / f"{name}.json").read_text())


def const(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=DEVICE)


# ---------------------------------------------------------------- 牌

N_HAND, WIDE = 8, 16  # 平时一手最多几张；多的时候最多看几张
N_DECK, N_LEVELS = 90, len(HANDS)  # N_DECK 是整副牌最多几张，留了余量给标准包加进来的牌
N_GUESS = 12  # 手里有暗牌时，观察里给几种猜法（引擎 observe.rs 的 VERSIONS）
CHIPS = [next(c["chips"] for c in table("cards") if c["rank"] == r) for r in range(2, 15)]

# 观察里的一张牌 (花色, 点数, 强化, 版本, 蜡封, 本底注打出过, 失效) → 编号；暗牌和空位另给两个编号
FIELDS = (SUITS, range(2, 15), (None, *ENHANCEMENTS), (None, *EDITIONS), (None, *SEALS), (False, True), (False, True))
CODE = {card: i for i, card in enumerate(itertools.product(*FIELDS))}
HIDDEN, PAD = len(CODE), len(CODE) + 1
_SUIT, _RANK, _ENH, _ED, _SEAL, *_ = np.unravel_index(np.arange(HIDDEN), [len(f) for f in FIELDS])
_PLAIN = _ENH != 1 + ENHANCEMENTS.index("m_stone")  # 石头牌没有花色和点数


def decks(obs):
    """整副牌的构成，每个局面一行：各花色、各点数、各种强化、各种版本和蜡封的张数，总张数。自己的整副牌是公开信息，暗牌算在 unseen 里。"""
    flat = [[CODE[c] for zone in ("hand", "unseen", "discard") for c in o[zone] if c] for o in obs]
    sizes = np.array([len(x) for x in flat], int)
    code, row = np.fromiter(itertools.chain.from_iterable(flat), int, sizes.sum()), np.repeat(np.arange(len(obs)), sizes)
    count = lambda which, on, n: np.bincount(row[on] * n + which[on], minlength=len(obs) * n).reshape(-1, n)
    plain, marks = _PLAIN[code], [count(x[code] - 1, x[code] > 0, n) for x, n in ((_ENH, len(ENHANCEMENTS)), (_ED, len(EDITIONS)), (_SEAL, len(SEALS)))]
    return count(_SUIT[code], plain, len(SUITS)), count(_RANK[code], plain, 13), marks[0], np.concatenate(marks[1:], 1), sizes


PER_SUIT = HIDDEN // len(SUITS)
RUNS = [[12, 0, 1, 2, 3]] + [list(range(low, low + 5)) for low in range(9)]  # 顺子的 10 种窗口，写成点数的下标，A 可以当 1
_even = lambda x: (x - np.mean(x)) / np.std(x)
REACH = _even(np.bincount(np.ravel(RUNS)))  # 每个点数能凑进几种顺子（5 到 10 是 5 种，2、K、A 只有 2 种），平均是 0
HIGH = _even(CHIPS)  # 每个点数的筹码，平均是 0


DARK = 4 + 13 + 3 + len(ENHANCEMENTS) + len(EDITIONS) + len(SEALS)  # 牌面里“是暗牌”这一列


def _card_tables():
    """每种牌的各项数值，下标是编号，暗牌和空位那两行按“什么都没有”填。规则见 docs/MECHANICS.md 的 Scoring 一节。"""
    suit, rank, enh, ed, seal, played, dead = np.unravel_index(np.arange(HIDDEN), [len(f) for f in FIELDS])
    enhancements = {e["key"]: e["config"] for e in table("enhancements")}
    editions = {e["key"].removeprefix("e_"): e["config"].get("extra") for e in table("editions")}
    of = lambda key, default: np.array([default] + [enhancements[k].get(key, default) for k in ENHANCEMENTS], float)[enh]
    is_ed = lambda k: ed == 1 + EDITIONS.index(k)
    stone, wild, lucky = (enh == 1 + ENHANCEMENTS.index(k) for k in ("m_stone", "m_wild", "m_lucky"))
    twice = 1 + (seal == 1 + SEALS.index("Red"))
    foil, holo = is_ed("foil") * editions["foil"], is_ed("holo") * editions["holo"]
    poly = np.where(is_ed("polychrome"), editions["polychrome"], 1)

    def scale(chance):
        """一张计分牌把倍率 m 变成 a*m + b。chance 是幸运牌加倍率的概率。"""
        a, b = np.ones(HIDDEN), np.zeros(HIDDEN)
        for turn in (1, 2):
            go = ~dead.astype(bool) & (twice >= turn)
            b = np.where(go, ((b + of("mult", 0) * np.where(lucky, chance, 1)) * of("Xmult", 1) + holo) * poly, b)
            a = np.where(go, a * of("Xmult", 1) * poly, a)
        return a, b

    a, b = scale(1 / 5)  # 幸运牌 1/5 是原版代码里的常数，引擎写在 score.rs
    order = np.full(HIDDEN, np.inf)
    order[a > 1] = b[a > 1] / (a[a > 1] - 1)  # 出牌顺序：按 b/(a-1) 从大到小，a = 1 的最先
    suits = np.eye(4)[suit] * ~stone[:, None]
    ranks = np.eye(13)[rank] * ~stone[:, None]
    chips = ((np.array(CHIPS)[rank] * ~stone) + of("bonus", 0) + foil) * twice * (1 - dead)
    pad = lambda x, fill=0.0: const(np.concatenate([x, np.full((2, *x.shape[1:]), fill)]))
    marks = np.concatenate([np.eye(n + 1)[x][:, 1:] for n, x in ((len(ENHANCEMENTS), enh), (len(EDITIONS), ed), (len(SEALS), seal))], 1)
    sealed = lambda name: (seal == 1 + SEALS.index(name)) * (1 - dead)
    plain = [suits, ranks, np.stack([chips / 11, played, dead], 1), marks]
    # 最后两组是“强化 × 这个点数好不好凑顺子”“强化 × 这个点数的筹码”。没有它们，网络分得清 8 和 2，也认得玻璃，却学不出玻璃贴在 8 上比贴在 2 上值钱得多
    where = [marks * (x[rank] * ~stone)[:, None] for x in (REACH, HIGH)]
    look = pad(np.concatenate([*plain, np.zeros((HIDDEN, 1)), *where], 1))
    look[HIDDEN, DARK] = 1  # 暗牌
    return {
        "look": look,  # 网络看到的牌面
        "fits": pad(np.where((wild & (dead == 0))[:, None], 1.0, suits)),  # 凑同花时算哪些花色
        "any": pad(np.where(wild[:, None], 1.0, suits)),  # 算牌组改到几成时用：万能牌四种花色都算，失效的照算
        "ranks": pad(ranks), "rank": pad(rank * ~stone).long(), "stone": pad(stone * 1.0), "suit": pad(suit).long(),
        "chips": pad(chips), "times": pad(a, 1), "plus": pad(b), "sure_plus": pad(scale(0)[1]),
        "held": pad(np.where((dead == 0), of("h_x_mult", 1) ** twice, 1.0), 1),  # 留在手里的钢铁牌
        "order": pad(np.unique(order, return_inverse=True)[1] * 1.0, 1e9), "dead": pad(dead * 1.0), "played": pad(played * 1.0),
        "blue": pad(sealed("Blue") * 1.0), "purple": pad(sealed("Purple") * 1.0),
        "pay": pad(sealed("Gold") * 3.0), "rent": pad(of("h_dollars", 0) * twice * (1 - dead)),  # 金封计分时给 3 元（引擎 score.rs 里的常数）；黄金牌过关时留在手里给钱
    }  # fmt: skip


C = _card_tables()
CARDS = C["look"]
MARKS = slice(4 + 13 + 3, 4 + 13 + 3 + len(ENHANCEMENTS))  # 牌面里“是哪种强化”的几列
GLASS = MARKS.start + ENHANCEMENTS.index("m_glass")
TRIMS = slice(MARKS.stop, MARKS.stop + len(EDITIONS) + len(SEALS))  # 是哪种版本、哪种蜡封的几列

MARK_OF, TRIM_OF = CARDS[:, MARKS], CARDS[:, TRIMS]


def progress(cards, plan):
    """plans.built 的批量版：整副牌按指定的打法改到了几成，0 到 1，照常打是 0。cards 是整副牌的编号，暗牌和空位不算；plan 是 PLANS 的下标。"""
    cards, plan = cards.long(), plan.long()
    n = (cards < HIDDEN).sum(1).clamp(min=1).float()
    top = lambda name, start, full: (C[name][cards].sum(1).amax(1) / n - start) / (full - start)
    done = torch.stack([torch.zeros_like(n), top("any", 1 / 4, FULL["suit"]), top("ranks", 1 / 13, FULL["rank"]), (52 - n) / (52 - FULL["thin"])], 1)
    return done.gather(1, plan[:, None])[:, 0].clamp(0, 1)


class Grid(NamedTuple):
    """手牌有 width 格时的全部选法：选 1 到 5 张，按掩码升序。出牌和弃牌共用。"""

    width: int
    n: int
    masks: Tensor
    subs: Tensor  # n × width，每种选法选了哪几张
    size: Tensor
    five: Tensor  # 是不是正好 5 张


def _grid(width):
    masks = [m for m in range(1, 1 << width) if m.bit_count() <= 5]
    subs = const([[m >> i & 1 for i in range(width)] for m in masks])
    return Grid(width, len(masks), const(masks, torch.long), subs, subs.sum(1), subs.sum(1) == 5)


GRID = {w: _grid(w) for w in (N_HAND, 10, 12, 14, WIDE)}  # 218、637、1,585、3,472、6,884 种
PICKS = GRID[WIDE].masks.tolist()  # 第几种选法 → 掩码。掩码升序，所以窄的表就是它的开头一段，编号通用
N_SUB, SUBS, SIZE, FIVE = GRID[N_HAND].n, GRID[N_HAND].subs, GRID[N_HAND].size, GRID[N_HAND].five
MASKS = PICKS[:N_SUB]


def width(cards):
    """这批局面的手牌有几格。cards 是 n × (手牌 + 没见过的 + 弃牌堆)，也可以只有手牌。"""
    return cards.shape[1] - 2 * N_DECK if cards.shape[1] > WIDE else cards.shape[1]


# ---------------------------------------------------------------- 牌型和 Boss

H = {h: i for i, h in enumerate(HANDS)}
_hands = {h["key"]: h for h in table("hands")}
S_CHIPS, L_CHIPS, S_MULT, L_MULT = (const([_hands[h][k] for h in HANDS]) for k in ("s_chips", "l_chips", "s_mult", "l_mult"))
# 计分牌：点数恰好出现这么多次的牌；0 表示五张都计分。高牌另算
NEED = const([{"Four of a Kind": 4, "Three of a Kind": 3, "Two Pair": 2, "Pair": 2, "High Card": 1}.get(h, 0) for h in HANDS])
WINDOW = const(RUNS, torch.long)
WINDOWS = one_hot(WINDOW, 13).sum(1).float()

_banned = set(table("challenge")["banned_keys"])
BOSS_ANTE = {b["key"]: b["boss"]["min"] for b in table("blinds") if "boss" in b and b["key"] not in _banned}  # 最早出现的底注
_boss_suit = {b["key"]: SUITS.index(b["debuff"]["suit"]) for b in table("blinds") if "suit" in b.get("debuff", {})}
_FIRST = ["bl_hook", "bl_manacle", "bl_psychic", "bl_pillar", "suit"]  # 底注 1 就有的，顺序不能变
BOSS_KINDS = _FIRST + [k for k in BOSS_ANTE if k not in _FIRST and k not in _boss_suit]
BOSS = {k: (BOSS_KINDS.index("suit"), _boss_suit[k]) if k in _boss_suit else (BOSS_KINDS.index(k), -1) for k in BOSS_ANTE}  # → (种类, 失效的花色或 -1)
SLOTS = {"Small": 0, "Big": 1, "Boss": 2}


class Raw(NamedTuple):
    """一批出牌局面的紧凑记录。"""

    cards: Tensor  # n × (手牌 + 没见过的 N_DECK 格 + 弃牌堆 N_DECK 格)。手牌平时 8 格，这一批里有更多的就是 12 格
    nums: Tensor  # n × (NUMS + 各牌型等级 + 各牌型本盲还能不能得分（能的写倍率另外乘几，没有天文台就是 1） + 槽位里每种塔罗牌的张数 + 买下的优惠券 + 指定的打法)
    maybe: Tensor | None = None  # n × N_GUESS × 手牌格数，每种猜法里手里第 1、2……张暗牌是什么，没有的填 -1。不给就当作完全不知道


NUMS = (
    "chips", "target", "hands", "discards", "size", "n_deck", "n_hand", "slot", "boss", "boss_suit",
    "n_unseen", "gone_hidden", "ante", "dollars", "forced", "scale", "ox", "room",
)  # fmt: skip
LEVELS = slice(len(NUMS), len(NUMS) + N_LEVELS)
OPEN = slice(LEVELS.stop, LEVELS.stop + N_LEVELS)
TAROTS = [t["key"] for t in table("tarots")]
T = {t: i for i, t in enumerate(TAROTS)}
HELD = slice(OPEN.stop, OPEN.stop + len(TAROTS))
TICKETS = [v["key"] for v in table("vouchers")]
OWNED = slice(HELD.stop, HELD.stop + len(TICKETS))  # 已经买下的优惠券
OBSERVATORY, STAR_POWER = "v_observatory", next(v["config"]["extra"] for v in table("vouchers") if v["key"] == "v_observatory")  # 天文台：槽位里每留一张星球牌，打它那种牌型时倍率乘几
PLAN, N_PLANS = OWNED.stop, 4  # 这局指定的打法，见 plans.py，0 是照常打
_PLANETS = {p["key"]: H[p["config"]["hand_type"]] for p in table("planets")}
N_USE = 2  # 一次最多考虑手里的两种塔罗牌（槽位只有 2 个）
# 出牌和商店合成一个网络时（onenet.py），nums 后面再接三段：每个槽位里是什么（见 onenet.slot_facts），最近用过哪张（KEYS 的编号加 1），和商店网络一样的全局输入
N_HOLD, SLOT_F = 3, 6  # 最多几个槽位（水晶球加到 3 个），每个槽位记几个数
KEYS = [*TAROTS, *(p["key"] for p in table("planets"))]
HOLD = slice(PLAN + 1, PLAN + 1 + N_HOLD * SLOT_F)
LAST_USED, OUTLOOK = HOLD.stop, slice(HOLD.stop + 1, None)
USE_F = len(TAROTS) + 5


def digits(obs):
    """一批出牌局面 → Raw 的三项，numpy 数组。不碰显卡，子进程里也能用。"""
    w = N_HAND if max((len(o["hand"]) for o in obs), default=0) <= N_HAND else WIDE
    cards, maybe = np.full((len(obs), w + 2 * N_DECK), PAD, np.int32), np.full((len(obs), N_GUESS, w), -1, np.int32)
    nums = np.empty((len(obs), PLAN + 1), np.float32)
    for j, o in enumerate(obs):
        hand, unseen, gone = o["hand"], o["unseen"], o["discard"]
        held = [k for k, _ in o["consumables"] if k not in _PLANETS]  # 星球牌只会在拆包时留在槽里，占个位置，开打前都会用掉
        if o["phase"] != "hand" or any(k not in T for k in held) or len(hand) > w or max(len(unseen), len(gone)) > N_DECK:
            raise NotImplementedError(f"还不支持这种局面：{o['phase']}，道具 {o['consumables']}，手牌 {len(hand)}，牌库 {len(unseen)}")
        cards[j, : len(hand)] = [HIDDEN if c is None else CODE[c] for c in hand]
        if o.get("maybe"):
            maybe[j, :, : len(o["maybe"][0])] = [[CODE[c] for c in v] for v in o["maybe"]]
        cards[j, w : w + len(unseen)] = [CODE[c] for c in unseen]
        cards[j, w + N_DECK : w + N_DECK + len(gone)] = [CODE[c] for c in gone]
        locked, used = o["mouth_hand"], o["eye_used"]
        nums[j] = (
            o["chips"], o["target"], o["hands_left"], o["discards_left"], o["hand_size"], o["deck_count"],
            len(hand), SLOTS[o["next_blind"]], *BOSS[o["blinds"][2]],
            len(unseen), o["discard_hidden"], o["ante"], o["dollars"], sum(1 << i for i in o["forced"]), o["score_scale"], H[o["most_played"]],
            o["consumable_slots"] - len(o["consumables"]),
            *o["levels"].values(), *(locked in (None, h) and h not in used for h in HANDS), *map(held.count, TAROTS), *(v in o["vouchers"] for v in TICKETS), o.get("plan", 0),
        )  # fmt: skip
        if OBSERVATORY in o["vouchers"]:
            for k, _ in o["consumables"]:
                if k in _PLANETS:
                    nums[j, OPEN.start + _PLANETS[k]] *= STAR_POWER
    return cards, nums, maybe


def upload(cards, nums, maybe) -> Raw:
    return Raw(torch.from_numpy(cards).to(DEVICE).long(), torch.from_numpy(nums).to(DEVICE), torch.from_numpy(maybe).to(DEVICE))


def rows(raw, i):
    return Raw(*(None if f is None else f[i] for f in raw))


def reshaped(cards, maybe, w):
    """把手牌改成 w 格（numpy 或者张量都行）：变窄时去掉的都是空格，变宽时补空格。"""
    now = width(cards)
    if now == w:
        return cards, maybe
    if now > w:
        join = np.concatenate if isinstance(cards, np.ndarray) else torch.cat
        return join([cards[:, :w], cards[:, now:]], 1), None if maybe is None else maybe[:, :, :w]
    more = lambda x, at, fill: np.insert(x, [at] * (w - now), fill, -1) if isinstance(x, np.ndarray) else torch.cat([x[..., :at], x.new_full((*x.shape[:-1], w - now), fill), x[..., at:]], -1)
    return more(cards, now, PAD), None if maybe is None else more(maybe, now, -1)


def by_width(raw):
    """按手牌张数分开，各用够用的最小一张选法表：[(第几行, 这些行)]。手牌都不超过 8 张时就是原样的一份，行号写 None。"""
    if width(raw.cards) == N_HAND:
        return [(None, raw)]
    n, out, low = raw.nums[:, NUMS.index("n_hand")], [], 0
    for w in GRID:
        if len(i := ((n > low) & (n <= w) if low else n <= w).nonzero()[:, 0]):
            some = rows(raw, i)
            cards, maybe = reshaped(some.cards, some.maybe, w)
            out.append((i, Raw(cards, some.nums, maybe)))
        low = w
    return out


def encode(obs) -> Raw:
    return upload(*digits(obs))


class Rule(NamedTuple):
    """这个盲注下实际生效的计分规则。"""

    chips: Tensor  # n × 12，各牌型的基础筹码，已算进升级、The Arm、The Flint
    mult: Tensor
    open: Tensor  # n × 12，还能得分的牌型（The Mouth、The Eye）
    five: Tensor  # n，必须出满五张（The Psychic）
    hook: Tensor  # n，出牌后随机弃 2 张
    times: Tensor  # n × 12，最后倍率再乘几：天文台加上槽位里留着的星球牌，平时是 1


def at_boss(raw, key):
    """正在打这个 Boss。"""
    return (raw.nums[:, NUMS.index("slot")] == SLOTS["Boss"]) & (raw.nums[:, NUMS.index("boss")] == BOSS_KINDS.index(key))


def rules(raw) -> Rule:
    up = (raw.nums[:, LEVELS] - at_boss(raw, "bl_arm")[:, None].float()).clamp(min=1) - 1  # The Arm 先降级再计分
    chips, mult = S_CHIPS + L_CHIPS * up, S_MULT + L_MULT * up
    flint, half = at_boss(raw, "bl_flint")[:, None], lambda x: (x * 0.5 + 0.5).floor()
    return Rule(
        torch.where(flint, half(chips), chips), torch.where(flint, half(mult).clamp(min=1), mult),
        raw.nums[:, OPEN] > 0, at_boss(raw, "bl_psychic"), at_boss(raw, "bl_hook"), raw.nums[:, OPEN].clamp(min=1),
    )  # fmt: skip


# ---------------------------------------------------------------- 得分预览


class Preview(NamedTuple):
    """每种出法，n × 选法数（见 GRID，手牌 8 格时是 218）。选了暗牌时只算看得见的那部分。"""

    mean: Tensor  # 期望得分。只有幸运牌、The Hook 弃掉钢铁牌这两件事是随机的，其余时候就是确定得分
    sure: Tensor  # 至少能得多少
    kind: Tensor
    scoring: Tensor  # 计分牌张数
    scores: Tensor  # n × 选法数 × 手牌格数，哪几张计分


def preview(hand, n_hand, rule) -> Preview:
    """失效的牌照样决定牌型，只是自己不加分。"""
    w, n_sub, _, SUBS, _, FIVE = GRID[hand.shape[1]]
    of = lambda name: C[name][hand]
    rank, ranks, stone = of("rank"), of("ranks"), of("stone")
    counts = SUBS @ ranks  # 各点数选了几张
    flush = FIVE & ((SUBS @ of("fits")).amax(-1) == 5)
    straight = FIVE & (counts.amax(-1) == 1) & ((counts @ WINDOWS.T) == 5).any(-1)
    pairs, trips, quads, fives = ((counts == n).sum(-1) for n in (2, 3, 4, 5))
    house = (trips == 1) & (pairs == 1)
    kind = torch.full_like(pairs, H["High Card"])
    for found, name in [
        (pairs == 1, "Pair"), (pairs == 2, "Two Pair"), (trips == 1, "Three of a Kind"), (straight, "Straight"), (flush, "Flush"),
        (house, "Full House"), (quads == 1, "Four of a Kind"), (straight & flush, "Straight Flush"), (house & flush, "Flush House"),
        (fives == 1, "Five of a Kind"), ((fives == 1) & flush, "Flush Five"),
    ]:  # fmt: skip
        kind[found] = H[name]
    need = NEED[kind][..., None]
    ranked = ranks.sum(-1)  # 石头牌、暗牌没有点数
    same = counts.gather(2, rank[:, None].expand(-1, n_sub, -1))  # 每张牌的点数在这手里有几张
    height = ((rank + 1) * ranked)[:, None]
    top = (SUBS * height).amax(-1, keepdim=True)
    counted = torch.where(need == 1, height == top, (need == 0) | (same == need)) & (ranked[:, None] > 0)
    scoring = SUBS * (counted | (stone[:, None] > 0))  # 石头牌总是计分

    chips = rule.chips.gather(1, kind) + (scoring * of("chips")[:, None]).sum(-1)
    mean = sure = rule.mult.gather(1, kind)
    # 倍率从左到右一张张算。一手牌的出牌顺序就是整副手牌的顺序去掉没选的
    order = of("order").argsort(dim=1, descending=True, stable=True)
    by_turn = lambda x: x.gather(1, order).unbind(1)
    turns = scoring.gather(2, order[:, None].expand(-1, n_sub, -1)).unbind(2)
    for on, a, b, low in zip(turns, by_turn(of("times")), by_turn(of("plus")), by_turn(of("sure_plus"))):
        a = 1 + on * (a[:, None] - 1)
        mean, sure = a * mean + on * b[:, None], a * sure + on * low[:, None]

    # 留在手里的钢铁牌。The Hook 先随机弃掉 2 张：期望是对所有弃法取平均，保底按一张不剩算
    spot = torch.arange(w, device=DEVICE)
    stay = (1 - SUBS) * (spot < n_hand[:, None])[:, None]
    held = 1 + stay * (of("held")[:, None] - 1)
    steel, m = held.prod(-1), stay.sum(-1)
    inverse = stay / held
    pairs_left = (inverse.sum(-1) ** 2 - (inverse**2).sum(-1)) / (m * (m - 1)).clamp(min=1)
    hook = rule.hook[:, None]
    mean = mean * torch.where(hook, torch.where(m > 2, steel * pairs_left, 1.0), steel)
    sure = sure * torch.where(hook, 1.0, steel)

    ok, times = rule.open.gather(1, kind) & (FIVE | ~rule.five[:, None]), rule.times.gather(1, kind)
    total = lambda x: torch.where(ok, (chips * (x * times) + 1e-3).floor(), 0.0)  # 加一点点，免得 0.1 这类数的舍入误差少算 1 分
    return Preview(total(mean), total(sure), kind, scoring.sum(-1), scoring)


# ---------------------------------------------------------------- 补牌概率（training-plan 04a）


def _draw_table(n=N_DECK, draws=WIDE + 3, need=5):
    """TAIL[N, K, k, m]：N 张里有 K 张要的，抽 k 张至少抽到 m 张的概率（无放回）。"""
    comb = np.zeros((n + 1, n + 1))
    comb[:, 0] = 1
    for i in range(1, n + 1):
        comb[i, 1:] = comb[i - 1, 1:] + comb[i - 1, :-1]
    N, K, k = np.meshgrid(np.arange(n + 1), np.arange(n + 1), np.arange(draws + 1), indexing="ij")
    ok = (K <= N) & (k <= N)
    out, below = np.zeros((n + 1, n + 1, draws + 1, need + 1)), np.zeros(N.shape)
    for m in range(need + 1):
        out[..., m] = np.where(ok, np.clip(1 - below, 0, 1), 0)
        hit = ok & (m <= K) & (m <= k) & (k - m <= N - K)
        below += np.where(hit, comb[K, np.minimum(m, K)] * comb[np.maximum(N - K, 0), np.maximum(k - m, 0)] / np.maximum(comb[N, k], 1), 0)
    return const(out)


TAIL = _draw_table()
# 容斥：缺的点数是集合 p 时，P(全部补到) = Σ_{t⊆p} (-1)^|t| P(t 里一张都没抽到)
_BITS = const([[t >> i & 1 for i in range(5)] for t in range(32)])
_SIGN = const([[(-1.0) ** t.bit_count() if t & ~p == 0 else 0.0 for t in range(32)] for p in range(32)])


def top_two(x):
    """最后一维 4 个数里最大的两个。比 topk 快得多。"""
    a, b = torch.maximum(x[..., 0], x[..., 1]), torch.maximum(x[..., 2], x[..., 3])
    low = torch.maximum(torch.minimum(x[..., 0], x[..., 1]), torch.minimum(x[..., 2], x[..., 3]))
    return torch.maximum(a, b), torch.maximum(torch.minimum(a, b), low)


def tail(N, K, k, m):
    """查表。各参数能互相广播即可。"""
    N, K, k, m = torch.broadcast_tensors(N, K, k, m)
    return TAIL[N, K, k, m]


def potentials(hand, unseen, rule, size, n_hand, n_deck, n_unseen, three):
    """动作之后，留下的牌加上新抽的牌能凑成什么。出牌和弃牌选同一组牌时，这部分完全相同。

    成牌概率都是“指定这一条路线”的精确值，对几条路线取最好的一条，不把重叠的路线相加。
    得分是粗估：已留的牌按实际筹码，没抽到的按牌库里的平均筹码。
    three：打巨蟒时不看手牌上限，固定补 3 张。
    留在手里的暗牌也是从 unseen 里随机来的，所以和新抽的牌合在一起算（The Mark 的暗牌必是人头牌，这里没有区分）。
    """
    w, n_sub, _, SUBS, *_ = GRID[hand.shape[1]]
    suits, ranks, active = C["fits"][hand], C["ranks"][hand], C["chips"][hand]
    keep = (n_hand[:, None] > torch.arange(w, device=DEVICE)).float()[:, None] * (1 - SUBS)
    kept_suits, kept_ranks = keep @ suits, keep @ ranks  # n × 218 × 4 / 13
    deck_suits, deck_ranks = C["fits"][unseen].sum(1).long(), C["ranks"][unseen].sum(1).long()
    drawn = torch.where(three[:, None], 3.0, (size[:, None] - keep.sum(-1)).clamp(min=0)).minimum(n_deck[:, None])
    k = (drawn + (keep * (hand == HIDDEN)[:, None]).sum(-1)).long()
    N = n_unseen.long()[:, None, None]
    k3, rank_chips = k[..., None], const(CHIPS)
    est = lambda name, points: (rule.chips[:, H[name], None, None] + points) * (rule.mult * rule.times)[:, H[name], None, None]

    # 同花：某个花色凑够 5 张
    need = (5 - kept_suits).clamp(0, 5)
    p_flush = tail(N, deck_suits[:, None], k3, need.long())
    mean = (C["fits"][unseen] * C["chips"][unseen][..., None]).sum(1) / deck_suits.clamp(min=1)
    s_flush = est("Flush", keep @ (suits * active[..., None]) + need * mean[:, None])

    # 顺子：10 个窗口里缺的点数各补到至少一张
    sums = (deck_ranks[:, WINDOW].float() @ _BITS.T).long()  # n × 10 × 32：t 里的点数在牌库共几张
    miss_all = TAIL[N, sums][..., 0] - TAIL[N, sums][..., 1]  # n × 10 × 32 × k：一张都没抽到
    p_window = torch.einsum("pt,nwtk->nwpk", _SIGN, miss_all).clamp(0, 1)
    pattern = ((kept_ranks[..., WINDOW] == 0) * const([1, 2, 4, 8, 16])).sum(-1).long()  # n × 218 × 10
    row = torch.arange(len(hand), device=DEVICE)[:, None, None]
    p_straight = p_window[row, torch.arange(10, device=DEVICE), pattern, k3]
    s_straight = est("Straight", rank_chips[WINDOW].sum(-1)).expand(-1, n_sub, -1)

    # 三条、四条：某个点数凑够张数
    p_trips, p_quads = (tail(N, deck_ranks[:, None], k3, (m - kept_ranks).clamp(0, 5).long()) for m in (3, 4))
    s_trips, s_quads = est("Three of a Kind", 3 * rank_chips), est("Four of a Kind", 4 * rank_chips)

    # 葫芦：从已留的对子、三条出发，补最好的一条路线
    singles, twos, threes = (kept_ranks == 1), (kept_ranks == 2), (kept_ranks >= 3)
    outs = lambda which: (which * deck_ranks[:, None]).sum(-1)
    hit = lambda K: tail(N[..., 0], K, k, torch.ones_like(k))
    pair_outs, best_single = outs(twos), (singles * deck_ranks[:, None]).amax(-1)
    one_pair = (hit(pair_outs) + hit(best_single) - hit(pair_outs + best_single)).clamp(0, 1)  # 对子和单张各补一张
    n2, n3 = twos.sum(-1), threes.sum(-1)
    p_house = torch.where(n2 == 1, one_pair, torch.where(n2 >= 2, hit(pair_outs), 0.0))
    p_house = torch.where(n3 >= 1, torch.where(n2 + n3 >= 2, 1.0, hit(outs(singles))), p_house)
    grouped = kept_ranks * (kept_ranks >= 2)
    s_house = est("Full House", ((grouped * rank_chips).sum(-1) + 7 * (5 - grouped.sum(-1)).clamp(min=0))[..., None])

    return {
        "k": k, "drawn": drawn, "kept_suits": kept_suits, "kept_ranks": kept_ranks,
        "flush": (p_flush, s_flush), "straight": (p_straight, s_straight), "trips": (p_trips, s_trips.expand_as(p_trips)),
        "quads": (p_quads, s_quads.expand_as(p_quads)), "house": (p_house[..., None], s_house),
    }  # fmt: skip


LINES = {"flush": "Flush", "straight": "Straight", "trips": "Three of a Kind", "quads": "Four of a Kind", "house": "Full House"}

# ---------------------------------------------------------------- 网络输入


class Features(NamedTuple):
    cards: Tensor  # 和 Raw 一样，花色已换成相对编号。下面写的 8 和 218 是平时的手牌格数和选法数，手牌多时跟着变，见 GRID
    glob: Tensor
    cand: Tensor  # n × 2（出牌、弃牌）× 218 × 特征，占显存最多，用半精度存
    valid: Tensor  # n × 218
    can_discard: Tensor
    score: Tensor  # 期望得分
    kind: Tensor
    use: Tensor  # n × 2 × USE_F，用掉手里每种塔罗牌的前景。这里都是 0，由 tarot.look 填
    can_use: Tensor  # n × 2
    hand: Tensor  # n × 8 × 牌面，每张手牌长什么样。暗牌是各种猜法的平均，另有一列标明它是暗的


def suit_order(cards):
    """花色按“手里张数、筹码、牌库张数”从多到少排，分数越高越靠前，n × 4。"""
    w = width(cards)
    hand, unseen = cards[:, :w], cards[:, w : w + N_DECK]
    suits = C["fits"][hand]
    return suits.sum(1) * 1000 + (suits * C["chips"][hand][..., None]).sum(1) + C["fits"][unseen].sum(1) / 100


def relabel_suits(cards, place=None):
    """把花色换成它的名次（见 suit_order）。花色之间除了被 Boss 点名外完全对称，换成相对编号后，网络不用把同一件事对四种花色各学一遍。
    返回新编号和每种花色的名次。"""
    if place is None:
        place = suit_order(cards).argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    return torch.where(cards < HIDDEN, place.gather(1, C["suit"][cards]) * PER_SUIT + cards % PER_SUIT, cards), place


def masks_within(n_hand, forced, w=N_HAND):
    """n × 选法数：选的牌都在手里，并且包含了被强制选中的牌。w 是手牌格数。"""
    forced, masks = forced.long()[:, None], GRID[w].masks
    return (masks < (1 << n_hand.long())[:, None]) & ((masks & forced) == forced)


def small_enough(raw):
    """n × 选法数：打巨蟒（The Serpent）时，出牌或弃牌后固定补 3 张，选得少手牌就越来越多，这是好事。
    网络最多看 WIDE 张，只有会超过的选法不让选。别的时候全是 True。"""
    n_hand = raw.nums[:, NUMS.index("n_hand"), None]
    return ~at_boss(raw, "bl_serpent")[:, None] | (n_hand - GRID[width(raw.cards)].size + 3 <= WIDE)


def features(raw: Raw, draws=True, down=None, place=None) -> Features:
    """draws=False 关掉补牌概率通道，对应 E10.1-A 的对照。down、place 是把暗牌按一种猜法翻开以后用的，见 guesses。"""
    n, (w, n_sub, masks, SUBS, SIZE, _) = len(raw.cards), GRID[width(raw.cards)]
    chips, target, hands, discards, size, n_deck, n_hand, slot, boss, boss_suit, n_unseen, gone_hidden, ante, dollars, forced, scale, ox, room = (
        raw.nums[:, : len(NUMS)].unbind(1)
    )
    levels, rule = raw.nums[:, LEVELS], rules(raw)
    cards, place = relabel_suits(raw.cards, place)
    hand, unseen = cards[:, :w], cards[:, w : w + N_DECK]
    down = (hand == HIDDEN if down is None else down).float()
    gap = target - chips
    valid = masks_within(n_hand, forced, w) & small_enough(raw)
    # 分数一律用“一手同花大约多少分”作单位，升级和底注变了尺度也不变。1 级时正好是 300
    unit = (rule.chips[:, H["Flush"]] + 40) * rule.mult[:, H["Flush"]]

    seen = preview(hand, n_hand, rule)
    kind = seen.kind
    score, sure = torch.where(valid, seen.mean, 0.0), torch.where(valid, seen.sure, 0.0)
    # 留下的牌里现成的最好一手：在“子集”上做一遍取最大
    best = torch.zeros(n, 1 << w, device=DEVICE)
    best[:, masks] = score
    for i in range(w):
        b = best.view(n, -1, 2, 1 << i)
        b[:, :, 1] = torch.maximum(b[:, :, 0], b[:, :, 1])
    kept_best = best[:, (1 << w) - 1 ^ masks]

    pot = potentials(hand, unseen, rule, size, n_hand, n_deck, n_unseen, at_boss(raw, "bl_serpent"))
    # 两类动作排在一起：第 1 维 0 是出牌，1 是弃牌
    both = lambda play, discard: torch.stack(torch.broadcast_tensors(play, discard), 1)
    zero, g, per = torch.zeros_like(score), gap[:, None], unit[:, None, None]
    left = both((g - score).clamp(min=0), g + zero)  # 动作之后还差多少
    hands_after = both(hands[:, None] - 1 + zero, hands[:, None] + zero)
    discards_after = both(discards[:, None] + zero, discards[:, None] - 1 + zero)
    clears = both(sure >= g, zero.bool())
    live = (~clears & (hands_after > 0)).float()  # 还要再出手，才谈得上补牌
    # The Hook 出牌后随机弃 2 张，留牌不确定，相关字段标未知
    known = live * both((~rule.hook)[:, None].float() + zero, zero + 1)
    # The Mouth 第一手定下整盲的牌型，The Eye 每种牌型只能用一次：出牌会改变之后哪些牌型还能得分
    first, eye = at_boss(raw, "bl_mouth") & rule.open.all(1), at_boss(raw, "bl_eye")
    kept_best = kept_best[:, None] * both((~first)[:, None].float() + zero, zero + 1)

    def still_open(name):
        now, mine = rule.open[:, H[name], None], kind == H[name]
        return both(torch.where(first[:, None], mine, now & ~(eye[:, None] & mine)), now).float()

    need = left.clamp(min=1)
    ratio = lambda s: (s / need).clamp(max=1.5)
    soft = lambda s: ((s - left) / (per * 80 / 300) + 0.5).clamp(0, 1)  # 粗估得分够不够补上缺口

    most, second = top_two(pot["kept_suits"] / 5)
    kept = pot["kept_ranks"]
    shape = [most, second, *(((kept == c).sum(-1) / m) for c, m in ((1, 7), (2, 3), (3, 2)))]
    lines, finish, worth = [], soft(kept_best) * known, ratio(kept_best) * known
    for name, full in LINES.items():
        p, s = pot[name]
        i = (p * s).argmax(-1, keepdim=True)
        p, s = p.gather(-1, i)[..., 0][:, None] * still_open(full), s.gather(-1, i)[..., 0][:, None]
        lines += [p * known, ratio(s) * known]
        finish = torch.maximum(finish, p * soft(s) * known)
        worth = torch.maximum(worth, ((p * s + (1 - p) * kept_best) / need).clamp(max=1.5) * known)
    lines += [top_two(pot["flush"][0])[1][:, None] * still_open("Flush") * known, finish, worth]
    if not draws:
        lines = [torch.zeros_like(x) for x in lines]

    pick_sum = lambda x: (SUBS @ x[..., None])[..., 0]
    fresh = pick_sum(1 - C["played"][hand])  # 这手会新增几张“本底注打出过”
    pillar_next = ((boss == BOSS_KINDS.index("bl_pillar")) & (slot != SLOTS["Boss"]))[:, None].float()
    play_only = [
        torch.log1p(score) / 6, (score / g.clamp(min=1)).clamp(max=1.5), *one_hot(kind, N_LEVELS).float().unbind(-1),
        (SIZE - seen.scoring) / 5, fresh * pillar_next / 5, pick_sum(C["chips"][hand]) * pillar_next / 50,
    ]  # fmt: skip
    columns = [both(x, zero) for x in play_only] + [x[:, None].expand(-1, 2, -1) for x in shape + [pot["k"] / 5]] + lines
    columns += [
        clears.float(), live, known, (hands_after == 0).float() * ~clears, hands_after / 4, discards_after / 3,
        (left / per).clamp(max=10), (left / per).clamp(max=10) / hands_after.clamp(min=1), (SIZE / 5).expand_as(live), ratio(kept_best) * live,
    ]  # fmt: skip
    # ---- 以下是第一底注之后加的列
    faces = C["ranks"][unseen][..., 9:12].sum((1, 2)) / n_unseen.clamp(min=1)
    blind_draw = at_boss(raw, "bl_wheel") / 7 + at_boss(raw, "bl_mark") * faces  # 新抽的牌有多大比例是暗的。1/7 是引擎里的常数
    dark = both((blind_draw + at_boss(raw, "bl_fish"))[:, None] + zero, blind_draw[:, None] + zero) * pot["drawn"][:, None] / 5
    lowers = at_boss(raw, "bl_arm")[:, None] & (levels.gather(1, kind) > 1)
    columns += [pick_sum(down)[:, None].expand_as(live) / 5, dark, both(lowers.float(), zero), torch.log1p(left / per)]
    # ---- 以下是打完整对局时加的列：会不会让钱清零（The Ox），有几张计分的玻璃牌要冒四分之一碎掉的险
    broke = at_boss(raw, "bl_ox")[:, None] & (kind == ox[:, None])
    glass = C["look"][hand][..., GLASS] * (1 - C["dead"][hand])
    columns += [both(broke.float(), zero), both((seen.scores @ glass[..., None])[..., 0] / 5, zero)]
    # ---- 以下是加标准包时加的列：动作之后手里大约有几张蓝封（过关时每张换一张星球牌，槽位要放得下），弃掉几张紫封（每张换一张塔罗牌），给几元
    in_hand = lambda name: C[name][hand]
    kept_of = lambda name: in_hand(name).sum(1, keepdim=True) - pick_sum(in_hand(name))
    fresh_blue = pot["drawn"] * (C["blue"][unseen].sum(1) / n_unseen.clamp(min=1))[:, None]  # 过关那一手打完不再补牌
    blue = kept_of("blue")[:, None] + fresh_blue[:, None] * ~clears
    cash = (seen.scores @ in_hand("pay")[..., None])[..., 0] + kept_of("rent") * clears[:, 0]
    columns += [blue.minimum(room[:, None, None]) / 2, both(zero, pick_sum(in_hand("purple")).minimum(room[:, None])) / 2, both(cash / 10, zero)]
    # 先按特征堆叠再转置，比直接在最后一维堆叠快得多
    cand = torch.stack([(c * valid[:, None]).expand(n, 2, n_sub) for c in columns]).permute(1, 2, 3, 0).half()

    now = sure.amax(1)
    two = torch.where(valid & (hands[:, None] > 1), score + kept_best[:, 0], score).amax(1)  # 接连两手的得分
    deck_dead = C["dead"][unseen].sum(1) / n_unseen.clamp(min=1)
    named = torch.where(boss_suit >= 0, place.gather(1, boss_suit.clamp(min=0).long()[:, None])[:, 0], 4)
    kinds = one_hot(boss.long(), len(BOSS_KINDS))
    count = lambda name, zone: C[name][zone].sum(1)
    marks = MARK_OF[raw.cards].sum(1)
    glob = torch.cat([
        (levels - 1) / 3,
        torch.stack([chips / target, (gap / unit).clamp(max=10), (target / unit / 2).clamp(max=10), size / 8, n_deck / 52, deck_dead,
                     (now / gap).clamp(max=1.5), (now >= gap).float(), (two / gap).clamp(max=1.5)], 1),
        one_hot(hands.long().clamp(1, 5) - 1, 5), one_hot(discards.long().clamp(0, 4), 5), one_hot(slot.long(), 3),
        kinds[:, : len(_FIRST)], one_hot(named, 5)[:, :4],
        count("fits", unseen) / 13, count("ranks", unseen) / 4, count("fits", hand) / 5, count("ranks", hand) / 4,
        # ---- 以下是第一底注之后加的列
        kinds[:, len(_FIRST) :], one_hot(ante.long().clamp(1, 8) - 1, 8), 1 - rule.open.float(),
        torch.stack([down.sum(1) / 8, gone_hidden / 8, torch.log1p(gap / unit), (dollars / 25).clamp(-1, 2), (dollars / 5).floor().clamp(0, 5) / 5], 1),
        # ---- 以下是加塔罗牌时加的列
        raw.nums[:, HELD],
        # ---- 以下是打完整对局时加的列：整副牌里各种强化牌的张数，还剩几张牌，目标分调低了几倍
        marks / 4, ((n_hand + n_unseen + (raw.cards[:, w + N_DECK :] < PAD).sum(1)) / 52 - 1)[:, None], scale.log2()[:, None] / 4,
        # ---- 以下是加标准包时加的列：整副牌里各种版本、各种蜡封的张数，道具槽位空几格
        TRIM_OF[raw.cards].sum(1) / 4, room[:, None] / 2,
        # ---- 以下是加优惠券时加的列：已经买下的优惠券，还剩几次出牌、弃牌（上面的格子到 5 和 4 为止），是不是退到了第 0 底注
        raw.nums[:, OWNED], hands[:, None] / 4, discards[:, None] / 3, (ante < 1).float()[:, None],
        # ---- 以下是加打法条件时加的列，照常打全是 0；指定的那种打法写 1 + 现在改到几成，价值头从这里出发往后估（models.Foresight）
        one_hot(raw.nums[:, PLAN].long(), N_PLANS)[:, 1:] * (1 + progress(raw.cards, raw.nums[:, PLAN]))[:, None],
    ], 1)  # fmt: skip
    look = torch.cat([CARDS[hand][..., :DARK], down[..., None], CARDS[hand][..., DARK + 1 :]], -1)
    return Features(cards, glob, cand, valid, discards > 0, score, kind, raw.nums.new_zeros(n, N_USE, USE_F), valid.new_zeros(n, N_USE), look)


CHUNKS = 256, 512, 1024
# 编译器默认会省掉“存成半精度再读回来”，除法也换一种舍入。那样算出的概率和逐步计算差百分之几，PPO 的概率比就不准了，所以要求照原样算
FAITHFUL = {"emulate_precision_casts": True, "eager_numerics.division_rounding": True}


def compiled(f, chunks=CHUNKS):
    """把 f(一批局面, …) 编译成显卡代码，快 3 倍左右，结果只差浮点误差。没有显卡时原样返回。
    局面是每个字段都一行一局的 NamedTuple。每次按固定的 1,024、512 或 256 行算，不够就重复第一行，算完再切掉。
    每个进程第一次用到时要多花几秒到十几秒编译。"""
    if DEVICE.type != "cuda":
        return f
    quick = torch.compile(f, dynamic=False, options=FAITHFUL)

    def run(x, *rest):
        n, at, parts = len(x[0]), 0, []
        while at < n:
            size = next((c for c in chunks if n - at <= c), chunks[-1])
            part = [v[at : at + size] for v in x if v is not None]
            if (short := size - len(part[0])) > 0:
                part = [torch.cat([v, v[:1].expand(short, *v.shape[1:])]) for v in part]
            else:  # 切片要复制一份。编译缓存的键里有“所在的整块显存多大”，不复制的话，换个进程几乎总是对不上，又要重新编译几分钟
                part = [v.clone() for v in part]
            parts.append(quick(type(x)(*part), *rest))
            at += size
        return tree_map(lambda *xs: xs[0] if xs[0] is None else torch.cat(xs)[:n] if len(xs) > 1 else xs[0][:n], *parts)

    return run


_quick_features = compiled(features)
# 手牌超过 8 张的局面，起初只占百分之几；会买油漆刷（手牌上限加 1）以后能到两三成，所以也留一个大一点的尺寸。
# 不编译的话，几十行也要让显卡跑两千多个小计算，和一千行的普通局面一样慢
_wide_features = compiled(features, (64, 256))


FEW = 32  # 16 张手牌有 6,884 种选法，展开一个局面要用 13 MB 显存，一次最多算这么多个


def bit_by_bit(f, x, size=FEW):
    """手牌 13 张以上的局面，一次只算几十个，再接起来。这种局面只有巨蟒会有，很少，不专门编译。"""
    parts = [f(type(x)(*(None if v is None else v[i : i + size] for v in x))) for i in range(0, len(x[0]), size)]
    return parts[0] if len(parts) == 1 else tree_map(lambda *xs: None if xs[0] is None else torch.cat(xs), *parts)


@torch.no_grad()  # 训练时开着梯度、采样时关着，编译器会各编一份；尺寸又有五种，超过它最多留 8 份的限制，就退回不编译的走法
def quick_features(raw):
    w, raw = width(raw.cards), Raw(raw.cards, raw.nums)
    return _quick_features(raw) if w == N_HAND else _wide_features(raw) if w <= 12 else bit_by_bit(features, raw)


class Guess(NamedTuple):
    """暗牌按一种猜法翻开以后的局面，一行一种猜法。"""

    cards: Tensor
    nums: Tensor
    down: Tensor  # n × 手牌格数，哪几张其实是暗的
    place: Tensor  # 花色的名次，同一个局面的各种猜法共用一套


def dark_rows(raw):
    """哪些局面手里有暗牌、又有猜法。"""
    if raw.maybe is None:
        return raw.cards.new_zeros(0)
    return ((raw.cards[:, : width(raw.cards)] == HIDDEN).any(1) & (raw.maybe[:, 0, 0] >= 0)).nonzero()[:, 0]


def turn_over(raw, guess):
    """把手里的暗牌换成猜的牌，并从没见过的牌里去掉它们。guess：n × 手牌格数，第 1、2……张暗牌各是什么。"""
    hand, unseen, gone = raw.cards.split([width(raw.cards), N_DECK, N_DECK], 1)
    down = hand == HIDDEN
    nth = (down.long().cumsum(1) - 1).clamp(min=0)
    hand, unseen = torch.where(down, guess.long().gather(1, nth), hand), unseen.clone()
    for j in range(int(down.sum(1).max())):
        same = unseen == guess[:, j, None]
        at = same.long().argmax(1, keepdim=True)
        unseen.scatter_(1, at, torch.where(same.gather(1, at), PAD, unseen.gather(1, at)))
    nums = raw.nums.clone()
    nums[:, NUMS.index("n_unseen")] -= down.sum(1)
    return Raw(torch.cat([hand, unseen, gone], 1), nums), down


def settled(raw):
    """手里有暗牌的局面，按居中的那种猜法翻开。给塔罗牌挑目标这类要算很多遍的地方用。"""
    if not len(i := dark_rows(raw)):
        return Raw(raw.cards, raw.nums)
    open_, _ = turn_over(rows(raw, i), raw.maybe[i, N_GUESS // 2])
    return Raw(raw.cards.index_copy(0, i, open_.cards), raw.nums.index_copy(0, i, open_.nums))


def guesses(raw):
    """每个局面的每种猜法写成一行，重复的合并。返回 (Guess, 每行属于第几个局面, 这种猜法占多大比例)。"""
    n, up = len(raw.cards), raw.maybe
    new = torch.cat([up.new_ones(n, 1) > 0, (up[:, 1:] != up[:, :-1]).any(-1)], 1)  # 猜法是排好的，相同的都挨着
    row, which = new.nonzero().unbind(1)
    share = torch.bincount(new.flatten().long().cumsum(0) - 1, minlength=len(row)).float() / N_GUESS
    open_, down = turn_over(rows(raw, row), up[row, which])
    (order,) = blend([suit_order(open_.cards)], row, share, n)
    place = order.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    return Guess(open_.cards, open_.nums, down, place[row]), row, share


def blend(xs, row, share, n):
    """每一项里，同一个局面的各行按比例加起来。先排成“局面 × 第几种猜法”再求和，次序是固定的：显卡上几行同时往一处加，先后不定，每次算出来差最后一位。"""
    here = torch.arange(len(row), device=row.device)
    at, much = row.new_zeros(n, N_GUESS), share.new_zeros(n, N_GUESS)
    spot = row, here - torch.searchsorted(row, row)
    at[spot], much[spot] = here, share
    out = []
    for x in xs:
        size = max(1, (1 << 24) // (N_GUESS * x[0].numel()))  # 一次几个局面，免得显存不够
        out.append(torch.cat([(x[a].float() * m.view(-1, N_GUESS, *(1,) * (x.dim() - 1))).sum(1) for a, m in zip(at.split(size), much.split(size))]))
    return out


_open = lambda g: features(Raw(g.cards, g.nums), True, g.down, g.place)
_opened, _wide_opened = compiled(_open), compiled(_open, (64, 256))


@torch.no_grad()
def guessed(raw):
    """手里有暗牌的局面的网络输入：每种猜法各算一遍，再取平均。于是“是不是同花”变成“有多大机会是同花”，得分变成平均得分。"""
    g, row, share = guesses(raw)
    first = torch.cat([row.new_ones(1) > 0, row[1:] != row[:-1]]).nonzero()[:, 0]
    parts, n = [], len(raw.cards)
    for at in range(0, len(row), CHUNKS[-1]):
        s = slice(at, at + CHUNKS[-1])
        w, part = width(raw.cards), Guess(*(f[s] for f in g))
        x = _opened(part) if w == N_HAND else _wide_opened(part) if w <= 12 else bit_by_bit(_open, part)
        parts.append((x, blend([x.glob, x.cand, x.score, x.hand], row[s], share[s], n)))
    glob, cand, score, hand = (sum(p[1][i] for p in parts) for i in range(4))
    same = lambda name: torch.cat([getattr(p[0], name) for p in parts])[first]
    return Features(relabel_suits(raw.cards, g.place[first])[0], glob, cand.half(), same("valid"), same("can_discard"), score, same("kind"), same("use"), same("can_use"), hand)


def sense(raw):
    """出牌网络的输入，暗牌按推出来的可能取平均。"""
    out = quick_features(Raw(raw.cards, raw.nums))
    return out if not len(i := dark_rows(raw)) else Features(*(a.index_copy(0, i, b) for a, b in zip(out, guessed(rows(raw, i)))))


# 第一底注策略见过的列数。后面的列在初始化时权重为 0，不会带进随机噪声
OLD_CARD_F, OLD_CAND_F, OLD_GLOBAL_F = 20, 46, 77
ANTE_COLS = slice(OLD_GLOBAL_F + len(BOSS_KINDS) - len(_FIRST), OLD_GLOBAL_F + len(BOSS_KINDS) - len(_FIRST) + 8)  # 现在是第几底注，8 列里有一个 1
LEVEL_COLS = slice(0, N_LEVELS)  # 不买星球时恒为 0，同样从 0 开始
