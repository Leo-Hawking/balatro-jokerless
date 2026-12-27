"""塔罗牌：每张能用在哪几张手牌上，用完之后手牌变成什么样，都在显卡上成批地算。

效果全部来自 tables/tarots.json 的配置，和引擎逐个对照过（tests/training/test_tarot.py）。
“往后看一步”就是把用完之后的局面交给出牌网络的价值头，看它觉得过关的机会变成多少，挑最好的目标。
"""

import itertools
from typing import NamedTuple

import numpy as np
import torch
from balatro_rl import ENHANCEMENTS, SUITS

from .encoding import (
    BOSS_KINDS, C, DEVICE, FAITHFUL, FIELDS, HELD, HIDDEN, N_HAND, N_USE, NUMS, PAD, SLOTS, T, TAROTS, USE_F,
    Raw, compiled, const, encode, features, masks_within, one_hot, preview, quick_features, rules, small_enough, table,
)  # fmt: skip

# ---------------------------------------------------------------- 每张塔罗牌做什么

_config = {t["key"]: t["config"] for t in table("tarots")}
_KIND = {"up_rank": "strength", "card": "death"}


def effect(key):
    """(做什么, 参数, 最少几张, 最多几张)。"""
    c = _config[key]
    most, least = c.get("max_highlighted", 0), c.get("min_highlighted", 1)
    if "suit_conv" in c:
        return "suit", SUITS.index(c["suit_conv"]), least, most
    if c.get("remove_card"):
        return "destroy", None, least, most
    if (way := c.get("mod_conv")) in ENHANCEMENTS:
        return "enhance", ENHANCEMENTS.index(way), least, most
    return (_KIND[way], None, least, most) if way else ("free", None, 0, 0)


EFFECT = {t: effect(t) for t in TAROTS}
AIMED = [t for t in TAROTS if EFFECT[t][3]]  # 要选牌的
USELESS = ("c_wheel_of_fortune", "c_temperance", "c_judgement")  # 都要靠小丑牌，在这个挑战里不起作用
FREE = [t for t in TAROTS if not EFFECT[t][3] and t not in USELESS]  # 不用选牌、有用的：愚者、女祭司、皇帝、隐者

# ---------------------------------------------------------------- 目标的写法：选 1 到 3 张（92 种），或死神的“把第 i 张变成第 j 张”（56 种）

_sets = [m for m in range(1, 1 << N_HAND) if m.bit_count() <= 3]
_pairs = list(itertools.permutations(range(N_HAND), 2))
AIMS = [*_sets, *_pairs]  # 直接就是引擎动作里的 targets
N_AIMS = len(AIMS)
_bits = [a if isinstance(a, int) else 1 << a[0] | 1 << a[1] for a in AIMS]
BITS = const(_bits, torch.long)
CHANGE = const([[(a if isinstance(a, int) else 1 << a[0]) >> i & 1 for i in range(N_HAND)] for a in AIMS])  # 会被改掉的牌
SOURCE = const([0 if isinstance(a, int) else a[1] for a in AIMS], torch.long)  # 死神照着哪张抄
COUNT = CHANGE.sum(1)
CAN = const([[t in AIMED and isinstance(a, int) == (EFFECT[t][0] != "death") and (not isinstance(a, int) or EFFECT[t][2] <= a.bit_count() <= EFFECT[t][3]) for a in AIMS] for t in TAROTS], torch.bool)


def _becomes():
    """BECOMES[塔罗牌, 牌的编号] → 改完之后的编号，先按没有失效写，失效另外重算。"""
    sizes = [len(f) for f in FIELDS]
    suit, rank, enh, ed, seal, played, _ = np.unravel_index(np.arange(HIDDEN), sizes)
    out = np.tile(np.arange(PAD + 1), (len(TAROTS), 1))
    for i, t in enumerate(TAROTS):
        what, arg, *_ = EFFECT[t]
        new = {"suit": suit, "rank": rank, "enh": enh, "played": played}
        if what == "enhance":  # 加强化会清掉“本底注打出过”
            new |= {"enh": np.full(HIDDEN, 1 + arg), "played": np.zeros(HIDDEN, int)}
        elif what == "suit":
            new["suit"] = np.full(HIDDEN, arg)
        elif what == "strength":
            new["rank"] = (rank + 1) % len(FIELDS[1])  # A 变成 2
        else:
            continue
        out[i, :HIDDEN] = np.ravel_multi_index((new["suit"], new["rank"], new["enh"], ed, seal, new["played"], np.zeros(HIDDEN, int)), sizes)
    return const(out, torch.long)


BECOMES = _becomes()
_wild = np.unravel_index(np.arange(HIDDEN), [len(f) for f in FIELDS])[2] == 1 + ENHANCEMENTS.index("m_wild")
_WILD = const(np.append(_wild, [False, False]), torch.bool)
_FACE = C["ranks"][:, 9:12].sum(1) > 0
_AIMED = const([t in AIMED for t in TAROTS], torch.bool)
_SPOT = torch.arange(N_HAND, device=DEVICE)
_num = lambda raw, name: raw.nums[:, NUMS.index(name)]


def _dead(card, raw):
    """改过的牌在当前盲注下是不是失效（blind.lua:624）。"""
    boss, on = _num(raw, "boss")[:, None], _num(raw, "slot")[:, None] == SLOTS["Boss"]
    named = _num(raw, "boss_suit").long()[:, None]
    suit = (named >= 0) & (C["stone"][card] == 0) & (_WILD[card] | (C["suit"][card] == named))
    is_boss = lambda key: boss == BOSS_KINDS.index(key)
    return on & (suit | (is_boss("bl_plant") & _FACE[card]) | (is_boss("bl_pillar") & (C["played"][card] > 0)))


def apply(raw, tarot, aim, held=True) -> Raw:
    """每一行用掉一张塔罗牌之后的局面。tarot 是 TAROTS 的下标，aim 是 AIMS 的下标。held：用的是槽位里的那张。"""
    hand, nums = raw.cards[:, :N_HAND], raw.nums.clone()
    new = BECOMES[tarot[:, None], hand]
    new = new + _dead(new, raw).long()
    new = torch.where(tarot[:, None] == T["c_death"], hand.gather(1, SOURCE[aim][:, None]), new)
    new = torch.where(tarot[:, None] == T["c_hanged_man"], PAD, new)
    hand = torch.where(CHANGE[aim] > 0, new, hand)
    order = (hand == PAD).long().argsort(dim=1, stable=True)  # 被摧毁的空位挪到最后
    # Cerulean Bell 强制选中的牌。死神用在右边的牌上时会先把两张换位，标记也跟着走（game.rs 的 death）
    forced, pair = _num(raw, "forced").long(), BITS[aim]
    left = pair & -pair
    swapped = (forced & ~pair) | left * ((forced & pair) > 0) | (pair ^ left) * (forced >> SOURCE[aim] & 1)
    forced = (torch.where(tarot == T["c_death"], swapped, forced)[:, None] >> _SPOT & 1) * (hand != PAD)
    hand = hand.gather(1, order)
    nums[:, NUMS.index("n_hand")] = (hand != PAD).sum(1).float()
    nums[:, NUMS.index("forced")] = (forced.gather(1, order) << _SPOT).sum(1).float()
    if held:
        nums[torch.arange(len(nums), device=DEVICE), HELD.start + tarot] -= 1
        nums[:, NUMS.index("room")] += 1
    return Raw(torch.cat([hand, raw.cards[:, N_HAND:]], 1), nums)


def allowed(hand, tarot, forced):
    """hand：n × 8 的牌编号；tarot：n × k，-1 是没有；forced：必须选中的牌的掩码。返回 n × k × 目标 能不能用。
    比引擎少三类：选到暗牌的；把手牌摧毁光的；选了用完也不会变的牌（少选那张，效果一样）。"""
    dark = ((hand == HIDDEN).long() << _SPOT).sum(1)
    n, forced, t = (hand != PAD).sum(1)[:, None], forced.long()[:, None], tarot.clamp(min=0)
    fits = (BITS < (1 << n)) & ((BITS & dark[:, None]) == 0) & ((BITS & forced) == forced)
    same = (BECOMES[t[..., None], hand[:, None]] // 2 == hand[:, None] // 2).float() @ CHANGE.T > 0  # 编号的最低位是“失效”
    target = CHANGE.argmax(1)  # 死神只改一张
    copied = (hand[:, target] // 2 == hand[:, SOURCE] // 2)[:, None]
    death, gone = (tarot == T["c_death"])[..., None], (tarot == T["c_hanged_man"])[..., None]
    wasted = torch.where(death, copied, same & ~gone)
    return CAN[t] & (tarot >= 0)[..., None] & fits[:, None] & ~wasted & (~gone | (COUNT < n)[:, None])


def options(raw):
    """手里能用在牌上的塔罗牌，按编号取前两种，n × 2；没有的是 -1。"""
    held = (raw.nums[:, HELD] > 0) & _AIMED
    first = held.long().argsort(dim=1, descending=True, stable=True)[:, :N_USE]
    return torch.where(held.gather(1, first), first, -1)


def rows(raw, i):
    return Raw(raw.cards[i], raw.nums[i])


class Packed(NamedTuple):
    """一批出牌局面加上塔罗牌的前景，一行约 1 KB。展开成网络输入要 45 KB，所以样本这样存，用到哪批才展开哪批。"""

    cards: torch.Tensor
    nums: torch.Tensor
    use: torch.Tensor  # 见 encoding.Features
    can_use: torch.Tensor

    def open(self, draws=True):
        raw = Raw(self.cards.long(), self.nums)
        return (quick_features(raw) if draws else features(raw, draws))._replace(use=self.use, can_use=self.can_use)


def pack(raw):
    """手里有塔罗牌时，算出用掉每一种之后、这手牌一次最多能打多少分，和局面放在一起。"""
    tarot = options(raw)
    ok = allowed(raw.cards[:, :N_HAND], tarot, _num(raw, "forced"))
    can = ok.any(-1)
    if not can.any():
        return Packed(raw.cards.int(), raw.nums, raw.nums.new_zeros(*can.shape, USE_F), can)
    small = Raw(raw.cards[:, :N_HAND], raw.nums)
    row, slot, aim = ok.nonzero().unbind(1)
    best = _best(join(apply(rows(small, row), tarot[row, slot], aim), small))
    after = torch.zeros(2, *ok.shape, device=DEVICE)
    after[:, row, slot, aim] = best[:, : len(row)]
    (mean, sure), (mean0, sure0) = after.amax(-1), best[:, len(row) :, None]
    gap = (_num(raw, "target") - _num(raw, "chips"))[:, None].clamp(min=1)
    ratio = lambda s: (s / gap).clamp(max=1.5).expand_as(can)
    use = torch.stack([ratio(sure0), ratio(sure), (sure0 >= gap).expand_as(can).float(), (sure >= gap).float(), torch.log1p(mean) - torch.log1p(mean0)], -1)
    use = torch.cat([one_hot(tarot.clamp(min=0), len(TAROTS)).float(), use], -1) * can[..., None]
    return Packed(raw.cards.int(), raw.nums, use, can)


def look(raw, draws=True):
    """出牌网络的完整输入。"""
    return pack(raw).open(draws)


# 一次做完“展开、过网络”，采样和评估时用
decide = compiled(lambda x, net: net(features(Raw(x.cards.long(), x.nums))._replace(use=x.use, can_use=x.can_use)))


def join(a, b):
    """两批局面接成一批，免得分两次算。"""
    return Raw(*(torch.cat(x) for x in zip(a, b)))


def _split(raw, size):
    return (rows(raw, slice(i, i + size)) for i in range(0, len(raw.cards), size))


def _peak(cards, nums):
    raw = Raw(cards, nums)
    seen, valid = preview(cards, _num(raw, "n_hand"), rules(raw)), masks_within(_num(raw, "n_hand"), _num(raw, "forced")) & small_enough(raw)
    return torch.stack([torch.where(valid, s, 0.0).amax(1) for s in (seen.mean, seen.sure)])


# 采样时最费时间的一步，编译后快 3 到 6 倍，结果不变。每个进程第一次用到时要多花几秒编译
_quick = torch.compile(_peak, dynamic=True, options=FAITHFUL) if DEVICE.type == "cuda" else _peak


def _best(raw, size=4096):
    """一手牌一次最多能打多少分：期望的和保底的，2 × n。"""
    return torch.cat([_quick(*r) for r in _split(raw, size)], 1)


_value = compiled(lambda raw, net: net(features(raw)).value)


@torch.no_grad()
def worth(net, raw, size=1 << 14):
    """出牌网络觉得这些局面过关的机会。"""
    return torch.cat([_value(r, net) for r in _split(raw, size)])


@torch.no_grad()
def search(net, raw, tarot, heat=0.0, held=True):
    """往后看一步：给每个局面的每张塔罗牌（tarot，n × k，-1 是没有）挑目标。返回目标的下标和价值涨多少，没有合法目标的是 -1 和 0。

    heat 是训练时的随机程度：按 exp(价值 / heat) 抽，0 就是取最好的。0.01 的意思是，差 1 个百分点以内的目标都常会试到。
    """
    ok = allowed(raw.cards[:, :N_HAND], tarot, _num(raw, "forced"))
    row, k, aim = ok.nonzero().unbind(1)
    gain = torch.full(ok.shape, -1e9, device=DEVICE)
    value = worth(net, join(apply(rows(raw, row), tarot[row, k], aim, held), raw))
    gain[row, k, aim] = value[: len(row)] - value[len(row) :][row]
    noise = -torch.empty_like(gain).exponential_().log() * heat if heat else 0.0
    best = (gain + noise).argmax(-1)
    can = ok.any(-1)
    return torch.where(can, best, -1), torch.where(can, gain.gather(-1, best[..., None])[..., 0], 0.0)


def as_opening(obs):
    """拆塔罗包时发的 8 张牌，当成下一个盲注的首手来估价。只用公开信息；按没有 Boss 限制的大盲算。"""
    target = dict(zip(SLOTS, obs["targets"]))[obs["next_blind"]]
    return {**obs, "phase": "hand", "next_blind": "Big", "chips": 0, "target": target, "hands_left": obs["round_hands"],
            "discards_left": obs["round_discards"], "discard": [], "discard_hidden": 0, "mouth_hand": None, "eye_used": [], "forced": []}  # fmt: skip


def aim_packs(net, obs, heat=0.0):
    """拆开的塔罗包里每张牌最好用在哪里。返回每个局面的 [(目标或 None, 价值涨多少), …]，和包里的牌一一对应。"""
    most = max(len(o["pack"]) for o in obs)
    tarot = torch.tensor([[T[k] if k in AIMED else -1 for k in o["pack"]] + [-1] * (most - len(o["pack"])) for o in obs], device=DEVICE)
    aim, gain = (x.tolist() for x in search(net, encode([as_opening(o) for o in obs]), tarot, heat, held=False))
    return [[(AIMS[a] if a >= 0 else None, g) for a, g, _ in zip(aa, gg, o["pack"])] for aa, gg, o in zip(aim, gain, obs)]
