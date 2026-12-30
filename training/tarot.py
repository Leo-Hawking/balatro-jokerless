"""塔罗牌：每张能用在哪几张手牌上，用完之后手牌变成什么样，都在显卡上成批地算。

效果全部来自 tables/tarots.json 的配置，和引擎逐个对照过（tests/training/test_tarot.py）。
“往后看一步”就是把用完之后的局面交给出牌网络的价值头，看它觉得过关的机会变成多少，挑最好的目标。
"""

import itertools
from typing import NamedTuple

import numpy as np
import torch
from balatro_rl import ENHANCEMENTS, SUITS
from torch.utils._pytree import tree_map

from .encoding import (
    BOSS_KINDS, C, DEVICE, FAITHFUL, FIELDS, GRID, HELD, HIDDEN, HOLD, LAST_USED, N_HAND, N_HOLD, N_USE, NUMS, PAD, SLOTS, T, TAROTS, USE_F, WIDE,
    Raw, by_width, compiled, const, dark_rows, encode, features, guessed, masks_within, one_hot, preview, quick_features, reshaped, rows, rules, sense, settled, small_enough, table, width,
)  # fmt: skip
from .models import together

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

AIMS, N_AIMS, _low = [], {}, 0  # AIMS 直接就是引擎动作里的 targets。先列 8 张手牌以内的，再列更多的，所以手牌有几格就只看前几个，个数在 N_AIMS
for _w in GRID:
    AIMS += [m for m in range(1, 1 << _w) if m.bit_count() <= 3 and m >> _low]
    AIMS += [p for p in itertools.permutations(range(_w), 2) if max(p) >= _low]
    N_AIMS[_w], _low = len(AIMS), _w
_bits = [a if isinstance(a, int) else 1 << a[0] | 1 << a[1] for a in AIMS]
BITS = const(_bits, torch.long)
CHANGE = const([[(a if isinstance(a, int) else 1 << a[0]) >> i & 1 for i in range(WIDE)] for a in AIMS])  # 会被改掉的牌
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
_SPOT = torch.arange(WIDE, device=DEVICE)
_num = lambda raw, name: raw.nums[:, NUMS.index(name)]


def _dead(card, raw):
    """改过的牌在当前盲注下是不是失效（blind.lua:624）。"""
    boss, on = _num(raw, "boss")[:, None], _num(raw, "slot")[:, None] == SLOTS["Boss"]
    named = _num(raw, "boss_suit").long()[:, None]
    suit = (named >= 0) & (C["stone"][card] == 0) & (_WILD[card] | (C["suit"][card] == named))
    is_boss = lambda key: boss == BOSS_KINDS.index(key)
    return on & (suit | (is_boss("bl_plant") & _FACE[card]) | (is_boss("bl_pillar") & (C["played"][card] > 0)))


def apply(raw, tarot, aim, held=True) -> Raw:
    """每一行用掉一张塔罗牌之后的局面。tarot 是 TAROTS 的下标，aim 是 AIMS 的下标。
    held：用的是槽位里的那张；也可以一行写一个，是槽位里少掉哪一张（-1 是不少，比如包里的牌），愚者变成别的牌再用时，少掉的是愚者。"""
    w = width(raw.cards)
    hand, nums, spot = raw.cards[:, :w], raw.nums.clone(), _SPOT[:w]
    new = BECOMES[tarot[:, None], hand]
    new = new + _dead(new, raw).long()
    new = torch.where(tarot[:, None] == T["c_death"], hand.gather(1, SOURCE[aim][:, None]), new)
    new = torch.where(tarot[:, None] == T["c_hanged_man"], PAD, new)
    hand = torch.where(CHANGE[aim, :w] > 0, new, hand)
    order = (hand == PAD).long().argsort(dim=1, stable=True)  # 被摧毁的空位挪到最后
    # Cerulean Bell 强制选中的牌。死神用在右边的牌上时会先把两张换位，标记也跟着走（game.rs 的 death）
    forced, pair = _num(raw, "forced").long(), BITS[aim]
    left = pair & -pair
    swapped = (forced & ~pair) | left * ((forced & pair) > 0) | (pair ^ left) * (forced >> SOURCE[aim] & 1)
    forced = (torch.where(tarot == T["c_death"], swapped, forced)[:, None] >> spot & 1) * (hand != PAD)
    hand = hand.gather(1, order)
    nums[:, NUMS.index("n_hand")] = (hand != PAD).sum(1).float()
    nums[:, NUMS.index("forced")] = (forced.gather(1, order) << spot).sum(1).float()
    if isinstance(held, torch.Tensor):
        gone = held >= 0
        nums[torch.arange(len(nums), device=DEVICE), HELD.start + held.clamp(min=0)] -= gone.float()
        nums[:, NUMS.index("room")] += gone.float()
    elif held:
        nums[torch.arange(len(nums), device=DEVICE), HELD.start + tarot] -= 1
        nums[:, NUMS.index("room")] += 1
    if merged(raw):  # 合成一个网络时，每个槽位单独记着：少掉的那张清空（有两张一样的只清一张），最近用过的换成它
        out = held if isinstance(held, torch.Tensor) else tarot if held else torch.full_like(tarot, -1)
        slots = nums[:, HOLD].unflatten(1, (N_HOLD, -1))
        mine = (slots[..., 0] == out[:, None] + 1) & (out >= 0)[:, None]
        nums[:, HOLD] = torch.where((mine & (mine.long().cumsum(1) == 1))[..., None], 0.0, slots).flatten(1)
        nums[:, LAST_USED] = tarot + 1.0
    return Raw(torch.cat([hand, raw.cards[:, w:]], 1), nums, raw.maybe)


def allowed(hand, tarot, forced):
    """hand：n × 8 的牌编号；tarot：n × k，-1 是没有；forced：必须选中的牌的掩码。返回 n × k × 目标 能不能用。
    比引擎少三类：选到暗牌的；把手牌摧毁光的；选了用完也不会变的牌（少选那张，效果一样）。"""
    w = hand.shape[1]
    some = slice(N_AIMS[w])
    bits, change, source, count = BITS[some], CHANGE[some, :w], SOURCE[some], COUNT[some]
    dark = ((hand == HIDDEN).long() << _SPOT[:w]).sum(1)
    n, forced, t = (hand != PAD).sum(1)[:, None], forced.long()[:, None], tarot.clamp(min=0)
    fits = (bits < (1 << n)) & ((bits & dark[:, None]) == 0) & ((bits & forced) == forced)
    same = (BECOMES[t[..., None], hand[:, None]] // 2 == hand[:, None] // 2).float() @ change.T > 0  # 编号的最低位是“失效”
    target = change.argmax(1)  # 死神只改一张
    copied = (hand[:, target] // 2 == hand[:, source] // 2)[:, None]
    death, gone = (tarot == T["c_death"])[..., None], (tarot == T["c_hanged_man"])[..., None]
    wasted = torch.where(death, copied, same & ~gone)
    return CAN[t][..., some] & (tarot >= 0)[..., None] & fits[:, None] & ~wasted & (~gone | (count < n)[:, None])


def merged(raw):
    """这些局面是不是给合成一个的网络看的（onenet.py）。那种 nums 后面多带三段，见 encoding.HOLD。"""
    return raw.nums.shape[1] > HOLD.start


def options(raw):
    """手里能用在牌上的塔罗牌，按编号取前两种，n × 2；没有的是 -1。合成一个网络时取前三种。"""
    held = (raw.nums[:, HELD] > 0) & _AIMED
    first = held.long().argsort(dim=1, descending=True, stable=True)[:, : N_HOLD if merged(raw) else N_USE]
    return torch.where(held.gather(1, first), first, -1)


class Packed(NamedTuple):
    """一批出牌局面加上塔罗牌的前景，一行约 2 KB。展开成网络输入要 50 KB，所以样本这样存，用到哪批才展开哪批。"""

    cards: torch.Tensor
    nums: torch.Tensor
    use: torch.Tensor  # 见 encoding.Features
    can_use: torch.Tensor
    maybe: torch.Tensor | None = None

    def raw(self):
        return Raw(self.cards.long(), self.nums, self.maybe)

    def open(self, draws=True):
        return dressed(self.raw(), sense(self.raw()) if draws else features(self.raw(), draws), self.use, self.can_use)

    def parts(self):
        """按手牌张数拆开，见 encoding.by_width。"""
        return [(i, self if i is None else Packed(x.cards, x.nums, self.use[i], self.can_use[i], x.maybe)) for i, x in by_width(self.raw())]

    def wide(self):
        """手牌一律写成 12 格，攒样本时好放在一起。"""
        cards, maybe = reshaped(self.cards, self.maybe, WIDE)
        return self._replace(cards=cards, maybe=maybe)


def dressed(raw, seen, use, can):
    """展开好的局面配上塔罗牌的前景，就是出牌网络的完整输入。合成一个的网络看的东西更多，见 onenet.scene。"""
    if not merged(raw):
        return seen._replace(use=use, can_use=can)
    from .onenet import scene  # onenet 要用到这个文件，只能到这里才导入

    return scene(raw, seen, use, can)


def pack(raw):
    """手里有塔罗牌时，算出用掉每一种之后、这手牌一次最多能打多少分，和局面放在一起。"""
    parts = by_width(raw)
    if len(parts) == 1:
        use, can = _prospects(parts[0][1])
    else:
        use, can = nothing(raw)
        for i, part in parts:
            use[i], can[i] = _prospects(part)
    return Packed(raw.cards.int(), raw.nums, use, can, raw.maybe)


def nothing(raw):
    """空的前景：看不了、或者用不着看的时候给它。"""
    k = N_HOLD if merged(raw) else N_USE
    return raw.nums.new_zeros(len(raw.cards), k, USE_F), torch.zeros(len(raw.cards), k, dtype=torch.bool, device=DEVICE)


def _prospects(raw):
    """用掉手里每种塔罗牌的前景（见 encoding.Features 的 use）和能不能用。这一批的手牌格数要一样。"""
    tarot = options(raw)
    ok = allowed(raw.cards[:, : width(raw.cards)], tarot, _num(raw, "forced"))
    can = ok.any(-1)
    if not can.any():
        return raw.nums.new_zeros(*can.shape, USE_F), can
    small = Raw(raw.cards[:, : width(raw.cards)], raw.nums[:, : HOLD.start])
    row, slot, aim = ok.nonzero().unbind(1)
    best = _best(join(apply(rows(small, row), tarot[row, slot], aim), small))
    after = torch.zeros(2, *ok.shape, device=DEVICE)
    after[:, row, slot, aim] = best[:, : len(row)]
    (mean, sure), (mean0, sure0) = after.amax(-1), best[:, len(row) :, None]
    gap = (_num(raw, "target") - _num(raw, "chips"))[:, None].clamp(min=1)
    ratio = lambda s: (s / gap).clamp(max=1.5).expand_as(can)
    use = torch.stack([ratio(sure0), ratio(sure), (sure0 >= gap).expand_as(can).float(), (sure >= gap).float(), torch.log1p(mean) - torch.log1p(mean0)], -1)
    return torch.cat([one_hot(tarot.clamp(min=0), len(TAROTS)).float(), use], -1) * can[..., None], can


def look(raw, draws=True):
    """出牌网络的完整输入。"""
    return pack(raw).open(draws)


_decide = compiled(lambda x, net: net(features(Raw(x.cards.long(), x.nums))._replace(use=x.use, can_use=x.can_use)))
_decide_one = compiled(lambda x, net: net(dressed(Raw(x.cards.long(), x.nums), features(Raw(x.cards.long(), x.nums)), x.use, x.can_use)))  # 合成一个的网络另编一份：一个函数最多留 8 种尺寸
_judge = compiled(lambda x, net: net(x))
_judge_one = compiled(lambda scene_, net: net(scene_))


def decide(x, net):
    """一次做完“展开、过网络”，采样和评估时用。手里有暗牌的那些局面另外算，见 encoding.guessed；手牌超过 8 张的也另外算，那种局面很少，不专门编译。"""
    return together([(i, _narrow(part, net) if width(part.cards) == N_HAND else _slow(part, net)) for i, part in x.parts()])


def _slow(x, net, size=128):
    size = 24 if width(x.cards) > 12 else size  # 16 张时有 6,884 种选法，一次少算几个局面
    outs = [net(type(x)(*(None if f is None else f[i : i + size] for f in x)).open()) for i in range(0, len(x.cards), size)]
    return tree_map(lambda *xs: None if xs[0] is None else torch.cat(xs), *outs)


def _narrow(x, net):
    out, raw = (_decide_one if merged(x) else _decide)(x._replace(maybe=None), net), x.raw()
    if not len(i := dark_rows(raw)):
        return out
    dark = (_judge_one if merged(x) else _judge)(dressed(rows(raw, i), guessed(rows(raw, i)), x.use[i], x.can_use[i]), net)
    return tree_map(lambda a, b: None if a is None else a.index_copy(0, i, b), out, dark)


def join(a, b):
    """两批局面接成一批，免得分两次算。"""
    return Raw(torch.cat([a.cards, b.cards]), torch.cat([a.nums, b.nums]))


def _split(raw, size):
    return (rows(raw, slice(i, i + size)) for i in range(0, len(raw.cards), size))


def _peak(cards, nums):
    raw = Raw(cards, nums)
    seen, valid = preview(cards, _num(raw, "n_hand"), rules(raw)), masks_within(_num(raw, "n_hand"), _num(raw, "forced"), width(cards)) & small_enough(raw)
    return torch.stack([torch.where(valid, s, 0.0).amax(1) for s in (seen.mean, seen.sure)])


# 采样时最费时间的一步，编译后快 3 到 6 倍，结果不变。每个进程第一次用到时要多花几秒编译
_quick = torch.compile(_peak, dynamic=True, options=FAITHFUL) if DEVICE.type == "cuda" else _peak


def _best(raw, size=4096):
    """一手牌一次最多能打多少分：期望的和保底的，2 × n。"""
    if (w := width(raw.cards)) > N_HAND:
        return torch.cat([_peak(r.cards, r.nums) for r in _split(raw, size // (8 if w <= 12 else 64))], 1)
    return torch.cat([_quick(r.cards, r.nums) for r in _split(raw, size)], 1)


_value = compiled(lambda raw, net: net(features(raw)).value)
_value_one = compiled(lambda raw, net: net(dressed(raw, features(raw), *nothing(raw))).value)


@torch.no_grad()
def worth(net, raw, size=1 << 12):
    """出牌网络觉得这些局面过关的机会。暗牌按居中的猜法算。一批 4,096 个：108 万参数的网络算 16,384 个，光一层中间结果就要 3.6 GB 显存。"""
    room = lambda w: 512 if w <= 10 else 128 if w <= 12 else 24  # 编译过的一次最少算 256 行，分得太碎反而慢：9、10 张手牌往后看两步时，时间几乎全花在这里
    wide = lambda x: [net(dressed(r, quick_features(r), *nothing(r))).value for r in _split(settled(x), room(width(x.cards)))]
    fast = _value_one if merged(raw) else _value
    parts = [(i, torch.cat([fast(r, net) for r in _split(settled(x), size)] if width(x.cards) == N_HAND else wide(x))) for i, x in by_width(raw)]
    return parts[0][1] if parts[0][0] is None else torch.cat([v for _, v in parts])[torch.cat([i for i, _ in parts]).argsort()]


CHAIN = 8  # 往后看两步时，第一步只从估得最高的几处接着看。只选一张的塔罗牌正好全看到


def _onward(net, raw, tarot, gain, held, pairs, size=2048):
    """往后看两步：先用第 k 张，再接着用 pairs 里连得上的一张，两步一共涨多少写回第一步的目标上，比只用第一张高才写。
    只看一步的话，“先贴玻璃”估出来是亏的：它看不到包里的死神还能照着抄。"""
    i, k = (pairs.any(-1) & (gain > -1e8).any(-1)).nonzero().unbind(1)
    if not len(i):
        return gain
    first, aim = gain[i, k].topk(min(CHAIN, gain.shape[-1]), -1)
    m, j = (first > -1e8).nonzero().unbind(1)
    i, k, aim, each, best = i[m], k[m], aim[m, j], isinstance(held, torch.Tensor), []
    for r, q, a in zip(i.split(size), k.split(size), aim.split(size)):  # 几千个包一起拆的时候，一次全看下去显存放不下
        mid = apply(rows(raw, r), tarot[r, q], a, held[r, q] if each else held)
        then, more = search(net, mid, torch.where(pairs[r, q], tarot[r], -1), held=held[r] if each else held)
        best.append(torch.where(then >= 0, more, 0.0).amax(1).clamp(min=0))
    gain[i, k, aim] += torch.cat(best)
    return gain


@torch.no_grad()
def search(net, raw, tarot, heat=0.0, held=True, pairs=None):
    """往后看一步：给每个局面的每张塔罗牌（tarot，n × k，-1 是没有）挑目标。返回目标的下标和价值涨多少，没有合法目标的是 -1 和 0。

    heat 是训练时的随机程度：按 exp(价值 / heat) 抽，0 就是取最好的。0.01 的意思是，差 1 个百分点以内的目标都常会试到。
    held 见 apply，每张牌不一样时写成 n × k。
    pairs 是 n × k × k，先用第二维那张以后，还能不能接着用第三维那张。能的话往后看两步，见 _onward；不给就只看一步。
    """
    parts, each = by_width(raw), isinstance(held, torch.Tensor)
    if len(parts) > 1 or width(parts[0][1].cards) < width(raw.cards):  # 手牌格数不同的，分开挑
        aim, gain = torch.full(tarot.shape, -1, device=DEVICE), torch.zeros(tarot.shape, device=DEVICE)
        for i, part in parts:
            aim[i], gain[i] = search(net, part, tarot[i], heat, held[i] if each else held, None if pairs is None else pairs[i])
        return aim, gain
    ok, raw = allowed(raw.cards[:, : width(raw.cards)], tarot, _num(raw, "forced")), settled(raw)
    row, k, aim = ok.nonzero().unbind(1)
    gain = torch.full(ok.shape, -1e9, device=DEVICE)
    value = worth(net, join(apply(rows(raw, row), tarot[row, k], aim, held[row, k] if each else held), raw))
    gain[row, k, aim] = value[: len(row)] - value[len(row) :][row]
    if pairs is not None:
        gain = _onward(net, raw, tarot, gain, held, pairs)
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
