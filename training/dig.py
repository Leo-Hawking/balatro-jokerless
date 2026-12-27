"""两条手写规则，在显卡上成批算。策略自己学不会的招由它们来教，见 joint 的 --teach。

一、找蓝封（advise）。蓝封要在过关时留在手里，才给一张“最后打出的牌型”的星球牌。它在手里要占一个位置，所以不能一开始就留，要等准备好最后一击：
手里已经有一手主力牌型、打出去就能过关。这时候才做下面几件事，没准备好就完全照策略自己的意思打：
- 过关的那一手用主力牌型，并且尽量不把蓝封打出去（keep）。
- 先不过关，弃掉用不上的牌，换新牌进来找蓝封（seek）。策略练出来以后自己就会。
- 弃牌用完了，把用不上的牌当小牌打出去，照样能换新牌，留最后一次出牌过关（spend）。每多打一手少赚 1 元，所以找到的机会够大才打。
  策略给这个动作的概率常常只有千万分之一，等于从来没试过，再练也学不到，所以要先教。

二、抄强牌（copying）。叠了两种以上强化的牌、带蓝封的牌越多越值钱，手里有死神时：强牌进了手，马上拿死神去抄；还没进手，就先留着死神。
策略自己会把死神留很久，可是强牌进了手也不用，最后有三分之二抄了别的牌。
"""

import torch

from .encoding import C, CARDS, DEVICE, H, HIDDEN, LEVELS, MARKS, MASKS, N_DECK, N_HAND, N_SUB, NUMS, SUBS, TAROTS, TRIMS, at_boss, const, masks_within, preview, rules, small_enough
from .tarot import options

LUCK = 0.1  # 平均能换来这么多张蓝封，才值得多打一手小牌。多打一手少赚 1 元；主力牌型升一级远比 3 元的卖价值钱，实测 0.1 比 0、0.2 都好（开局送 2 张蓝封）
COSTLY = ("bl_hook", "bl_mouth", "bl_ox", "bl_tooth", "bl_fish")  # 这几个 Boss 下多打一手小牌会吃亏：随机弃牌、锁死牌型、没收钱、扣钱、补暗牌
DEATH = TAROTS.index("c_death")
_MANY = CARDS[:, MARKS.start : TRIMS.stop].sum(1)  # 一张牌上叠了几种：强化、版本、蜡封各算一种
_spots = range(N_HAND)
_MASK = const(MASKS, torch.long)
_INDEX = const([MASKS.index(m) if m in MASKS else -1 for m in range(1 << N_HAND)], torch.long)  # 选哪几张 → 第几种选法，空的和超过 5 张的是 -1
_FIRST = const([sum(1 << p for p in [p for p in _spots if m >> p & 1][:5]) for m in range(1 << N_HAND)], torch.long)  # 只留前 5 张
_SPOT = torch.arange(N_HAND, device=DEVICE)
_ORDER = torch.arange(N_SUB, device=DEVICE) / N_SUB / 2
_BIG = const([h not in ("High Card", "Pair", "Two Pair", "Three of a Kind") for h in H], torch.bool)


def main_hands(raw):
    """n × 12，哪些牌型算主力：等级最高的。并列时只算顺子以上的，刚开局大家都是 1 级，不能把对子也算进去。"""
    level = raw.nums[:, LEVELS]
    top = level == level.amax(1, keepdim=True)
    return torch.where((top & _BIG).any(1, keepdim=True), top & _BIG, top)


def sight(raw):
    """手牌的每一种选法：合不合法，打出去是什么牌型、多少分，是不是一定过关。"""
    num = lambda name: raw.nums[:, NUMS.index(name)]
    ok = masks_within(num("n_hand"), num("forced")) & small_enough(raw)
    seen = preview(raw.cards[:, :N_HAND], num("n_hand"), rules(raw))
    return ok, seen, ok & (seen.sure >= (num("target") - num("chips"))[:, None])


@torch.no_grad()
def advise(raw, act, keep=True, seek=True, spend=True, luck=LUCK):
    """raw：一批出牌局面；act：策略自己最想做的动作（前 218 个是出牌，再 218 个是弃牌，后面是用塔罗牌）。
    返回规则想改成的动作，没有意见的是 -1。keep、seek、spend 见文件开头。"""
    num = lambda name: raw.nums[:, NUMS.index(name)]
    ok, seen, beats = sight(raw)
    wins = beats & main_hands(raw).gather(1, seen.kind)  # 而且是主力牌型
    blue = C["blue"][raw.cards]
    mine, unseen, room = blue[:, :N_HAND], blue[:, N_HAND : N_HAND + N_DECK].sum(1), num("room")
    held, whole = (mine.long() << _SPOT).sum(1), (1 << num("n_hand").long()) - 1
    at = lambda table, i: table.gather(1, i.clamp(min=0)[:, None])[:, 0]
    fine = lambda i: (i >= 0) & at(ok, i)  # 这种选法合不合法
    sub = act % N_SUB
    rest = _INDEX[_MASK[sub] & ~held]  # 弃牌时把蓝封挑出来留下
    rest = torch.where(fine(rest), rest, sub) if keep else sub
    worth = torch.where(wins, torch.minimum(mine.sum(1, keepdim=True) - mine @ SUBS.T, room[:, None]), -1.0)  # 这样过关能留住几张，放不下的不算
    best = torch.where(at(worth, sub) == worth.amax(1), sub, (worth - _ORDER).argmax(1)) if keep else sub  # 最后一击，一样多时取排在前面的
    strike = at(wins, best)
    look = _INDEX[_FIRST[whole & ~(_MASK[best] | held)]]  # 用不上的牌，最多 5 张
    more = strike & (at(worth, best) < torch.minimum(room, mine.sum(1) + unseen)) & fine(look)  # 还能多留几张，也有牌可换
    toss = more & (num("discards") > 0)
    boss = torch.stack([at_boss(raw, b) for b in COSTLY]).any(0)
    boss |= at_boss(raw, "bl_eye") & (at(seen.kind, look) == at(seen.kind, best))  # 每种牌型只能打一次，不能把最后一击的牌型用掉
    found = SUBS[look.clamp(min=0)].sum(1) * unseen / num("n_unseen").clamp(min=1)  # 换这几张牌，平均能换来几张蓝封
    junk = more & (num("discards") == 0) & (unseen > 0) & (found >= luck) & (num("hands") > 1) & ~at(beats, look) & ~boss
    end = torch.where(at(worth, best) > 0, best, sub)  # 直接过关。一张蓝封也没留住，就随策略怎么打
    end = torch.where(junk, look, end) if spend else end
    end = torch.where(toss, N_SUB + look, end) if seek else end
    new = torch.where(act >= N_SUB, N_SUB + rest, torch.where(at(beats, sub), end, sub))
    return torch.where((act < 2 * N_SUB) & wins.any(1) & (mine.sum(1) + unseen > 0) & (room > 0) & (new != act), new, -1)


@torch.no_grad()
def copying(raw, joint, blue=True):
    """raw：一批出牌局面；joint：策略对每个动作的对数概率，最后两列是用掉槽位里的塔罗牌，抄哪张、变哪张另外由价值头挑。
    强牌是叠了两种以上强化的牌；blue 时带蓝封的也算，哪怕只有这一种。返回规则想改成的动作，没有意见的是 -1。"""
    act, last = joint.argmax(1), joint[:, 2 * N_SUB :]
    death = (options(raw) == DEATH) & (last > -1e8)
    strong = (_MANY[raw.cards] >= 2) | (C["blue"][raw.cards] > 0) & blue
    hand = strong[:, :N_HAND]
    here = hand.any(1) & (~hand & (raw.cards[:, :N_HAND] < HIDDEN)).any(1)  # 强牌和可以拿来改的牌都在手里
    use = 2 * N_SUB + death.long().argmax(1)
    wait = torch.cat([joint[:, : 2 * N_SUB], last.masked_fill(death, float("-inf"))], 1).argmax(1)
    new = torch.where(here, use, wait)
    return torch.where(death.any(1) & strong.any(1) & (new != act), new, -1)
