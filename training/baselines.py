"""固定出牌规则（training-plan 00、04b）。只用公开预览，不训练。"""

from collections import Counter

import torch
from balatro_rl import SUITS

from .encoding import MASKS, N_HAND, NUMS, SIZE, H, encode, preview, rules

_SIZE = SIZE.long()
_MASK = torch.as_tensor(MASKS, device=SIZE.device)
_INDEX = {m: i for i, m in enumerate(MASKS)}


def best_play(raw):
    """最高确定分的出法，同分多出牌，再同取最小掩码。返回 MASKS 下标、得分和牌型。"""
    n_hand = raw.nums[:, NUMS.index("n_hand")]
    seen = preview(raw.cards[:, :N_HAND], n_hand, rules(raw))
    valid = _MASK < (1 << n_hand.long())[:, None]
    key = (seen.sure.long() * 8 + _SIZE) * 256 + 255 - _MASK
    best = torch.where(valid, key, -1).argmax(1)
    return best, seen.sure.gather(1, best[:, None])[:, 0], seen.kind.gather(1, best[:, None])[:, 0]


def rule(use_discard):
    """use_discard=False 是 G1，True 是 G2：最高分不足 min(150, 缺分) 时弃掉主花色以外的牌，至多 5 张。只用于第一底注。"""

    @torch.no_grad()
    def choose(obs):
        best, score, _ = best_play(encode(obs))
        kinds, subs = [], best.tolist()
        for i, (o, s) in enumerate(zip(obs, score.tolist())):
            junk = []
            if use_discard and o["discards_left"] and s < min(150, o["target"] - o["chips"]):
                suits = Counter(c[0] for c in o["hand"] if not c[6])
                if suits:
                    main = suits.most_common(1)[0][0]  # 并列取手牌里先出现的
                    junk = [j for j, c in enumerate(o["hand"]) if c[0] != main or c[6]][-5:]
            kinds.append(int(bool(junk)))
            if junk:
                subs[i] = _INDEX[sum(1 << j for j in junk)]
        return kinds, subs

    return choose


@torch.no_grad()
def chase(obs):
    """追同花，各底注通用：能过关或已有同花以上就出最高分，否则弃掉主花色以外的牌（暗牌也弃），先弃点数小的。"""
    best, score, kind = best_play(encode(obs))
    kinds, subs = [], best.tolist()
    fits = lambda c, s: bool(c) and not c[6] and c[2] != "m_stone" and (c[0] == s or c[2] == "m_wild")
    for i, (o, s, k) in enumerate(zip(obs, score.tolist(), kind.tolist())):
        junk, hand = [], o["hand"]
        if o["discards_left"] > 0 and o["chips"] + s < o["target"] and k > H["Flush"]:  # HANDS 从大到小排
            main = max(SUITS, key=lambda s: sum(fits(c, s) for c in hand))
            junk = sorted((j for j, c in enumerate(hand) if not fits(c, main)), key=lambda j: hand[j][1] if hand[j] else 0)[:5]
        kinds.append(int(bool(junk)))
        if junk:
            subs[i] = _INDEX[sum(1 << j for j in junk)]
    return kinds, subs


def uniform(rng):
    """随机：先等概率选出牌或弃牌，再等概率选子集。"""

    def choose(obs):
        kinds = [rng.randrange(2) if o["discards_left"] else 0 for o in obs]
        fits = [sum(m < 1 << len(o["hand"]) for m in MASKS) for o in obs]  # MASKS 升序，合法的排在前面
        return kinds, [rng.randrange(n) for n in fits]

    return choose
