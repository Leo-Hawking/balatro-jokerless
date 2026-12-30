"""幻灵包和标准包拆开以后，每张牌值多少：用出牌网络的价值头往后看一步。

幻灵牌只有幻灵包里有，拿了当场就用。拆包时会发一手牌，有六种要从里面选一张：四种蜡封、光环（随机版本）、神秘生物（复制两张）。
和塔罗包一样往后看一步：把用完之后的牌当成下一个盲注的首手，问出牌网络的价值头涨了多少，挑涨得最多的那张。
另外六种不用选、结果随机（符印、占卜、火祭、使魔、严峻、咒语），值不值得拿由商店网络按牌名自己学。
灵质、妖法、生命十字章都要靠小丑牌，在这个挑战里没有用。效果和引擎逐张对照过（tests/training/test_spectral.py）。

标准包里是游戏牌，拿了就加进牌组。拆包时不发手牌，所以自己从牌组里随机发几手，看牌组里多这一张时价值平均涨多少。
"""

import numpy as np
import torch
from balatro_rl import EDITIONS, SEALS

from .encoding import DEVICE, WIDE, digits, table, upload
from .tarot import AIMS, as_opening, worth

_config = {t["key"]: t["config"] for t in table("spectrals")}
SEAL = {k: c["extra"] for k, c in _config.items() if c.get("extra") in SEALS}  # 哪张加哪种蜡封
CHOSEN = [*SEAL, "c_aura", "c_cryptid"]  # 要选一张手牌的
GROW = {"c_cryptid": 2, "c_familiar": 2, "c_grim": 1, "c_incantation": 3}  # 牌组会多几张
RANDOM = ["c_sigil", "c_ouija", "c_immolate", "c_familiar", "c_grim", "c_incantation"]
GHOSTS = CHOSEN + RANDOM
SPECTRAL = {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == "Spectral"}  # 几张、选几张
MOST = max(p["config"]["extra"] for p in table("boosters") if p["kind"] in ("Spectral", "Standard"))  # 最大的包有几张
SHELF_AT, SHELF_MOST = 8, 8 + 4  # 货架上第 i 张“买下留着”排在商店网络的第 8 + i 格，见 shopnet.BUY_AT。估价的结果也按这个次序排
DEALS = 3  # 标准包估价时发几手取平均
AURA = dict(zip(EDITIONS, (0.5, 0.35, 0.15)))  # 光环给每种版本的机会（common_events.lua 的 poll_edition，必出、没有负片）
SINGLE = np.array([AIMS.index(1 << j) for j in range(WIDE)])  # 只选第 j 张，在 AIMS 里是第几个
assert list(AURA) == ["foil", "holo", "polychrome"]


def changed(now, key, j):
    """把 key 用在第 j 张手牌上之后的几种可能：[(机会, 局面)]。用了也不变的返回空。"""
    c = now["hand"][j]
    swap = lambda new: {**now, "hand": [*now["hand"][:j], new, *now["hand"][j + 1 :]]}
    if key in SEAL:
        return [(1.0, swap((*c[:4], SEAL[key], *c[5:])))] if c[4] != SEAL[key] else []
    if key == "c_aura":
        return [(p, swap((*c[:3], e, *c[4:]))) for e, p in AURA.items()] if c[3] is None else []
    return [(1.0, {**now, "unseen": [*now["unseen"], c, c], "deck_count": now["deck_count"] + 2})]


def loose(obs):
    """能加进牌组的游戏牌：[(商店网络的第几格, 牌)]。拆开的标准包里的，或者买了魔术以后摆在货架上的。"""
    if obs["phase"] == "standard_pack":
        return list(enumerate(obs["pack"]))
    return [(SHELF_AT + i, c) for i, (c, _) in enumerate(obs["shop"]) if isinstance(c, tuple)] if obs["phase"] == "shop" else []


def to_try(obs):
    """这个局面里有没有要挨个试一遍才知道值多少的牌：幻灵牌（买了预兆球以后塔罗包里也有），能加进牌组的游戏牌。"""
    return obs["phase"] == "spectral_pack" or obs["phase"] == "tarot_pack" and any(k in CHOSEN for k in obs["pack"]) or bool(loose(obs))


def joined(obs):
    """标准包里、货架上的游戏牌，每张加进牌组以后的样子。返回的内容和 trials 一样，只是不用选手牌，手里第几张写成 -1。
    每张牌都用同样的几手牌来比，差出来的才是它的功劳。发哪几手由局面决定，同一个局面每次算都一样。"""
    deck, spots, after = [c for zone in ("hand", "unseen", "discard") for c in obs[zone]], [], []
    rng = np.random.default_rng([obs["round"], int(max(obs["dollars"], 0)), len(deck)])
    for _ in range(DEALS):
        order, n = rng.permutation(len(deck)).tolist(), min(obs["hand_size"], WIDE)
        rest = [deck[i] for i in order[n:]]
        now = {**as_opening(obs), "hand": [deck[i] for i in order[:n]], "unseen": rest, "deck_count": len(rest)}
        spots += [(-1, 0, 1 / DEALS)] + [(i, -1, 1 / DEALS) for i, _ in loose(obs)]
        after += [now] + [{**now, "unseen": [*rest, c], "deck_count": len(rest) + 1} for _, c in loose(obs)]
    return spots, after


def dealt(obs):
    """拆塔罗包、幻灵包时发的牌，当成下一个盲注的首手，见 as_opening。大的幻灵包能拿两张，第一张加的牌会让手牌变多；超过网络看得下的张数时，多的算回牌库，只在前面的里选。"""
    now = as_opening(obs)
    more = now["hand"][WIDE:]
    return now | {"hand": now["hand"][:WIDE], "unseen": now["unseen"] + more, "deck_count": now["deck_count"] + len(more)} if more else now


def trials(obs):
    """拆开的幻灵包里，每张要选目标的牌挨个试一遍。返回 (包里第几张, 手里第几张, 机会) 和对应的局面，第一行是还没用时的样子，写成 -1。
    能加进牌组的游戏牌见 joined。"""
    if loose(obs):
        return joined(obs)
    now = dealt(obs)
    spots, after = [(-1, 0, 1.0)], [now]
    for i, key in enumerate(obs["pack"]):
        for j in range(len(now["hand"])) if key in CHOSEN else ():
            for p, new in changed(now, key, j):
                spots.append((i, j, p))
                after.append(new)
    return spots, after


def choose(net, raw, owner, spots, n, heat=0.0):
    """给 n 个幻灵包、标准包里的牌估价，要选目标的顺便挑目标。raw、owner、spots 一行一种试用结果：局面、属于第几个包、见 trials。
    返回 n × MOST 的目标（AIMS 的下标，不用选或者没得选的是 -1）和价值涨多少，货架上也有游戏牌时是 n × SHELF_MOST。heat 见 tarot.search。"""
    owner, card, spot = owner.astype(int), spots[:, 0].astype(int), spots[:, 1].astype(int)
    most = SHELF_MOST if (card >= MOST).any() else MOST
    value, there = np.zeros((n, most + 1, WIDE)), np.zeros((n, most + 1, WIDE), bool)
    np.add.at(value, (owner, card, spot), worth(net, raw).cpu().numpy() * spots[:, 2])  # 第 -1 列放还没用时的价值
    there[owner, card, spot] = True
    gain = np.where(there[:, :most], value[:, :most] - value[:, -1, :1, None], -np.inf)
    noise = -torch.empty(gain.shape, device=DEVICE).exponential_().log().cpu().numpy() * heat if heat else 0.0
    best = (gain + noise).argmax(-1)
    can, whole = there[:, :most].any(-1), np.zeros((n, most), bool)
    whole[owner[spot < 0], card[spot < 0]] = True  # 加进牌组的，不用选手牌
    return np.where(can & ~whole, SINGLE[best], -1), np.where(can, np.take_along_axis(gain, best[..., None], -1)[..., 0], 0.0)


def aim_ghosts(net, obs, heat=0.0):
    """和 tarot.aim_packs 一样，给一批拆开的幻灵包、标准包用：每个包返回 [(目标或 None, 价值涨多少), …]。"""
    tried = [trials(o) for o in obs]
    owner, spots = np.repeat(np.arange(len(obs)), [len(s) for s, _ in tried]), np.array([s for some, _ in tried for s in some], float)
    aim, gain = choose(net, upload(*digits([a for _, some in tried for a in some])), owner, spots, len(obs), heat)
    return [[(AIMS[a] if a >= 0 else None, float(g)) for a, g, _ in zip(aa, gg, o["pack"])] for aa, gg, o in zip(aim.tolist(), gain, obs)]
