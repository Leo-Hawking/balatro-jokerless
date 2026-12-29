"""每局的牌组从开局到最后被改成了什么样：照存好的动作记录逐步重放，记下每一次改动。不训练，不用显卡。

    python -m training.studies.remade trace      # confirm8、vote 里存好的约 7 万局全部重放，存成 data/training/remade/*.npz。追踪过的跳过
    python -m training.studies.remade glance     # 每组抽 200 局通关的，看塔罗牌在卡包里、货架上见到了拿几成，买不买得起，存成 glance.json。约 20 秒

每组对局存五张表：
decks   局 × 9 × 牌组张数：第 1 到第 8 底注第一次选盲注时的整副牌，最后一份是打完时的。牌写成编号，见 number。没走到的底注全是 NONE
moves   每一次改动一行：局、底注、是不是战斗中、谁改的、改前、改后、改前和改后的花色当时在牌组里排第几多。删掉的没有改后，加进来的没有改前
aims    每次自己选目标一行：局、底注、谁、选中的（位掩码；死神是被盖掉的那张）、死神照着抄第几张、当时手里的 12 张
offers  卡包里、货架上每张能改牌组的牌一行：局、底注、是不是货架、是什么、它的花色排第几多、拿了没有。标准包里的牌，“是什么”写成 CARD，另记编号
hands   局 × 9 × 牌型：第 0 到第 8 底注，每种牌型打出的分占目标分的几成，一手最多算 1
"""

import argparse
import gzip
import json
import multiprocessing
import pickle
from collections import Counter

import numpy as np
from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env

from .. import vote
from ..ante_two import DATA
from ..encoding import N_DECK, TAROTS
from ..replay import item_of
from ..spectral import GHOSTS
from ..tarot import EFFECT
from . import confirm_curve
from .journey import whole_deck

OUT = DATA / "remade"
NONE = 65535
ITEMS = [*TAROTS, *GHOSTS, "standard", "glass"]  # 谁改的：塔罗牌、幻灵牌、从标准包拿的（有优惠券“魔术”时从货架买的也算）、玻璃牌自己碎了
CARD = len(ITEMS)
WHO = {k: i for i, k in enumerate(ITEMS)}
FIGHTS = ("hand",)
# 改前改后的两张牌靠哪几项相同来配对（花色、点数、强化、版本、蜡封的下标）
PAIR = {"enhance": (0, 1, 3, 4), "suit": (1, 2, 3, 4), "strength": (0, 2, 3, 4), "death": (), "seal": (0, 1, 2, 3), "aura": (0, 1, 2, 4), "c_sigil": (1, 2, 3, 4), "c_ouija": (0, 2, 3, 4)}
CHANGERS = {k for k in TAROTS if EFFECT[k][3]} | set(GHOSTS)  # 能改牌组的消耗牌
GROUPS = {"起点": confirm_curve.START, "现在": confirm_curve.PLAIN, "1.5 倍": confirm_curve.STEEP}


def number(c):
    """一张牌 → 编号：点数、花色、强化、版本、蜡封依次进位。取回来见 parts。"""
    at = lambda names, x: names.index(x) + 1 if x else 0
    return c[1] - 2 + 13 * (SUITS.index(c[0]) + 4 * (at(ENHANCEMENTS, c[2]) + 9 * (at(EDITIONS, c[3]) + 4 * at(SEALS, c[4]))))


def parts(x):
    """编号 → (点数, 花色, 强化, 版本, 蜡封)，后三样 0 是没有。x 是 numpy 数组。"""
    x = np.asarray(x).astype(np.int64)
    return x % 13 + 2, x // 13 % 4, x // 52 % 9, x // 468 % 4, x // 1872 % 5


STONE = ENHANCEMENTS.index("m_stone") + 1


def places(deck):
    """每种花色按张数排第几多。石头牌不算，万能牌只算它印着的花色。"""
    n = Counter(c[0] for c in deck if c[2] != "m_stone")
    order = sorted(range(4), key=lambda s: (-n[SUITS[s]], s))
    return {SUITS[s]: i for i, s in enumerate(order)}


def kind_of(item):
    return EFFECT[item][0] if item in EFFECT else "seal" if item in ("c_talisman", "c_deja_vu", "c_trance", "c_medium") else "aura" if item == "c_aura" else item


def follow(job):
    """一局 → (decks, moves, aims, offers, hands)。"""
    game, root, log = job
    env, decks, hands = Env(root), np.full((9, N_DECK), NONE, np.uint16), np.zeros((9, len(HANDS)), np.float32)
    moves, aims, offers, shelf = [], [], [], []
    bare = lambda c: tuple(c[:5])
    for action in log:
        obs, kind = env.observe(), action[0]
        a = max(obs["ante"], 0)
        if obs["phase"] == "blind_select" and a > 0 and decks[a - 1, 0] == NONE:
            whole = [number(c) for c in whole_deck(obs)][:N_DECK]
            decks[a - 1, : len(whole)] = whole
        item = item_of(obs, action)
        changing = isinstance(item, tuple) and kind in ("pick", "buy_card") or item in CHANGERS and kind in ("use", "pick", "buy_and_use")
        look = obs["phase"] in ("tarot_pack", "spectral_pack", "standard_pack") or obs["phase"] == "shop"
        if look or changing:
            deck = [bare(c) for c in whole_deck(obs)]
            place = places(deck)
        if obs["phase"] in ("tarot_pack", "spectral_pack", "standard_pack"):
            for i, x in enumerate(obs["pack"]):
                took = kind == "pick" and action[1] == i
                if kind == "pick" and not took and obs["pack_choices"] > 1:
                    continue  # 还能再拿，留到最后一次再算没拿
                if isinstance(x, tuple):
                    offers.append((game, a, 0, CARD, place[x[0]] if x[2] != "m_stone" else 9, took, number(x)))
                elif x in CHANGERS:
                    offers.append((game, a, 0, WHO[x], place[SUITS[EFFECT[x][1]]] if kind_of(x) == "suit" else 9, took, NONE))
        elif obs["phase"] == "shop":
            here = [x for x, _ in obs["shop"]]
            took = here[action[1]] if kind in ("buy_card", "buy_and_use") else None
            fresh = Counter(here) - Counter(shelf)
            for x in fresh.elements():
                if x in CHANGERS:
                    offers.append((game, a, 1, WHO[x], place[SUITS[EFFECT[x][1]]] if kind_of(x) == "suit" else 9, False, NONE))
            if took in CHANGERS:  # 买下的那张：把它上架时那一行改成拿了
                for k in range(len(offers) - 1, -1, -1):
                    if offers[k][2] == 1 and offers[k][3] == WHO[took] and not offers[k][5]:
                        offers[k] = (*offers[k][:5], True, NONE)
                        break
            shelf = [] if kind == "leave_shop" else here
        aim = action[2] if len(action) > 2 else None
        if changing and aim is not None:
            hand = [number(c) if c else NONE for c in obs["hand"]][:12]
            chosen, copy = (1 << aim[0], aim[1]) if isinstance(aim, tuple) else (aim, -1)
            aims.append((game, a, WHO[item], chosen, copy, *hand, *[NONE] * (12 - len(hand))))
        events = env.step(action)[2]
        target = max(obs["target"], 1)
        for e in events:
            if e[0] == "hand_scored":
                hands[min(a, 8), HANDS.index(e[1])] += min(e[4] / target, 1)
        broke = [bare(e[1]) for e in events if e[0] == "card_destroyed"] if kind == "play" else []
        for c in broke:
            moves.append((game, a, 1, WHO["glass"], number(c), NONE, 9, 9))
        if changing:
            after, fight = [bare(c) for c in whole_deck(env.observe())], obs["phase"] == "hand"
            gone, come = list((Counter(deck) - Counter(after)).elements()), list((Counter(after) - Counter(deck)).elements())
            who = "standard" if isinstance(item, tuple) else item
            same = PAIR.get(kind_of(who)) if who != "standard" else None
            if same is not None:
                for c in list(gone):
                    twin = next((d for d in come if all(c[i] == d[i] for i in same)), None)
                    if twin:
                        gone.remove(c), come.remove(twin)
                        moves.append((game, a, fight, WHO[who], number(c), number(twin), place[c[0]], place[twin[0]]))
            moves += [(game, a, fight, WHO[who], number(c), NONE, place[c[0]], 9) for c in gone]
            moves += [(game, a, fight, WHO[who], NONE, number(c), 9, place[c[0]]) for c in come]
    whole = [number(c) for c in whole_deck(env.observe())][:N_DECK]
    decks[8, : len(whole)] = whole
    return decks, moves, aims, offers, hands


COLUMNS = {
    "moves": ("game", "ante", "fight", "who", "before", "after", "from", "to"),
    "aims": ("game", "ante", "who", "chosen", "copy", *(f"card{i}" for i in range(12))),
    "offers": ("game", "ante", "shelf", "who", "place", "took", "card"),
}


def cases():
    """{名目: (开局, 动作记录在哪, 每局打过几个盲注)}。名目是 (哪一组, 训练编号)。"""
    out = {}
    for s in confirm_curve.RUNS:
        for name in GROUPS.values():
            out[name, s] = confirm_curve.path(s, name), confirm_curve.path(s, name, "-logs.pkl.gz")
    for who in ("start", "plain", "steep", "mix", "both"):
        for f in sorted((vote.OUT / who).glob("*.npz")):
            out[f"vote-{who}", int(f.stem)] = f, f.with_name(f"{f.stem}-logs.pkl.gz")
    return out


def path(key):
    return OUT / f"{key[0]}-{key[1]}.npz"


def trace(key, files, pool):
    saved = np.load(files[0])
    roots, stage, logs = saved["root"].tolist(), saved["stage"], pickle.loads(gzip.decompress(files[1].read_bytes()))
    got = pool.map(follow, [(i, r, log) for i, (r, log) in enumerate(zip(roots, logs))], chunksize=32)
    table = lambda k, name: np.array([x for g in got for x in g[k]], np.int32).reshape(-1, len(COLUMNS[name]))
    np.savez_compressed(path(key), root=roots, stage=stage, decks=np.stack([g[0] for g in got]), hands=np.stack([g[4] for g in got]), moves=table(1, "moves"), aims=table(2, "aims"), offers=table(3, "offers"))


def glance(job):
    """一局 → [(塔罗牌, 在哪见到, 能不能买, 拿了没有, 当时手里几元, 卡包里最后拿了什么)]。货架每次刷新算新的一次；卡包看最后一次挑。"""
    (root, log), out, shelf = job, [], {}
    env = Env(root)
    for action in log:
        obs, kind = env.observe(), action[0]
        if obs["phase"] == "tarot_pack":
            took = obs["pack"][action[1]] if kind == "pick" else kind
            last = kind != "pick" or obs["pack_choices"] == 1
            out += [(x, "pack", True, x == took, obs["dollars"], took) for x in obs["pack"] if x in TAROTS and (last or x == took)]
        elif obs["phase"] == "shop":
            legal = {a[1] for a in env.legal_actions() if a[0] in ("buy_card", "buy_and_use")}
            for i, (x, _) in enumerate(obs["shop"]):
                if x in TAROTS:
                    seen = shelf.setdefault(x, [False, False, 0])
                    seen[0] |= i in legal
                    seen[1] |= kind in ("buy_card", "buy_and_use") and action[1] == i
                    seen[2] = max(seen[2], obs["dollars"])
            if kind in ("reroll", "leave_shop"):
                out += [(x, "shelf", *seen, None) for x, seen in shelf.items()]
                shelf = {}
        env.step(action)
    return out


def survey(pool, take=200):
    """每组抽 take 局通关的，按流派数 glance。流派看最后两个底注哪种牌型得分最多。"""
    out, n = {}, Counter()
    for key, files in cases().items():
        saved, hands = np.load(files[0]), np.load(path(key))["hands"]
        won = np.flatnonzero(saved["stage"] >= 24)[:take]
        logs = pickle.loads(gzip.decompress(files[1].read_bytes()))
        school = [HANDS[i] for i in hands[won, 7:9].sum(1).argmax(1)]
        n.update(school)
        for who, seen in zip(school, pool.map(glance, [(saved["root"][i].item(), logs[i]) for i in won], chunksize=16)):
            for x, where, can, took, money, instead in seen:
                r = out.setdefault(f"{who} {where} {x}", {"seen": 0, "can": 0, "took": 0, "money": 0, "instead": Counter()})
                r["seen"] += 1
                r["can"] += can
                r["took"] += took
                r["money"] += money * can
                r["instead"][instead] += not took and instead is not None
    (OUT / "glance.json").write_text(json.dumps({"games": n, "rows": out}, ensure_ascii=False))
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=["trace", "glance"])
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if args.what == "trace":
        OUT.mkdir(exist_ok=True)
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            for key, files in cases().items():
                if not path(key).exists():
                    trace(key, files, pool)
                    print(key, f"{np.load(path(key))['stage'].size:,} 局", flush=True)
    elif args.what == "glance":
        with multiprocessing.get_context("fork").Pool(min(args.workers, 6)) as pool:
            print(dict(survey(pool)))


if __name__ == "__main__":
    main()
