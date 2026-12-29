"""岔路口：从存好的牌局里挑出某一类局面，几种走法各走很多次，看后来差多少。

    python -m training.studies.branches skip                 # 跳过盲注：每个底注的小盲、大盲，打和跳各走一次。约 5 分钟
    python -m training.studies.branches flush                # 手里有四张同花色却拆掉：照它的弃牌走，和留下四张同花色走
    python -m training.studies.branches trips                # 手里有三条，它拆掉了，或者还有弃牌就直接打出去：照它走，和留下三条去等第四张
    python -m training.studies.branches suit                 # 2×2：这次拿不拿改花色的塔罗牌 × 以后是照它自己的打法，还是见到同一种花色的就一定拿
    python -m training.studies.branches thin                 # 同上，换成删牌的倒吊人
    python -m training.studies.branches planet --seeds 101 102 103 --most 60   # 手里拿着星球牌：用掉和卖掉各走一遍
    python -m training.studies.branches jump --seeds 101 102 103 --net new   # 它自己选择跳过的盲注：打和跳各走一遍。new 是接了 Transformer 的那几次训练
    python -m training.studies.branches step --root 1000259 --at 7   # 只看一局里的一步：第 7 步它想做的几个动作各走几千次

局面都来自确认实验存下的完整记录（confirm6，每次训练 8,192 局；101 到 103 是 confirm7 里照常打的，每次 2,048 局），所以是它自己真的会走到的局面。各条路后面用同一批种子重抽没看到的牌，再由同一个策略打完。
区间按开局种子聚类：一局里挑出好几个局面时，不当成互相独立的样本。
"""

import argparse
import gzip
import json
import pickle
from collections import Counter
from typing import NamedTuple

import numpy as np
from balatro_rl import Env

from ..crew import Crew, contest
from ..encoding import SLOTS
from ..plans import NAMES as WAYS
from ..replay import full_card, goods, network, play, policy, store
from ..runner import PLANET_HAND
from ..splits import CONFIRM6, CONFIRM7, dev_branch
from ..tarot import AIMED, EFFECT, aim_packs
from ..text import table
from .confirm_deck import OUT, cases
from .confirm_full import FULL, GAMES
from .confirm_plans import NEW, OLD, RUNS
from .confirm_plans import cases as planned
from .confirm_plans import path as planned_path

SUIT = {k: v[1] for k, v in EFFECT.items() if v[0] == "suit"}  # 改花色的塔罗牌 → 改成第几种花色
BLOCK = 3072  # 一次同时打多少局


class Case(NamedTuple):
    """一个岔路口。ways 是几种走法，每种是这一步的动作。"""

    root: int
    prefix: list
    ways: tuple
    about: dict


def saved(seed, net=OLD):
    """确认实验里这次训练存下的 (开局种子, 每局的完整动作记录)。"""
    if seed in RUNS:
        logs = pickle.loads(gzip.decompress(planned_path(seed, f"{net}·{WAYS[0]}", "-logs.pkl.gz").read_bytes()))
        return CONFIRM7[seed % 4 * len(CONFIRM7) // 4 :][: len(logs)], logs
    logs = pickle.loads(gzip.decompress((OUT / f"{seed}-{FULL}-logs.pkl.gz").read_bytes()))
    return CONFIRM6[seed % 4 * GAMES :][:GAMES], logs


def deck_of(obs):
    return [c for zone in ("hand", "unseen", "discard") for c in obs[zone] if c]


def suits_of(cards):
    n = Counter(c[0] for c in cards if c[2] != "m_stone")
    return [n[s] for s in ("Spades", "Hearts", "Clubs", "Diamonds")]


def skips(root, log, _):
    """每次选盲：打，还是跳过拿标签。杂耍标签会让手牌多到 11 张，网络看不下，不算。"""
    env = Env(root)
    for i, action in enumerate(log):
        if action == ("play_blind",):
            obs = env.observe()
            slot = obs["next_blind"]
            if slot != "Boss" and (tag := obs["skip_tags"][SLOTS[slot]]) != "tag_juggle":
                yield Case(root, log[:i], (action, ("skip_blind",)), {"ante": obs["ante"], "slot": SLOTS[slot], "tag": tag, "cash": obs["dollars"], "boss": obs["blinds"][2]})
        env.step(action)


def jumps(root, log, _):
    """它自己选择跳过的盲注。"""
    env = Env(root)
    for i, action in enumerate(log):
        if action == ("skip_blind",):
            obs = env.observe()
            slot = SLOTS[obs["next_blind"]]
            yield Case(root, log[:i], (("play_blind",), action), {"ante": obs["ante"], "slot": slot, "tag": obs["skip_tags"][slot]})
        env.step(action)


def broken_flush(root, log, _):
    """弃牌时手里有四张以上同花色，它却弃掉了其中一张以上，留下的不到四张。另一种走法：把别的花色都弃掉。"""
    env, seen = Env(root), set()
    for i, action in enumerate(log):
        if action[0] == "discard":
            obs = env.observe()
            hand = obs["hand"]
            at = (obs["ante"], obs["next_blind"])
            if None not in hand and at not in seen:  # 每个盲注只取第一次
                for s in ("Spades", "Hearts", "Clubs", "Diamonds"):
                    mine = [j for j, c in enumerate(hand) if c[0] == s and c[2] != "m_stone" and not c[6]]
                    rest = [j for j in range(len(hand)) if j not in mine]
                    kept = [j for j in mine if not action[1] >> j & 1]
                    if len(mine) == 4 and len(kept) < 4 and 1 <= len(rest) <= 5 and all(j in rest for j, f in enumerate(hand) if j in obs["forced"]):
                        seen.add(at)
                        up = obs["levels"]
                        about = {"ante": obs["ante"], "slot": SLOTS[obs["next_blind"]], "discards": obs["discards_left"], "kept": len(kept), "ahead": up["Straight"] - up["Flush"], "need": (obs["target"] - obs["chips"]) / obs["target"], "suit": suits_of(deck_of(obs))}
                        yield Case(root, log[:i], (action, ("discard", sum(1 << j for j in rest))), about)
                        break
        env.step(action)


def broken_trips(root, log, _):
    """手里正好有三张同点数，还没有葫芦、四条：它弃牌时拆掉了三条，或者还有弃牌就把三条打了出去而没过关。
    另一种走法：留下三条（有对子也留下），把别的牌弃掉，去等第四张或者对子。"""
    env, seen = Env(root), set()
    for i, action in enumerate(log):
        obs = env.observe() if action[0] in ("discard", "play") else None
        events = env.step(action)[2]
        if not obs or not obs["discards_left"] or None in obs["hand"] or obs["forced"] or (at := (obs["ante"], obs["next_blind"])) in seen:
            continue
        hand = obs["hand"]
        n = Counter(c[1] for c in hand if c[2] != "m_stone")
        if not n or max(n.values()) != 3 or sorted(n.values())[-2:] in ([2, 3], [3, 3]):
            continue
        rank = max(n, key=n.get)
        mine = [j for j, c in enumerate(hand) if c[1] == rank and c[2] != "m_stone"]
        rest = [j for j in range(len(hand)) if j not in mine]
        done = any(e[0] in ("blind_defeated", "won") for e in events)
        played = next((e[1] for e in events if e[0] == "hand_scored"), None)
        what = "拆掉三条" if action[0] == "discard" and any(action[1] >> j & 1 for j in mine) else "直接打三条" if played == "Three of a Kind" and not done else None
        if what and 1 <= len(rest) <= 5:
            seen.add(at)
            up = obs["levels"]
            about = {"ante": obs["ante"], "slot": SLOTS[obs["next_blind"]], "discards": obs["discards_left"], "what": what, "ahead": up["Straight"] - max(up["Four of a Kind"], up["Full House"]), "left": Counter(c[1] for c in obs["unseen"])[rank]}
            yield Case(root, log[:i], (action, ("discard", sum(1 << j for j in rest))), about)


def offered(wanted):
    """塔罗包里有想要的那种塔罗牌，它却拿了别的。返回一个挑局面的函数。wanted(牌名, 局面) 说这张算不算。"""

    def look(root, log, net):
        env = Env(root)
        for i, action in enumerate(log):
            obs = env.observe() if action[0] in ("pick", "skip_pack") else None
            if obs and obs["phase"] == "tarot_pack":
                which = [j for j, k in enumerate(obs["pack"]) if wanted(k, obs)]
                if which and not (action[0] == "pick" and wanted(obs["pack"][action[1]], obs)):
                    cards = deck_of(obs)
                    about = {"ante": obs["ante"], "blue": sum(c[4] == "Blue" for c in cards), "top": max(suits_of(cards)), "took": obs["pack"][action[1]] if action[0] == "pick" else "", "main": max(obs["levels"], key=lambda h: (obs["levels"][h], h == "Straight")), "size": len(cards)}
                    yield Case(root, log[:i], (action, which[0]), about | {"obs": obs})
            env.step(action)

    return look


def main_suit(key, obs):
    """能把牌改成牌组里最多的那种花色。"""
    if key not in SUIT:
        return False
    n = suits_of(deck_of(obs))
    return n[SUIT[key]] == max(n)


def planets(root, log, _):
    """手里拿着一张星球牌（女祭司、蓝封给的），用掉或者卖掉了。"""
    env = Env(root)
    for i, action in enumerate(log):
        if action[0] in ("use", "sell"):
            obs = env.observe()
            key = obs["consumables"][action[1]][0]
            if key in PLANET_HAND:
                main = max(obs["levels"], key=lambda h: (obs["levels"][h], h == "Straight"))
                about = {"key": key, "did": action[0], "ante": obs["ante"], "level": obs["levels"][PLANET_HAND[key]], "top": obs["levels"][main], "cash": obs["dollars"]}
                yield Case(root, log[:i], (("use", action[1], None), ("sell", action[1])), about)
        env.step(action)


KINDS = {"planet": planets, "jump": jumps, "skip": skips, "flush": broken_flush, "trips": broken_trips, "suit": offered(main_suit), "thin": offered(lambda k, _: k == "c_hanged_man")}


def gather(kind, seeds, games, net=OLD):
    """几次训练的牌局里挑出的全部岔路口：{训练编号: [Case]}。"""
    out = {}
    for seed in seeds:
        roots, logs = saved(seed, net)
        out[seed] = [c for root, log in zip(roots[:games], logs) for c in KINDS[kind](root, log, None)]
    return out


def aim(net, found):
    """改花色、倒吊人要选目标：让价值头往后看一步，挑它觉得最好的。没有合法目标的局面去掉。"""
    out = []
    for i in range(0, len(found), 256):
        some = found[i : i + 256]
        for case, best in zip(some, aim_packs(net, [c.about["obs"] for c in some])):
            j = case.ways[1]
            assert case.about["obs"]["pack"][j] in AIMED
            if best[j][0] is not None:
                out.append(case._replace(ways=(case.ways[0], ("pick", j, best[j][0])), about={k: v for k, v in case.about.items() if k != "obs"} | {"gain": best[j][1]}))
    return out


def walk(nets, crew, some, repeats=1, helpers=(None,), shift=5_000_000):
    """每个局面的每种走法，在每种帮手下各走 repeats 次。返回 局面 × 走法 × 帮手 × 次数，每次最后打过几个盲注。
    同一个局面的各条路用同一批种子，差出来的才是走法的功劳。帮手见 crew.contest 的 helper。"""
    ways = len(some[0].ways)
    out = np.zeros((len(some), ways, len(helpers), repeats), np.int8)
    for h, helper in enumerate(helpers):
        jobs = [(i, w, r) for i in range(len(some)) for w in range(ways) for r in range(repeats)]
        for at in range(0, len(jobs), BLOCK):
            part = jobs[at : at + BLOCK]
            starts = [((some[i].root,), some[i].prefix, dev_branch(shift + i * repeats + r), some[i].ways[w]) for i, w, r in part]
            stage = contest(*nets, crew, range(len(part)), starts, helper=helper)["stage"]
            for (i, w, r), s in zip(part, stage):
                out[i, w, h, r] = s
        print(f"  帮手 {helper}：走完 {len(jobs):,} 局", flush=True)
    return out


def spread(d, roots):
    """d 是每个局面的差值，按开局种子聚类以后的平均和 95% 区间的一半。"""
    _, which = np.unique(roots, return_inverse=True)
    total, n = np.bincount(which, d - d.mean()), len(d)
    return d.mean(), 1.96 * np.sqrt((total**2).sum()) / n


def gap(x, a, b, on, roots, by=lambda s: s // 3):
    """两列结果之差（先对重复取平均），写成“+0.12 ±0.05”。"""
    m, e = spread((by(x[on][(slice(None), *a)]).mean(-1) - by(x[on][(slice(None), *b)]).mean(-1)).astype(float), roots[on])
    return m, e


show = lambda m, e: f"{m:+.2f} ±{e:.2f}"
points = lambda m, e: f"{100 * m:+.1f} ±{100 * e:.1f}"
won = lambda s: s == 24


def tell_skip(x, about, roots):
    ante, slot = (np.array([a[k] for a in about]) for k in ("ante", "slot"))
    tag = np.array([a["tag"] for a in about])
    rows = []
    for a in range(1, 9):
        for s, name in enumerate(("小盲", "大盲")):
            on = (ante == a) & (slot == s)
            if on.sum() > 30:
                rows.append([f"第 {a} 底注{name}", f"{on.sum():,}", f"{(x[on][:, 0] // 3).mean():.2f}", show(*gap(x, (1, 0), (0, 0), on, roots)), f"{won(x[on][:, 0]).mean():.1%}", points(*gap(x, (1, 0), (0, 0), on, roots, won))])
    yield table(["跳过这个盲注", "几个局面", "打：平均过几个底注", "跳比打多过几个", "打：通关", "跳比打多几个百分点"], rows)
    from .skips import NAMES

    rows = []
    for t in sorted(set(tag)):
        cells = []
        for low, high in ((1, 3), (4, 6), (7, 8)):
            on = (tag == t) & (ante >= low) & (ante <= high)
            cells += [show(*gap(x, (1, 0), (0, 0), on, roots)) if on.sum() > 30 else ""]
        rows.append([NAMES[t], f"{(tag == t).sum():,}", *cells])
    yield table(["跳过换来的标签", "几个局面", "第 1 到 3 底注，跳比打多过几个底注", "第 4 到 6 底注", "第 7、8 底注"], rows)


def tell_jump(x, about, roots):
    from .skips import NAMES

    ante, tag = np.array([a["ante"] for a in about]), np.array([a["tag"] for a in about])
    often = [t for t, _ in Counter(tag.tolist()).most_common(6)]
    rows = []
    for name, on in {"全部": ante > 0, "第 1、2 底注": ante <= 2, "第 3、4 底注": (ante > 2) & (ante <= 4), "第 5 底注以后": ante > 4, **{NAMES[t]: tag == t for t in often}}.items():
        if on.sum() > 30:
            rows.append([name, f"{on.sum():,}", f"{(x[on][:, 0] // 3).mean():.2f}", show(*gap(x, (1, 0), (0, 0), on, roots))])
    yield table(["它自己跳过的盲注", "几个局面", "打：平均过几个底注", "跳比打多过几个"], rows)


def tell_flush(x, about, roots):
    get = lambda k: np.array([a[k] for a in about])
    ante, ahead, discards = get("ante"), get("ahead"), get("discards")
    now = np.array([3 * (a["ante"] - 1) + a["slot"] + 1 for a in about])
    passed = (x[:, :, 0] >= now[:, None, None]).mean(-1)
    groups = {
        "全部": ante > 0, "第 1 底注": ante == 1, "第 2、3 底注": (ante >= 2) & (ante <= 3), "第 4 底注以后": ante >= 4,
        "同花和顺子一样高": ahead == 0, "同花更高": ahead < 0, "顺子高 1 到 3 级": (ahead >= 1) & (ahead <= 3), "顺子高 4 级以上": ahead >= 4,
        "还剩 1 次弃牌": discards == 1, "还剩 2 次": discards == 2, "还剩 3 次以上": discards >= 3,
        "第 1 底注，还剩 3 次弃牌": (ante == 1) & (discards >= 3), "第 1 底注，还剩 1 次": (ante == 1) & (discards == 1),
    }  # fmt: skip
    rows = []
    for name, on in groups.items():
        if on.sum() > 30:
            rows.append([name, f"{on.sum():,}", f"{passed[on, 0].mean():.1%}", f"{passed[on, 1].mean():.1%}", points(*spread(passed[on, 1] - passed[on, 0], roots[on])), show(*gap(x, (1, 0), (0, 0), on, roots))])
    yield table(["手里有四张同花色，它拆掉了", "几个局面", "照它的弃法，过这个盲注", "留下四张同花色，过这个盲注", "多几个百分点", "平均多过几个底注"], rows)


def tell_trips(x, about, roots):
    get = lambda k: np.array([a[k] for a in about])
    ante, ahead, discards, what, left = get("ante"), get("ahead"), get("discards"), get("what"), get("left")
    now = np.array([3 * (a["ante"] - 1) + a["slot"] + 1 for a in about])
    passed = (x[:, :, 0] >= now[:, None, None]).mean(-1)
    rows = []
    for w in ("拆掉三条", "直接打三条"):
        mine = what == w
        for name, on in {
            f"{w}，全部": mine, f"{w}，第 1 底注": mine & (ante == 1), f"{w}，第 2、3 底注": mine & (ante >= 2) & (ante <= 3), f"{w}，第 4 底注以后": mine & (ante >= 4),
            f"{w}，顺子没有比四条、葫芦高": mine & (ahead <= 0), f"{w}，顺子高 1 到 3 级": mine & (ahead >= 1) & (ahead <= 3), f"{w}，顺子高 4 级以上": mine & (ahead >= 4),
            f"{w}，牌库里还有 1 张以上能补成四条": mine & (left >= 1), f"{w}，还剩 2 次以上弃牌": mine & (discards >= 2),
        }.items():  # fmt: skip
            if on.sum() > 30:
                rows.append([name, f"{on.sum():,}", f"{passed[on, 0].mean():.1%}", f"{passed[on, 1].mean():.1%}", points(*spread(passed[on, 1] - passed[on, 0], roots[on])), show(*gap(x, (1, 0), (0, 0), on, roots))])
    yield table(["手里有三条", "几个局面", "照它的打法，过这个盲注", "留下三条弃掉别的，过这个盲注", "多几个百分点", "平均多过几个底注"], rows)


def tell_square(x, about, roots):
    get = lambda k: np.array([a[k] for a in about])
    ante, blue, main, top, size = get("ante"), get("blue"), get("main"), get("top"), get("size")
    groups = {
        "全部": ante > 0, "没有蓝封": blue == 0, "有蓝封": blue > 0, "有蓝封，第 1 到 4 底注": (blue > 0) & (ante <= 4), "没有蓝封，第 1 到 4 底注": (blue == 0) & (ante <= 4),
        "主打同花": main == "Flush", "主打顺子": main == "Straight", "主打同花，有蓝封": (main == "Flush") & (blue > 0), "最多的花色占三成以上": top / size >= 0.3,
    }  # fmt: skip
    rows = []
    for name, on in groups.items():
        if on.sum() > 30:
            y = x[on] // 3
            each = y.mean(-1).astype(float)
            both = spread(each[:, 1, 1] - each[:, 0, 1] - each[:, 1, 0] + each[:, 0, 0], roots[on])
            rows.append([name, f"{on.sum():,}", *(f"{y[:, w, h].mean():.2f}" for h in (0, 1) for w in (0, 1)), show(*gap(x, (1, 0), (0, 0), on, roots)), show(*gap(x, (1, 1), (0, 1), on, roots)), show(*both), show(*gap(x, (0, 1), (0, 0), on, roots))])
    yield table(["", "几个局面", "照它自己打：这次不拿", "照它自己打：这次拿", "以后都拿：这次不拿", "以后都拿：这次拿", "它自己打，拿这一次多过几个", "以后都拿，拿这一次多过几个", "两个差值之差", "“以后都拿”本身多过几个"], rows)


def tell_planet(x, about, roots):
    from .watch import _NAME

    get = lambda k: np.array([a[k] for a in about])
    key, ante, did, behind = get("key"), get("ante"), get("did"), get("top") - get("level")
    groups = {"全部": ante > 0, "主力牌型的": behind == 0, "不是主力，差 1 到 3 级": (behind >= 1) & (behind <= 3), "不是主力，差 4 级以上": behind >= 4,
              "不是主力，第 1 到 4 底注": (behind > 0) & (ante <= 4), "不是主力，第 5 底注以后": (behind > 0) & (ante > 4), **{_NAME[k]: key == k for k in sorted(set(key), key=list(PLANET_HAND).index)}}  # fmt: skip
    rows = []
    for name, on in groups.items():
        if on.sum() > 30:
            rows.append([name, f"{on.sum():,}", f"{(did[on] == 'sell').mean():.0%}", f"{(x[on][:, 0] // 3).mean():.2f}", show(*gap(x, (1, 0), (0, 0), on, roots)), points(*gap(x, (1, 0), (0, 0), on, roots, won))])
    yield table(["手里的星球牌", "几个局面", "它自己卖掉的比例", "用掉：平均过几个底注", "卖掉比用掉多过几个", "通关多几个百分点"], rows)


TELL = {"planet": tell_planet, "jump": tell_jump, "skip": tell_skip, "flush": tell_flush, "trips": tell_trips, "suit": tell_square, "thin": tell_square}


def choose(kind, found, most, rng):
    """每一类留多少个局面：跳过按底注和盲注分层，改牌按有没有蓝封分层，其余随机抽。"""
    key = {"planet": lambda c: (c.about["key"], c.about["ante"] > 4), "skip": lambda c: (c.about["ante"], c.about["slot"]), "suit": lambda c: c.about["blue"] > 0, "thin": lambda c: c.about["blue"] > 0, "trips": lambda c: c.about["what"]}.get(kind, lambda c: 0)
    layers = {}
    for c in found:
        layers.setdefault(key(c), []).append(c)
    return [some[i] for _, some in sorted(layers.items()) for i in sorted(rng.permutation(len(some))[:most])]


def one_step(run, root, at, ways, repeats):
    """一局里的一步：列出几种走法，各走 repeats 次。"""
    (log,), _ = play([root], policy(run), task="ante8", shop=store(run), stock=goods(run))
    env = Env(root)
    for action in log[:at]:
        env.step(action)
    obs = env.observe()
    print("手牌", " ".join(map(full_card, obs["hand"])), "| 它做的是", log[at])
    crew = Crew(goods(run), 8)
    case = Case(root, log[:at], tuple([log[at], *ways]), {"ante": obs["ante"], "slot": SLOTS[obs["next_blind"]]})
    x = walk((network(run), store(run, raw=True)), crew, [case], repeats)[0, :, 0]
    crew.close()
    now = 3 * (obs["ante"] - 1) + SLOTS[obs["next_blind"]] + 1
    rows = []
    for w, s in zip(case.ways, x):
        what = " ".join(full_card(c) for i, c in enumerate(obs["hand"]) if w[0] in ("play", "discard") and w[1] >> i & 1)
        d = s // 3 - x[0] // 3
        rows.append([f"{'出' if w[0] == 'play' else '弃'} {what}", f"{(s >= now).mean():.1%} ±{196 * ((s >= now).std() / len(s) ** 0.5):.1f}", f"{(s // 3).mean():.2f}", show(d.mean(), 1.96 * d.std() / len(d) ** 0.5), f"{won(s).mean():.1%}"])
    print("\n".join(table(["走法", "过这个盲注", "平均过几个底注", "和它做的比", "通关"], rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=[*KINDS, "step"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[91, 92, 93])
    parser.add_argument("--most", type=int, default=400, help="每次训练的每一层最多几个局面")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--games", type=int, default=GAMES)
    parser.add_argument("--run", default="T8-T882-s92-deck")
    parser.add_argument("--net", choices=["old", "new"], default="old", help="101 到 103 有两个版本：old 是现在的网络，new 是接了 Transformer 的")
    parser.add_argument("--root", type=int)
    parser.add_argument("--at", type=int)
    parser.add_argument("--ways", type=json.loads, default=[], help='另外几种走法，例如 [["discard", 60]]')
    args = parser.parse_args()
    if args.kind == "step":
        return one_step(args.run, args.root, args.at, [tuple(w) for w in args.ways], args.repeats)
    todo, rng, net = cases(), np.random.default_rng(0), NEW if args.net == "new" else OLD
    found = {s: choose(args.kind, cs, args.most, rng) for s, cs in gather(args.kind, args.seeds, args.games, net).items()}
    crew, square = Crew(goods(planned(args.seeds[0])[f"{net}·{WAYS[0]}"][0]) if args.seeds[0] in RUNS else 3, 8), args.kind in ("suit", "thin")
    parts, about = [], []
    for seed, some in found.items():
        run = planned(seed)[f"{net}·{WAYS[0]}"][0] if seed in RUNS else todo[seed][FULL][0]
        nets = network(run), store(run, raw=True)
        some = aim(nets[0], some) if square else some
        print(f"训练 {seed}：{len(some):,} 个局面", flush=True)
        parts.append(walk(nets, crew, some, args.repeats, (None, args.kind) if square else (None,)))
        about += [c.about | {"root": c.root, "seed": seed} for c in some]
    crew.close()
    x, roots = np.concatenate(parts), np.array([a["root"] for a in about])
    (OUT / f"branches-{args.kind}{'-new' if args.net == 'new' else ''}.pkl").write_bytes(pickle.dumps({"x": x, "about": about}))
    for lines in TELL[args.kind](x, about, roots):
        print("\n" + "\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
