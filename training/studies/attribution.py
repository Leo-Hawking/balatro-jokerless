"""第一版归因：通关率是从哪来的。都不训练，六块分开量。

    python -m training.studies.attribution score mean0     # 从存好的牌局重放：Boss 那一手的分是哪几样乘出来的，等级、强化牌又是从哪来的。只用处理器，几秒；ladder-0 到 ladder-6 也行
    python -m training.studies.attribution without mean0   # 从策略手里一样一样拿走，同样的开局再打一遍，通关率各掉多少
    python -m training.studies.attribution ladder          # 每个阶段练完的策略，都打同一批开局
    python -m training.studies.attribution lifts mean0     # 一路上 Boss 过关率涨的部分，等级、强化牌、优惠券、打法各占多少。要先 score 过 ladder-1 到 ladder-6 和这个版本，约半分钟
    python -m training.studies.attribution swap mean0      # 出牌、商店各换回以前的，两种以前：刚开始冲第 8 底注时的，和通关率翻倍之前的
    python -m training.studies.attribution purse mean0     # 重放存好的牌局：钱从哪来，花到哪去。只用处理器，约半分钟；ladder-0 到 ladder-6 也行
    python -m training.studies.attribution gift mean0      # 同样的开局，只是多给 10 元、20 元，再打一遍
    python -m training.studies.attribution thrift mean0    # 头一两个底注省着花，后面照常，再打一遍
    python -m training.studies.attribution skill r1-new r2 # 家底一样时，后面的比第一个多过几成 Boss。要先 score 过，几秒
    python -m training.studies.attribution tell mean0      # 只读存好的结果，打印几张表

开局都是 rounds.py 考试用的那 8,192 个的前 GAMES 个，所以每一行都能成对地比。
拿走一样东西以后没有让它重新练，所以掉的是上限：重新练过的话，它会用别的补回来一些。
"""

import gzip
import itertools
import json
import math
import multiprocessing
import pickle
import sys
import time
from collections import Counter

import numpy as np
import torch
from balatro_rl import HANDS, Env

from .. import rounds, text
from ..ante_two import DATA
from ..crew import Crew, drive
from ..encoding import BOSS_KINDS, CODE, DEVICE, NEED, TAROTS, C, H, T, table
from ..replay import goods, item_of
from ..runner import PLANET_HAND, SKIPS, Stock
from ..schools import pair
from ..shopnet import ANTE_COLS, MONEY, NEW_KINDS, OLD_ITEM_F, PENDING, allowed, barred
from ..tarot import decide
from .confirm_plans import play_out

OUT, GAMES = DATA / "attribution", 4096
LEAVE, TIER, HERMIT = 7, ANTE_COLS.stop + len(BOSS_KINDS) + 1, OLD_ITEM_F + 1 + len(NEW_KINDS) + T["c_hermit"]  # 商店网络的输入里：离店是第几格，现在有几档利息、是不是隐者各在哪一列

# ---------------------------------------------------------------- 一、Boss 那一手的分是哪几样乘出来的

_HAND = {h["key"]: h for h in table("hands")}
_AT = {k: C[k].cpu().numpy() for k in ("chips", "times", "plus", "held", "order")}
_NEED = [int(n) for n in NEED]  # 子进程里不能碰显卡
FACTORS = ("牌型等级", "钢铁牌", "玻璃牌", "闪箔、镭射、多彩", "红封", "别的强化")
OTHER = ("m_mult", "m_bonus", "m_lucky", "m_gold")


def plain(card, keep):
    """去掉一张牌上的几样东西，keep 是留下哪几样（FACTORS 的下标）。万能牌、石头牌影响牌型和计不计分，不动。"""
    suit, rank, enh, edition, seal, played, dead = card
    gone = {"m_steel": 1, "m_glass": 2, **dict.fromkeys(OTHER, 5)}.get(enh)
    return CODE[suit, rank, None if gone is not None and gone not in keep else enh, edition if 3 in keep else None, None if seal == "Red" and 4 not in keep else seal, played, dead]


def points(kind, level, scoring, held, keep, boss=""):
    """这一手的期望得分，只留 keep 里的几样。规则和 encoding.preview 一样，只是这里只算一种出法。"""
    h, up = _HAND[kind], (max(1, level - (boss == "bl_arm")) if 0 in keep else 1) - 1
    chips, mult = h["s_chips"] + h["l_chips"] * up, h["s_mult"] + h["l_mult"] * up
    if boss == "bl_flint":
        chips, mult = math.floor(chips * 0.5 + 0.5), max(1, math.floor(mult * 0.5 + 0.5))
    codes = sorted((plain(c, keep) for c in scoring), key=lambda i: -_AT["order"][i])
    for i in codes:
        chips, mult = chips + _AT["chips"][i], mult * _AT["times"][i] + _AT["plus"][i]
    return chips * mult * math.prod(_AT["held"][plain(c, keep)] for c in held)


def split(cards, picked, kind):
    """打出去的牌里哪几张计分，手里留着哪几张。"""
    out, need = [c for i, c in enumerate(cards) if picked >> i & 1], _NEED[H[kind]]
    ranks, top = Counter(c[1] for c in out if c[2] != "m_stone"), max((c[1] for c in out if c[2] != "m_stone"), default=0)
    counts = lambda c: c[2] == "m_stone" or need == 0 or (c[1] == top if need == 1 else ranks[c[1]] == need)
    return [c for c in out if counts(c)], [c for i, c in enumerate(cards) if not picked >> i & 1]


SUBSETS = [frozenset(s) for n in range(len(FACTORS) + 1) for s in itertools.combinations(range(len(FACTORS)), n)]


def shares(kind, level, scoring, held, boss):
    """Shapley 分摊，按 2 的几次方算：每样东西让这一手翻了几番。几样同时起作用时（比如玻璃乘的是等级给的倍率），按所有先后次序取平均。
    返回 (每样翻几番, 什么都没有时多少分, 全都有时多少分)。"""
    v = {s: math.log2(points(kind, level, scoring, held, s, boss)) for s in SUBSETS}
    n, out = len(FACTORS), []
    for i in range(n):
        out.append(sum(math.factorial(len(s)) * math.factorial(n - len(s) - 1) / math.factorial(n) * (v[s | {i}] - v[s]) for s in SUBSETS if i not in s))
    return out, 2 ** v[frozenset()], 2 ** v[SUBSETS[-1]]


# ---------------------------------------------------------------- 二、等级和强化牌从哪来

LEVEL_FROM = ("天体包", "蓝封", "货架上的星球牌", "女祭司、愚者", "跳过盲注的标签", "黑洞")
CARD_FROM = ("塔罗牌、幻灵牌直接做的", "死神抄的", "神秘生物抄的", "标准包里拿的", "别的")
MADE = ("m_glass", "m_steel", "Blue")  # 数这几种牌怎么来的
DIRECT = {"c_justice": "m_glass", "c_chariot": "m_steel", "c_trance": "Blue"}


def trace(job):
    """重放一局：每个 Boss 得分最高的一手，和到那时为止等级、强化牌的来源。
    返回 [(底注, Boss, 过没过, 目标分, 总分, 实际得分, 牌型, 等级, 翻几番 × 6, 裸牌多少分, 算出来多少分, 等级来源 × 6, 三种牌的来源 × 5 × 3, 牌组里这三种牌各几张, 牌组几张, 全部牌型一共升了几级, 升得最多的是哪种牌型、升了几级, 到这时一共挣过多少钱, 最多的一种花色占牌组几成, 打完时还剩几次弃牌, 开打时手牌上限、几次出牌、几次弃牌、槽位里几张塔罗牌, 别的牌型升的级来源 × 6)]。"""
    game, root, log, *how = job  # how：开局状态和目标分倍数，测试时用
    env, rows, origin, opened = Env(int(root), *how), [], {}, False  # origin：槽位里的星球牌是谁给的；opened：正在拆的天体包是不是买的
    grown = {h: np.zeros(len(LEVEL_FROM)) for h in HANDS}
    made, best, earned = {m: np.zeros(len(CARD_FROM)) for m in MADE}, None, 0
    for a in log:
        o, kind = env.observe(), a[0]
        item = o["consumables"][a[1]][0] if kind == "use" else o["shop"][a[1]][0] if kind == "buy_and_use" else o["pack"][a[1]] if kind == "pick" else None
        if kind == "open_pack":
            opened = "celestial" in o["shop_packs"][a[1]][0]
        aim = a[2] if len(a) > 2 else None
        if item == "c_death" and isinstance(aim, tuple) and o["hand"][aim[1]]:
            for m in MADE:
                made[m][1] += m in o["hand"][aim[1]][2:5]
        elif item in DIRECT and isinstance(aim, int):
            made[DIRECT[item]][0] += aim.bit_count()
        if kind == "play" and best is not None:
            hand, levels, dark = o["hand"], o["levels"], None in o["hand"]
        events = env.step(a)[2]
        if env.legal_actions():
            earned += max(env.observe()["dollars"] - o["dollars"], 0)
        for e in events:
            if e[0] == "blind_started":
                best = [] if o["next_blind"] == "Boss" else None
                total, target, start = 0.0, o["targets"][2], env.observe()
            elif e[0] == "hand_scored":
                if best is not None:
                    total += e[4]
                    if not dark and (not best or e[4] > best[0]):
                        best = [e[4], e[1], levels[e[1]], hand, a[1]]
            elif e[0] in ("blind_defeated", "won", "lost"):
                if best:
                    score, k, level, cards, picked = best
                    main = max(HANDS, key=lambda h: grown[h].sum())
                    scoring, held = split(cards, picked, k)
                    boss = o["blinds"][2]
                    parts, low, high = shares(k, level, scoring, held if boss != "bl_hook" else [], boss)
                    deck = [c for zone in ("hand", "unseen", "discard") for c in o[zone] if c]
                    rows.append((game, o["ante"], boss, e[0] != "lost", target, total, score, k, level, *parts, low, high, *grown[k], *np.concatenate([made[m] for m in MADE]), *(sum(m in c[2:5] for c in deck) for m in MADE), len(deck), sum(g.sum() for g in grown.values()), main, grown[main].sum(), earned, max(Counter(c[0] for c in deck if c[2] != "m_stone").values(), default=0) / len(deck), o["discards_left"],
                                 start["hand_size"], start["hands_left"], start["discards_left"], sum(c not in PLANET_HAND for c, _ in start["consumables"]), *(sum(grown.values()) - grown[main])))
                best = None
            elif e[0] == "consumable_created":
                key = e[1] if isinstance(e[1], str) else e[1][0]
                origin.setdefault(key, []).append(3 if item in ("c_high_priestess", "c_fool") else 1 if kind == "play" else 4 if kind == "skip_blind" else 3)
            elif e[0] == "level_changed":
                hand_, level_ = e[1], e[2]
                step = level_ - o["levels"][hand_]
                if step > 0:
                    if item == "c_black_hole":
                        where = 5
                    elif kind == "pick":
                        where = 0 if opened else 4
                    elif kind == "buy_and_use":
                        where = 2
                    elif kind == "use":
                        where = (origin.get(item) or [2]).pop(0)
                    else:
                        where = 4
                    grown[hand_][where] += step
            elif e[0] == "card_added":
                card = e[1]
                for m in MADE:
                    made[m][2 if item == "c_cryptid" else 3 if o["phase"] == "standard_pack" else 4] += m in card[2:5]
        if kind == "sell" and origin.get(o["consumables"][a[1]][0]):
            origin[o["consumables"][a[1]][0]].pop(0)
        if kind == "leave_shop" or kind == "skip_blind":
            opened = False
    return rows


COLS = ("game", "ante", "boss", "won", "target", "total", "score", "kind", "level", *(f"x{i}" for i in range(len(FACTORS))), "low", "high", *(f"l{i}" for i in range(len(LEVEL_FROM))),
        *(f"{m}{i}" for m in MADE for i in range(len(CARD_FROM))), *(f"n_{m}" for m in MADE), "size", "ups", "main", "most", "earned", "suit", "spare", "room", "tries", "tosses", "held", *(f"o{i}" for i in range(len(LEVEL_FROM))))  # fmt: skip


def offered(job):
    """一局 → 天体包里有没有主力的星球、拿没拿（主力升到 5 级才算，更早还说不上主力）；每个底注的优惠券，买得起的时候买没买。"""
    root, log = job
    env, n, seen = Env(int(root)), Counter(), {}
    for a in log:
        o = env.observe()
        if o["phase"] == "planet_pack" and a[0] == "pick":
            main, here = max(o["levels"], key=o["levels"].get), [PLANET_HAND.get(k) for k in o["pack"]]
            if o["levels"][main] >= 5:
                n.update({"拆天体包": 1, "包里有主力": main in here, "拿了主力": here[a[1]] == main})
        elif o["phase"] == "shop":
            for i, (key, cost) in enumerate(o["shop_vouchers"]):
                can, got = seen.get((o["ante"], key), (False, False))
                seen[o["ante"], key] = can or o["dollars"] >= cost, got or a == ("buy_voucher", i)
        env.step(a)
    for (ante, key), (can, got) in seen.items():
        n.update({f"{key} 买得起 {ante >= 3:d}": can, f"{key} 买了 {ante >= 3:d}": got})
    return n


def offers(name):
    """上面那些数，全部加起来：{"包里有主力": 几成, "拿了主力": 有的时候几成拿, "优惠券": {代号: (第 1、2 底注 (几次买得起, 几成买了), 第 3 底注起 (…))}}。"""
    n = json.loads((OUT / f"offers-{name}.json").read_text())
    rate = lambda a, b: n.get(a, 0) / max(n.get(b, 0), 1)
    keys = {k.split()[0] for k in n if k.startswith("v_")}
    return {"包里有主力": rate("包里有主力", "拆天体包"), "拿了主力": rate("拿了主力", "包里有主力"),
            "优惠券": {v: tuple((n.get(f"{v} 买得起 {late}", 0), rate(f"{v} 买了 {late}", f"{v} 买得起 {late}")) for late in (0, 1)) for v in keys}}  # fmt: skip


def score(name, workers=12):
    """name 是 rounds 里考过的名目，或者 ladder 存下的 ladder-0、ladder-1……"""
    at = OUT / f"{name}.npz" if name.startswith("ladder-") else rounds.path(name)
    x, begun = np.load(at), time.time()
    logs = pickle.loads(gzip.decompress(at.with_name(f"{name}-logs.pkl.gz").read_bytes()))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        rows = [r for part in pool.imap(trace, [(g, r, l) for g, (r, l) in enumerate(zip(x["root"], logs))], chunksize=32) for r in part]
        seen = sum(pool.imap_unordered(offered, zip(x["root"], logs), chunksize=32), Counter())
    OUT.mkdir(exist_ok=True)
    (OUT / f"offers-{name}.json").write_text(json.dumps(seen, ensure_ascii=False))
    np.savez_compressed(OUT / f"score-{name}.npz", stage=x["stage"], **{c: np.array(v) for c, v in zip(COLS, zip(*rows))})
    print(f"{name}：{len(logs):,} 局，{len(rows):,} 场 Boss，{time.time() - begun:.0f} 秒", flush=True)


# ---------------------------------------------------------------- 三、一样一样拿走


def _keys(name, kind=None):
    return [x["key"] for x in table(name) if kind is None or x["kind"] == kind]


PACKS_OF = {k: _keys("boosters", k) for k in ("Arcana", "Celestial", "Standard", "Spectral")}
WITHOUT = {  # 名目 → 商店里不给的东西，见 shopnet.called。手里已经有的照样能用，所以蓝封给的星球、皇帝变出来的塔罗牌不受影响
    "照常": [],
    "店里的星球牌和天体包": [*PLANET_HAND, *PACKS_OF["Celestial"]],
    "天体包": PACKS_OF["Celestial"],
    "塔罗牌和塔罗包": [*_keys("tarots"), *PACKS_OF["Arcana"]],
    "标准包": PACKS_OF["Standard"],
    "幻灵包": PACKS_OF["Spectral"],
    "优惠券": _keys("vouchers"),
    "跳过盲注": ["skip_blind"],
    "刷新货架": ["reroll"],
    "蓝封（标准包里的蓝封牌、通灵）": ["Blue", "c_trance"],
    "抄牌（死神、神秘生物）": ["c_death", "c_cryptid"],
    "玻璃牌（正义）": ["c_justice"],
    "钢铁牌（战车）": ["c_chariot"],
    "力量": ["c_strength"],
    "倒吊人": ["c_hanged_man"],
    "四张改花色的牌": ["c_star", "c_moon", "c_sun", "c_world"],
    "给钱的隐者": ["c_hermit"],
    "给星球的女祭司、愚者": ["c_high_priestess", "c_fool"],
}


@torch.no_grad()
def play(nets, jobs, stock, workers=8, block=8192):
    """jobs 是 [(开局, 开局状态, 目标分倍数, 打法, 商店开放到哪一档)]。每局走到哪里。"""
    (fight, shop), crew, out = nets, Crew(stock, 8, workers), []
    for lo in range(0, len(jobs), block):
        part = jobs[lo : lo + block]
        crew.start(part)
        drive(fight, shop, crew, lambda x, _: shop(x).logp.argmax(1), lambda x, _: decide(x, fight).greedy())
        done = crew.results()
        out += [done[j]["stage"] for j in range(len(part))]
        print(f"  打完 {lo + len(part):,} / {len(jobs):,} 局", flush=True)
    crew.close()
    return np.array(out)


def usual(name, games=GAMES):
    """关着“拆包时用手里的牌”照常打：每局的动作记录、走到哪里。版本本来就不会用它的，就是考过的那一份；会用的另打一遍，存下来。"""
    runs, f = np.load(rounds.path(name))["runs"].tolist(), OUT / f"usual-{name}.pkl.gz"
    if goods(runs[0]) <= SKIPS:
        return pickle.loads(gzip.decompress(rounds.path(name, tail="-logs.pkl.gz").read_bytes()))[:games], rounds.stage(name)[:games]
    if not f.exists():
        OUT.mkdir(exist_ok=True)
        logs, stage, _ = play_out(runs[0], 0, rounds.openings()[:games], workers=8, most=SKIPS, nets=pair(runs[0] if len(runs) == 1 else runs))
        f.write_bytes(gzip.compress(pickle.dumps((logs, stage)), 4))
    return pickle.loads(gzip.decompress(f.read_bytes()))


def meets(job):
    """一局里，WITHOUT 的每一种第一次摆在选项里是第几步，没出现过是 -1。job 是 (Env 的参数, 动作记录, 商店开放到哪一档)。"""
    start, log, level = job
    env, bans, first = Env(*start), [frozenset(x) for x in WITHOUT.values()], [-1] * len(WITHOUT)
    for i, a in enumerate(log):
        o = env.observe()
        if o["phase"] != "hand":
            slots = allowed(o, env, level, PENDING)
            for k, ban in enumerate(bans):
                if first[k] < 0 and barred(slots, o, ban) != slots:
                    first[k] = i
        env.step(a)
    return first


def onward(starts, logs, first, stock, ban):
    """从第一次见到那样东西的地方接着打，那之前和照常打一步不差。返回哪几局要打，和 play 的 jobs。"""
    those = np.flatnonzero(first >= 0)
    return those, [((*starts[i], 0, Stock(int(stock), ",".join(ban))), logs[i][: first[i]], None, None) for i in those]


def without(name, games=GAMES, only=None):
    """同一批开局，每种拿走一样东西各打一遍。都关着“拆包时用手里的牌”打，快一倍，和 usual 比。从没见过那样东西的局不用打。
    三种一批，打完一批存一次，断了重跑会接着打。"""
    begun, f, done = time.time(), OUT / f"without-{name}.npz", {}
    runs, roots, (logs, stage) = np.load(rounds.path(name))["runs"].tolist(), rounds.openings()[:games], usual(name, games)
    if f.exists():
        with np.load(f) as z:
            done = dict(zip(z["cases"].tolist(), z["stage"]))
    todo = [k for k in WITHOUT if k != "照常" and k not in done and (only is None or k in only)]
    if not todo:
        return
    OUT.mkdir(exist_ok=True)
    stock, nets, starts = min(int(goods(runs[0])), SKIPS), pair(runs[0] if len(runs) == 1 else runs), [(int(r), None, 1.0) for r in roots]
    with multiprocessing.get_context("fork").Pool(12) as pool:
        first = np.array(pool.map(meets, zip(starts, logs, [stock] * games), chunksize=32))
    for some in itertools.batched(todo, 3):
        parts = [onward(starts, logs, first[:, [*WITHOUT].index(k)], stock, WITHOUT[k]) for k in some]
        end = iter(play(nets, [j for _, jobs in parts for j in jobs], stock, block=3 * GAMES))
        for k, (those, _) in zip(some, parts):
            done[k] = stage.copy()
            done[k][those] = [next(end) for _ in those]
        np.savez_compressed(f, cases=np.array([*done]), stage=np.array([*done.values()]))
        print(f"{name}：照常 {(stage == 24).mean():.2%}，" + "，".join(f"没有{k} {(done[k] == 24).mean():.2%}" for k in some) + f"，{time.time() - begun:.0f} 秒", flush=True)


# ---------------------------------------------------------------- 四、一路上每个阶段，和出牌、商店各占多少

STAGES = {  # 阶段 → 那时练完的几次训练，见 docs/TRAINING_LOG.md 的一览
    "只练前两个底注，会用塔罗牌": [f"T-J3{k}-s4{k}-main" for k in (1, 2, 3, 4)],
    "每过一个底注都给分": [f"T8-T4{k}-s6{k}-main" for k in (1, 2, 3, 4)],
    "白送牌组、示范蓝封和抄牌，开放标准包、幻灵包": [f"T8-T88{k}-s9{k}-deck" for k in (1, 2, 3)],
    "放开优惠券、跳过盲注": [f"T8-T89{k}-s10{k}-plans" for k in (1, 2, 3)],
    "多打普通开局，1.5 倍曲线": [f"T8-T810{k}-s11{k}-steep" for k in (1, 2, 3)],
    "三个策略的投票教给一个网络": ["T8-T8112-s121-wide"],
    "接着练，Boss 专项练习": [f"T8-T8121-s13{k}-main" for k in (1, 2, 3)],
}
BEFORE = ("每过一个底注都给分", "多打普通开局，1.5 倍曲线")  # 换回旧的出牌、旧的商店时，用这两个阶段的


def ladder(games=GAMES):
    """每个阶段的几次训练平分这批开局。存下动作记录，好看等级、强化牌是哪个阶段涨起来的。"""
    OUT.mkdir(exist_ok=True)
    roots = rounds.openings()[:games]
    for n, (what, runs) in enumerate(STAGES.items()):
        if (f := OUT / f"ladder-{n}.npz").exists():
            continue
        begun, logs, stage, each = time.time(), [], [], np.array_split(np.arange(games), len(runs))
        for run, mine in zip(runs, each):
            got = play_out(run, 0, [roots[i] for i in mine], workers=8)
            logs, stage = logs + got[0], stage + got[1].tolist()
        f.with_name(f"ladder-{n}-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))
        np.savez_compressed(f, stage=np.array(stage), root=np.array(roots), what=what, runs=np.array(runs))
        print(f"{what}：通关 {np.mean(np.array(stage) == 24):.2%}，平均过 {np.mean(np.array(stage) // 3):.2f} 个底注，{time.time() - begun:.0f} 秒", flush=True)


def swap(name, games=GAMES):
    """新的出牌配旧的商店，旧的出牌配新的商店。旧的是 BEFORE 那两个阶段的几次训练，平分这批开局。商店开放到哪一档，跟着商店网络走。"""
    run, roots = np.load(rounds.path(name))["runs"].tolist()[0], rounds.openings()[:games]
    new = pair(run)
    for what in BEFORE:
        if (f := OUT / f"swap-{name}-{[*STAGES].index(what)}.npz").exists():
            continue
        old, out = STAGES[what], {}
        for key in ("新出牌，旧商店", "旧出牌，新商店"):
            out[key] = []
            for r, mine in zip(old, np.array_split(np.arange(games), len(old))):
                was, stock = pair(r), goods(r if key.endswith("旧商店") else run)
                out[key].append(play((new[0], was[1]) if key.endswith("旧商店") else (was[0], new[1]), [(roots[i], None, 1.0, 0, stock) for i in mine], stock))
            out[key] = np.concatenate(out[key])
            print(f"{what}，{key}：通关 {(out[key] == 24).mean():.2%}", flush=True)
        np.savez_compressed(f, **out)


# ---------------------------------------------------------------- 五、一路上过关率涨的部分来自哪里

GIVEN = {  # 走到 Boss 门口时的家底分成几组，各用哪几列，见 doorway
    "等级": ("level",), "玻璃牌、钢铁牌": ("glass", "steel"), "手牌、出牌、弃牌更多": ("room", "tries", "tosses"), "槽里备着的塔罗牌": ("held",), "花色更集中、牌更少": ("flush", "suit", "size"),
}  # fmt: skip
BETTER = "同样的家底，打得更好"
STEPS = [(1, -1), (1, 2), (2, 3), (4, 7)]  # 从哪个阶段到哪个阶段，次序见 ways，-1 是现在。涨得太少的那几步不拆，误差比数还大


def ways(name):
    """一路上的每个版本，按先后：[(叫什么, 几次训练, 归因结果的名目)]。前面是 STAGES，然后是取平均的那个，最后是现在；现在就是取平均的那个，就不重复。"""
    return [*((w, len(runs), f"ladder-{n}") for n, (w, runs) in enumerate(STAGES.items())), ("三次训练取平均", 3, "mean0"), *([("接着练，多教三样", 3, name)] if name != "mean0" else [])]


def doorway(name, since=3):
    """从第 since 底注起的每场 Boss，开打时的家底，都是一列数。等级换算成“主力牌型的底分比目标分高几番”，所以顺子、同花能放在一起比。"""
    z = np.load(OUT / f"score-{name}.npz")
    k = z["ante"] >= since
    up, flush = z["most"][k], (z["main"][k] == "Flush") * 1.0
    of = lambda what: np.array([_HAND[h][what] for h in z["main"][k]], float)
    level = np.log2((of("s_chips") + of("l_chips") * up + 35) * (of("s_mult") + of("l_mult") * up)) - np.log2(z["target"][k])  # 35 是五张牌自己的筹码
    return {"game": z["game"][k], "ante": z["ante"][k], "boss": z["boss"][k], "won": z["won"][k] * 1.0, "level": level, "glass": z["n_m_glass"][k] * 1.0, "steel": z["n_m_steel"][k] * 1.0,
            "room": z["room"][k] - 8.0, "tries": z["tries"][k] - 4.0, "tosses": z["tosses"][k] - 3.0, "held": z["held"][k] * 1.0, "flush": flush, "suit": flush * (z["suit"][k] - 0.3), "size": (z["size"][k] - 52) / 10}  # fmt: skip


def logistic(x, y, weight, start=None, ridge=1.0):
    """带权重的逻辑回归，返回系数。"""
    w = np.zeros(x.shape[1]) if start is None else start.copy()
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ w))
        step = np.linalg.solve((x * (weight * p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w)), x.T @ (weight * (y - p)) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-6:
            break
    return w


def lifts(name, draws=40):
    """把各阶段的 Boss 战放在一起，拟合“什么样的家底过得了”，每个阶段另外给一个数，表示家底一样时打得好多少。
    两个阶段之间过关的机会（对数几率）差多少 = 各组家底的差 × 系数 + 打得更好的那一份，第 3 到第 8 底注平均。误差按局重抽 draws 次。
    走到后面底注的都是没被淘汰的局，早的阶段淘汰得多，留下的家底偏好，所以等级这些占的比例会算少一点。"""
    files = [f for *_, f in ways(name)][1:]
    some, rng, cols = [doorway(f) for f in files], np.random.default_rng(0), [c for cs in GIVEN.values() for c in cs]
    antes, bosses = range(3, 9), sorted({b for z in some for b in np.unique(z["boss"])})
    x = np.concatenate([np.stack([*(z[c] for c in cols), z["level"] ** 2 / 10, z["level"] * (z["ante"] - 5.5), z["glass"] * (z["ante"] - 5.5), *((z["ante"] == a) * 1.0 for a in antes), *((z["boss"] == b) * 1.0 for b in bosses[1:]), *(np.full(len(z["ante"]), float(s == t)) for t in range(1, len(some)))], 1) for s, z in enumerate(some)])
    group = [*(g for g, cs in GIVEN.items() for _ in cs), "等级", "等级", "玻璃牌、钢铁牌"]
    stage, ante, won = np.concatenate([np.full(len(z["ante"]), s) for s, z in enumerate(some)]), np.concatenate([z["ante"] for z in some]), np.concatenate([z["won"] for z in some])
    game, n = np.concatenate([z["game"] for z in some]), max(int(z["game"].max()) for z in some) + 1
    at = [(a - 1, len(some) - 1 if b < 0 else b - 1) for a, b in STEPS if a < len(some)]
    names, first, out = [*GIVEN, BETTER], None, []
    for draw in range(draws + 1):
        weight = np.ones(len(won)) if not draw else np.concatenate([np.bincount(rng.integers(n, size=n), minlength=n)[z["game"]] for z in some]).astype(float)
        w = logistic(x, won, weight, first)
        first = w if first is None else first
        middle = {(s, a): (x[k, : len(group)] * weight[k, None]).sum(0) / weight[k].sum() for s in range(len(some)) for a in antes if weight[k := (stage == s) & (ante == a)].sum() > 0}
        rows = []
        for a, b in at:
            both = [t for t in antes if (a, t) in middle and (b, t) in middle]
            each = sum((middle[b, t] - middle[a, t]) * w[: len(group)] for t in both) / len(both)
            skill = lambda s: w[x.shape[1] - len(some) + s] if s else 0.0
            rows.append([*(sum(v for g, v in zip(group, each) if g == k) for k in GIVEN), skill(b) - skill(a)])
        out.append(rows)
    out, passed = np.array(out), np.array([[won[(stage == s) & (ante == a)].mean() for a in antes] for s in range(len(some))])
    share = out / out.sum(2, keepdims=True)
    np.savez_compressed(OUT / f"lifts-{name}.npz", steps=np.array(at), names=np.array(names), share=share[0], error=1.96 * share[1:].std(0, ddof=1), total=out[0].sum(1), passed=passed, games=n)
    print("\n".join(told_lifts(name)), flush=True)


def skill(names, since=4, draws=24):
    """第 since 底注起，家底、Boss、底注都一样时，后面几个版本比第一个多过几个百分点的 Boss：{名目: (多几个, 误差)}。
    几个版本的 Boss 战放在一起拟合，家底管一部分，剩下的归版本。误差按局重抽 draws 次。考试用的是同一批开局，所以几个版本的同一局一起抽。"""
    some, rng, cols = [doorway(n, since) for n in names], np.random.default_rng(0), [c for cs in GIVEN.values() for c in cs]
    antes, bosses = np.unique(np.concatenate([z["ante"] for z in some])), np.unique(np.concatenate([z["boss"] for z in some]))
    x = np.concatenate([np.stack([*(z[c] for c in cols), z["level"] ** 2 / 10, z["level"] * (z["ante"] - 5.5), z["glass"] * (z["ante"] - 5.5), *((z["ante"] == a) * 1.0 for a in antes), *((z["boss"] == b) * 1.0 for b in bosses[1:]), *(np.full(len(z["ante"]), float(s == t)) for t in range(1, len(some)))], 1) for s, z in enumerate(some)])
    won, game, k = np.concatenate([z["won"] for z in some]), np.concatenate([z["game"] for z in some]), len(some) - 1

    def more(w):  # 只把“哪个版本”换掉，全部 Boss 战平均的过关率差多少
        base = x[:, :-k] @ w[:-k]
        rate = lambda by: (1 / (1 + np.exp(-base - by))).mean()
        return [100 * (rate(by) - rate(0)) for by in w[-k:]]

    first, n = logistic(x, won, np.ones(len(won))), int(game.max()) + 1
    error = 1.96 * np.std([more(logistic(x, won, np.bincount(rng.integers(n, size=n), minlength=n)[game].astype(float), first)) for _ in range(draws)], 0, ddof=1)
    return dict(zip(names[1:], zip(more(first), error.tolist())))


ONE = {"升 1 级": "level", "多 1 张玻璃牌": "glass", "多 1 张钢铁牌": "steel", "手牌上限多 1 张": "room", "多 1 次出牌": "tries", "多 1 次弃牌": "tosses", "槽里多备 1 张塔罗牌": "held"}


def one_more(name, ante=8):
    """别的都一样，开打时再多一样东西，这个底注的 Boss 过关率平均涨多少：{名目: (几个百分点, 误差)}。只比了同一个版本自己的局，是相关，不是硬换出来的。"""
    z = {k: v for k, v in doorway(name, ante).items()}
    on = z["ante"] == ante
    z = {k: v[on] for k, v in z.items()}
    cols, bosses = [c for cs in GIVEN.values() for c in cs], np.unique(z["boss"])
    x = np.stack([*(z[c] for c in cols), np.ones(on.sum()), *((z["boss"] == b) * 1.0 for b in bosses[1:])], 1)
    one, w = np.ones(len(x)), logistic(x, z["won"], np.ones(len(x)))
    chance = lambda v, w: 1 / (1 + np.exp(-v @ w))
    p = chance(x, w)
    spread = np.linalg.inv((x * (p * (1 - p))[:, None]).T @ x + np.eye(len(w)))
    raw = np.load(OUT / f"score-{name}.npz")
    k = raw["ante"] == ante
    chips, mult = (np.array([(_HAND[h][f"s_{what}"] + 35 * (what == "chips"), _HAND[h][f"l_{what}"]) for h in raw["main"][k]], float) for what in ("chips", "mult"))
    base = lambda up: np.log2((chips[:, 0] + chips[:, 1] * up) * (mult[:, 0] + mult[:, 1] * up))
    out = {}
    for zh, c in ONE.items():
        more = x.copy()
        more[:, cols.index(c)] += base(raw["most"][k] + 1) - base(raw["most"][k]) if c == "level" else 1
        slope = ((chance(more, w) * (1 - chance(more, w)))[:, None] * more - (p * (1 - p))[:, None] * x).mean(0)  # 对系数求导，好从系数的误差算出涨幅的误差
        out[zh] = 100 * float((chance(more, w) - p).mean()), 196 * float(slope @ spread @ slope) ** 0.5
    return out


def alike(name, ante=8, low=18, high=21):
    """主力等级同样在 low 到 high 之间的局，每个阶段在这个底注的 Boss 过几成：[(阶段, 几场, 过几成)]。"""
    out = []
    for what, _, f in ways(name):
        if (OUT / f"score-{f}.npz").exists():
            z = np.load(OUT / f"score-{f}.npz")
            k = (z["ante"] == ante) & (z["most"] + 1 >= low) & (z["most"] + 1 <= high)
            if k.sum() >= 30:
                out.append((what, int(k.sum()), float(z["won"][k].mean())))
    return out


def homes(name, ante):
    """走到这个底注的 Boss 面前时，平均有些什么：主力等级、玻璃牌、钢铁牌、手牌上限、出牌和弃牌次数、槽里的塔罗牌。"""
    z = np.load(OUT / f"score-{name}.npz")
    k = z["ante"] == ante
    return {c: float(z[c][k].mean()) + (c == "most") for c in ("most", "n_m_glass", "n_m_steel", "room", "tries", "tosses", "held")}


def lifted(name):
    """[(从哪个阶段, 到哪个阶段, {来自哪里: (占几成, 误差)}, [每个底注的 Boss 过关率从多少到多少])]。没算过就返回空的。"""
    if not (OUT / f"lifts-{name}.npz").exists():
        return []
    z, stages = np.load(OUT / f"lifts-{name}.npz"), [w for w, *_ in ways(name)][1:]
    return [(stages[a], stages[b], {str(k): (float(v), float(e)) for k, v, e in zip(z["names"], z["share"][i], z["error"][i])}, [*zip(z["passed"][a].tolist(), z["passed"][b].tolist())]) for i, (a, b) in enumerate(z["steps"].tolist())]


def told_lifts(name):
    return [f"{a} → {b}：第 3 到 8 底注的 Boss 过关率 " + "，".join(f"{x:.0%}→{y:.0%}" for x, y in passed) + "。涨的部分：" + "，".join(f"{k} {v:.0%} ±{100 * e:.0f}" for k, (v, e) in some.items()) for a, b, some, passed in lifted(name)]


# ---------------------------------------------------------------- 六、钱从哪来，花到哪去

EARN = ("打过盲注", "剩下的出牌次数", "利息", "隐者", "标签", "别的")  # 别的：黄金牌、幸运牌、卖掉的消耗牌、火祭，还有 Boss 扣掉的
SPEND = ("天体包", "塔罗包", "标准包", "幻灵包", "货架上的星球牌", "货架上的塔罗牌", "优惠券", "刷新货架", "别的花销")
_PACK, _PRIZE, INVEST = dict(zip(("celestial", "arcana", "standard", "spectral"), SPEND)), {b["key"]: b["dollars"] for b in table("blinds")}, 25  # 投资标签一张给几元


def purse(job):
    """一局的账：第 1 到 8 底注，每一样进账、花销各几元，8 × (EARN + SPEND)。从打过上一个 Boss 以后的店算起，到这个 Boss 的奖金为止。每一步的钱都对得上。"""
    root, log = job
    env, rows = Env(int(root)), np.zeros((8, len(EARN) + len(SPEND)))
    o = env.observe()
    for a in log:
        kind, item, before = a[0], item_of(o, a), o["dollars"]
        put = lambda what, x, side=EARN: rows.__setitem__((k := min(max(o["ante"], 1), 8) - 1, j := side.index(what) + len(EARN) * (side is SPEND)), rows[k, j] + x)  # noqa: B023
        cost = 0
        if kind == "open_pack":
            cost, what = o["shop_packs"][a[1]][1], _PACK[item.split("_")[1]]
        elif kind in ("buy_card", "buy_and_use"):
            cost, what = o["shop"][a[1]][1], "货架上的星球牌" if item in PLANET_HAND else "货架上的塔罗牌" if item in TAROTS else "别的花销"
        elif kind == "buy_voucher":
            cost, what = o["shop_vouchers"][a[1]][1], "优惠券"
        elif kind == "reroll":
            cost, what = o["reroll_cost"], "刷新货架"
        elif kind == "reroll_boss":
            cost, what = 10, "别的花销"
        if cost:
            put(what, cost, SPEND)
        won = [e for e in env.step(a)[2] if e[0] == "blind_defeated"]
        after = env.observe()
        gain = after["dollars"] - before + cost
        for _, blind, income in won:
            spare, rest = o["hands_left"] - 1, income - _PRIZE[blind] - (o["hands_left"] - 1)
            for name, x in zip(EARN, (_PRIZE[blind], spare, rest % INVEST, 0, rest // INVEST * INVEST)):  # 利息最多 20 元，所以 25 的整数倍都是投资标签
                put(name, x)
            gain -= income
        put("隐者" if item == "c_hermit" and kind != "buy_card" else "标签" if kind == "skip_blind" else "别的", gain)
        o = after
    assert abs(rows[:, : len(EARN)].sum() - rows[:, len(EARN) :].sum() - (o["dollars"] - Env(int(root)).observe()["dollars"])) < 1e-6
    return rows


def purses(name, workers=8):
    """name 同 score。每局的账存成 purse-名目.npz：8,192 局 × 8 个底注 × 每一样。"""
    at, begun = OUT / f"{name}.npz" if name.startswith("ladder-") else rounds.path(name), time.time()
    x, logs = np.load(at), pickle.loads(gzip.decompress(at.with_name(f"{name}-logs.pkl.gz").read_bytes()))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        rows = np.stack(pool.map(purse, zip(x["root"], logs), chunksize=32))
    np.savez_compressed(OUT / f"purse-{name}.npz", rows=rows.astype(np.float32), stage=x["stage"])
    print(f"{name}：{len(rows):,} 局的账，{time.time() - begun:.0f} 秒", flush=True)


def money(name):
    """每个底注平均进账、花销各几元，只算打过这个底注的局：{底注: {名目: 元}}。没算过就是空的。"""
    if not (f := OUT / f"purse-{name}.npz").exists():
        return {}
    z = np.load(f)
    rows, stage = z["rows"], z["stage"]
    return {a: dict(zip((*EARN, *SPEND), rows[stage >= 3 * a, a - 1].mean(0).tolist())) for a in range(1, 9) if (stage >= 3 * a).sum() >= 50}


def early(name, ante=2, far=5, groups=5):
    """打过第 ante 底注时手里的钱，和后来怎么样。返回 ([(几局, 平均几元, 主力几级, 后来过第 far 底注的, 通关的, 到这时用过隐者的)]，按钱从少到多分 groups 堆；
    {主力几级: (几局, 钱少的一半后来过第 far 底注的, 钱多的一半)})，等级一样再比，钱就不是跟着等级变的。"""
    if not (f := OUT / f"purse-{name}.npz").exists():
        return [], {}
    z, q = np.load(f), np.load(OUT / f"score-{name}.npz")
    rows, stage = z["rows"][:, :ante], z["stage"]
    on = stage >= 3 * ante
    cash, level = Env(0).observe()["dollars"] + rows[..., : len(EARN)].sum((1, 2)) - rows[..., len(EARN) :].sum((1, 2)), np.zeros(len(stage))
    at = q["ante"] == ante
    level[q["game"][at]] = q["most"][at]
    pile, hermit = np.digitize(cash, np.quantile(cash[on], np.arange(1, groups) / groups)), rows[..., EARN.index("隐者")].sum(1) > 0
    some = [(int(k.sum()), float(cash[k].mean()), float(level[k].mean()), float((stage[k] >= 3 * far).mean()), float((stage[k] == 24).mean()), float(hermit[k].mean())) for g in range(groups) if (k := on & (pile == g)).any()]
    same = {}
    for v in np.unique(level[on]):
        k = on & (level == v)
        rich = cash >= np.median(cash[k])
        if k.sum() >= 1000:
            same[int(v)] = (int(k.sum()), *(float((stage[k & half] >= 3 * far).mean()) for half in (~rich, rich)))
    return some, same


GIFTS = (10, 20)


def gift(name, games=GAMES):
    """同样的开局，一开始多几元，别的不变：钱本身值多少。和 without 一样关着“拆包时用手里的牌”，所以和 usual 比。"""
    if (f := OUT / f"gift-{name}.npz").exists():
        return
    runs, roots = np.load(rounds.path(name))["runs"].tolist(), rounds.openings()[:games]
    nets, stock, start = pair(runs[0] if len(runs) == 1 else runs), min(goods(runs[0]), SKIPS), Env(0).observe()["dollars"]
    got = [play(nets, [(r, {"dollars": start + d}, 1.0, 0, stock) for r in roots], stock) for d in GIFTS]
    np.savez_compressed(f, stage=np.array(got), gifts=np.array(GIFTS))
    print(f"{name}：" + "，".join(f"多给 {d} 元 {(s == 24).mean():.2%}" for d, s in zip(GIFTS, got)), flush=True)


def gifted(name):
    """[(多给几元, 通关率, (多通关几个百分点, 误差), (多过几个底注, 误差))]，没打过就是空的。"""
    if not (f := OUT / f"gift-{name}.npz").exists():
        return []
    z = np.load(f)
    base = usual(name)[1][: z["stage"].shape[1]]
    return [(int(d), float((s == 24).mean()), rounds.versus(s == 24, base == 24), rounds.versus(s // 3, base // 3, 1)) for d, s in zip(z["gifts"], z["stage"])]


THRIFT = {  # 名目 → (管到第几底注, 花完以后利息不减的还准不准买)。打过第 1 底注的 Boss 以后，就算第 2 底注
    "第 1 底注只买隐者": (1, False), "前两个底注只买隐者": (2, False), "第 1 底注不动利息": (1, True), "前两个底注不动利息": (2, True),
}  # fmt: skip


def frugal(x, logp, until, tiers):
    """店里省着花的局面，不准的选项改成负无穷：不要钱的（离店、用掉或卖掉手里的牌）和隐者总是准；tiers 为真的，花完以后利息还是那么多的也准。拆开的包、选盲注不管。"""
    free = (x.item[..., MONEY.start + 1] <= 0) | (x.item[..., HERMIT] > 0)
    same = x.item[..., MONEY.start + 3] >= x.glob[:, TIER, None] - 1e-6
    early = (x.glob[:, ANTE_COLS].argmax(1) < until) & x.valid[:, LEAVE]
    return logp.masked_fill(early[:, None] & ~(free | same & (tiers[:, None] > 0)), -torch.inf)


@torch.no_grad()
def thrift(name, games=GAMES, workers=8, block=8192):
    """头一两个底注省着花，后面照常：现在是不是花多了。和 without 一样关着“拆包时用手里的牌”，所以和 usual 比。"""
    if (f := OUT / f"thrift-{name}.npz").exists():
        return
    runs, roots = np.load(rounds.path(name))["runs"].tolist(), rounds.openings()[:games]
    (fight, shop), stock = pair(runs[0] if len(runs) == 1 else runs), min(goods(runs[0]), SKIPS)
    jobs, crew, out = [(k, r) for k in range(len(THRIFT)) for r in roots], Crew(stock, 8, workers), []
    rule = torch.tensor([*THRIFT.values()], device=DEVICE)
    for lo in range(0, len(jobs), block):
        part = jobs[lo : lo + block]
        mine = rule[[k for k, _ in part]]
        crew.start([(r, None, 1.0, 0, stock) for _, r in part])
        drive(fight, shop, crew, lambda x, who: frugal(x, shop(x).logp, *mine[torch.from_numpy(np.asarray(who)).to(DEVICE)].unbind(1)).argmax(1), lambda x, _: decide(x, fight).greedy())  # noqa: B023
        done = crew.results()
        out += [done[j]["stage"] for j in range(len(part))]
        print(f"  打完 {lo + len(part):,} / {len(jobs):,} 局", flush=True)
    crew.close()
    stage = np.array(out).reshape(len(THRIFT), games)
    np.savez_compressed(f, stage=stage, rules=np.array([*THRIFT]))
    print(f"{name}：" + "，".join(f"{k} {(s == 24).mean():.2%}" for k, s in zip(THRIFT, stage)), flush=True)


def thrifty(name):
    """[(哪种省法, 通关率, (多通关几个百分点, 误差), (多过几个底注, 误差))]，没打过就是空的。"""
    if not (f := OUT / f"thrift-{name}.npz").exists():
        return []
    z = np.load(f)
    base = usual(name)[1][: z["stage"].shape[1]]
    return [(str(k), float((s == 24).mean()), rounds.versus(s == 24, base == 24), rounds.versus(s // 3, base // 3, 1)) for k, s in zip(z["rules"], z["stage"])]


# ---------------------------------------------------------------- 七、从存好的结果里算数，报告也用这几个


def factors(name, ante=8, won=True):
    """某个底注的 Boss、过了的（或者没过的）那些场，得分最高的一手平均是怎么乘出来的。底注里没有这样的场就返回 None。"""
    z = np.load(OUT / f"score-{name}.npz")
    on = (z["ante"] == ante) & (z["won"] == won)
    if not on.any():
        return None
    mean = lambda keys: [float(z[k][on].mean()) for k in keys]
    middle = lambda k: float(np.exp(np.log(z[k][on]).mean()))
    times = mean(f"x{i}" for i in range(len(FACTORS)))
    kinds = Counter(z["kind"][on].tolist())
    return {
        "n": int(on.sum()), "low": middle("low"), "high": middle("high"), "times": dict(zip(FACTORS, times)), "all": sum(times), "level": mean(["level"])[0], "from": dict(zip(LEVEL_FROM, mean(f"l{i}" for i in range(len(LEVEL_FROM))))),
        "cards": {m: (mean([f"n_{m}"])[0], dict(zip(CARD_FROM, mean(f"{m}{i}" for i in range(len(CARD_FROM)))))) for m in MADE}, "others": dict(zip(LEVEL_FROM, mean(f"o{i}" for i in range(len(LEVEL_FROM))))), "size": mean(["size"])[0], "kinds": {k: v / on.sum() for k, v in kinds.most_common()},
    }  # fmt: skip


def _rate(won):
    p = won.mean()
    return float(p), 1.96 * (p * (1 - p) / len(won)) ** 0.5


DOORS = {  # 走到第 8 底注 Boss 门口的局，按什么分堆：(哪一列, [(名字, 从, 到)])
    "主力牌型的等级": ("level", [("9 级以下", 0, 9), ("10 到 14 级", 10, 14), ("15 到 19 级", 15, 19), ("20 到 24 级", 20, 24), ("25 级以上", 25, 99)]),
    "牌组里的玻璃牌": ("n_m_glass", [("没有", 0, 0), ("1 到 2 张", 1, 2), ("3 到 4 张", 3, 4), ("5 张以上", 5, 99)]),
    "牌组里的钢铁牌": ("n_m_steel", [("没有", 0, 0), ("1 到 2 张", 1, 2), ("3 到 4 张", 3, 4), ("5 张以上", 5, 99)]),
}


def doors(name, ante=8):
    """走到这个底注 Boss 面前的局，按等级、玻璃牌、钢铁牌分堆，各过了几成：{名目: [(名字, 几局, (几成, 误差))]}。等级是得分最高那一手的。"""
    z = np.load(OUT / f"score-{name}.npz")
    here = z["ante"] == ante
    return {k: [(zh, int(on.sum()), _rate(z["won"][on])) for zh, a, b in some for on in [here & (z[col] >= a) & (z[col] <= b)] if on.any()] for k, (col, some) in DOORS.items()}


def gaps(name):
    """每个底注的 Boss，过了的和没过的，最高一手差几番、差在哪：[(底注, 过了几场, 没过几场, 过了的等级, 没过的等级, {哪样东西: 差几番})]。"""
    z, out = np.load(OUT / f"score-{name}.npz"), []
    for a in range(2, 9):
        won, lost = ((z["ante"] == a) & (z["won"] == w) for w in (True, False))
        out.append((a, int(won.sum()), int(lost.sum()), float(z["level"][won].mean()), float(z["level"][lost].mean()), {f: float(z[f"x{i}"][won].mean() - z[f"x{i}"][lost].mean()) for i, f in enumerate(FACTORS)}))
    return out


SUITED = (("不到 30%", 0, 0.3), ("30% 到 40%", 0.3, 0.4), ("40% 到 50%", 0.4, 0.5), ("一半以上", 0.5, 1.01))


def misses(name, since=3):
    """Boss 战输在哪：最高一手是不是主力牌型（升得最多的那种）。从第 since 底注算起，前面升得太少，还说不上主力。
    返回 {"antes": [(底注, 没过的里没凑出主力占几成, 过了的里占几成)], "all": 没过的一共几场、没凑出的占几成, "kinds": 没凑出时打的是什么,
    "bosses": [(Boss, 没过几场, 一共几场, 没过的里没凑出占几成, 凑出时过几成, 没凑出时过几成)], "mains": {主力是顺子还是同花: (几场, 没凑出占几成, 凑出时过几成)},
    "suits": 主力是同花的局 [(最多的一种花色占牌组几成, 几场, 没凑出占几成)], "suit": 主力是同花的局在第 5 底注，最多的一种花色平均占几成,
    "spare": 没凑出又没过的，几成打完时一次弃牌都不剩, "half": 没凑出的要是有一半能凑出来，通关率从多少变成多少}，Boss 按没过的场数从多到少。最后一项按现在凑出时的通过率粗算。"""
    z = np.load(OUT / f"score-{name}.npz")
    out = sum(z[f"l{i}"] for i in range(len(LEVEL_FROM))) < z["most"]  # 没凑出主力
    won, on = z["won"], z["ante"] >= since
    share = lambda x, k: float(x[k].mean()) if k.any() else None
    bosses = [(str(b), int((k & ~won).sum()), int(k.sum()), share(out, k & ~won), share(won, k & ~out), share(won, k & out)) for b in np.unique(z["boss"][on]) for k in [on & (z["boss"] == b)]]
    lost, more = on & ~won, 1.0
    for a in range(since, 9):
        k = z["ante"] == a
        if (k & out).any() and (k & ~out).any():
            more *= 1 + 0.5 * share(out, k) * (share(won, k & ~out) - share(won, k & out)) / share(won, k)
    p8 = float((z["stage"] == 24).mean())
    return {
        "spare": share(z["spare"] == 0, lost & out), "half": (p8, p8 * more), "mains": {m: (int(k.sum()), share(out, k), share(won, k & ~out)) for m in ("Straight", "Flush") for k in [on & (z["main"] == m)]},
        "suits": [(zh, int(k.sum()), share(out, k)) for zh, a, b in SUITED for k in [on & (z["main"] == "Flush") & (z["suit"] >= a) & (z["suit"] < b)]], "suit": share(z["suit"], (z["ante"] == 5) & (z["main"] == "Flush")),
        "antes": [(a, share(out, (z["ante"] == a) & ~won), share(out, (z["ante"] == a) & won)) for a in range(since, 9)], "all": (int(lost.sum()), share(out, lost)), "met": (share(won, on & ~out), share(won, on & out)),
        "kinds": {k: v / (lost & out).sum() for k, v in Counter(z["kind"][lost & out].tolist()).most_common(4)}, "bosses": sorted(bosses, key=lambda r: -r[1]),
    }  # fmt: skip


def taken(name):
    """拿走一样东西：[(名目, 通关率, (通关变了几个百分点, 误差), (多过几个底注, 误差))]，掉得最多的在前。"""
    f = OUT / f"without-{name}.npz"
    if not f.exists():
        return []
    z = np.load(f)
    base = usual(name)[1][: z["stage"].shape[1]]
    rows = [(str(k), float((s == 24).mean()), rounds.versus(s == 24, base == 24), rounds.versus(s // 3, base // 3, 1)) for k, s in zip(z["cases"], z["stage"])]
    return sorted(rows, key=lambda r: r[2][0])


def climbed(name):
    """每个阶段，最后一行是现在：[(阶段, 几次训练, 通关率, 平均过几个底注, 比上一个阶段多过几个底注, 多通关几个百分点)]，都是同一批开局。"""
    out, last = [], None
    for what, k, f in ways(name):
        if f.startswith("ladder") and not (OUT / f"{f}.npz").exists():
            continue
        s = np.load(OUT / f"{f}.npz")["stage"] if f.startswith("ladder") else rounds.stage(f)[:GAMES]
        out.append((what, k, float((s == 24).mean()), float((s // 3).mean()), last is not None and rounds.versus(s // 3, last // 3, 1), last is not None and rounds.versus(s == 24, last == 24)))
        last = s
    return out


def swapped(name, what=BEFORE[0]):
    """出牌、商店各用新的还是旧的，四种搭配：{(出牌, 商店): (通关率, 平均过几个底注)}。旧的是 what 这个阶段的。"""
    n = [*STAGES].index(what)
    f = OUT / f"swap-{name}-{n}.npz"
    if not f.exists() or not (OUT / f"ladder-{n}.npz").exists():
        return {}
    z, tell_ = np.load(f), lambda s: (float((s == 24).mean()), float((s // 3).mean()))
    return {("新", "新"): tell_(rounds.stage(name)[:GAMES]), ("新", "旧"): tell_(z["新出牌，旧商店"]), ("旧", "新"): tell_(z["旧出牌，新商店"]), ("旧", "旧"): tell_(np.load(OUT / f"ladder-{n}.npz")["stage"])}


def tell(name):
    out = []
    for ante, won in ((8, True), (8, False), (5, True), (5, False), (2, True)):
        if x := factors(name, ante, won):
            out += [f"第 {ante} 底注的 Boss，{'过了' if won else '没过'}的 {x['n']:,} 场：裸牌 {x['low']:,.0f} 分 → {x['high']:,.0f} 分，翻 {x['all']:.2f} 番；等级 {x['level']:.1f}，牌组 {x['size']:.1f} 张",
                    "  " + "，".join(f"{k} {v:.2f} 番（{v / x['all']:.0%}）" for k, v in x["times"].items()), "  等级来自：" + "，".join(f"{k} {v:.1f}" for k, v in x["from"].items()) + f"；另外 {sum(x['others'].values()):.1f} 级升在别的牌型上：" + "，".join(f"{k} {v:.1f}" for k, v in x["others"].items()),
                    *(f"  {dict(m_glass='玻璃牌', m_steel='钢铁牌', Blue='蓝封')[m]} {n:.1f} 张，来自：" + "，".join(f"{k} {v:.2f}" for k, v in by.items()) for m, (n, by) in x["cards"].items())]  # fmt: skip
    for k, some in doors(name).items():
        out.append(f"第 8 底注 Boss，按{k}分：" + "，".join(f"{zh} {p:.0%} ±{100 * e:.0f}（{n:,} 局）" for zh, n, (p, e) in some))
    out += [f"第 {a} 底注，过了 {w:,}、没过 {l:,}：等级 {x:.1f} 对 {y:.1f}，最高一手差 {sum(d.values()):.2f} 番，其中 " + "，".join(f"{k} {v:+.2f}" for k, v in d.items()) for a, w, l, x, y, d in gaps(name)]
    x = misses(name)
    out.append(f"第 3 到 8 底注没过的 {x['all'][0]:,} 场，{x['all'][1]:.0%} 没凑出主力牌型。凑出时过 {x['met'][0]:.0%}，没凑出过 {x['met'][1]:.0%}；没凑出又没过的，{x['spare']:.0%} 弃牌已经用完。每个底注：" + "，".join(f"{a}：{l:.0%} 对 {w:.0%}" for a, l, w in x["antes"]))
    out.append("主力是顺子、同花的：" + "，".join(f"{m} {n:,} 场，没凑出 {o:.0%}，凑出时过 {p:.0%}" for m, (n, o, p) in x["mains"].items()) + f"；没凑出的有一半能凑出来，通关 {x['half'][0]:.1%} → {x['half'][1]:.1%}")
    out.append("主力是同花的，按最多的一种花色占牌组几成分：" + "，".join(f"{zh} {n:,} 场，没凑出 {o:.0%}" for zh, n, o in x["suits"]) + f"；第 5 底注平均占 {x['suit']:.0%}")
    out += text.table(["Boss", "没过几场", "一共", "没过的里没凑出", "凑出时过", "没凑出时过"], [[b, l, n, *("" if v is None else f"{v:.0%}" for v in rest)] for b, l, n, *rest in x["bosses"]])
    say = lambda v, k=2: f"{v[0]:+.{k}f} ±{v[1]:.{k}f}"
    if rows := taken(name):
        out += ["", *text.table(["拿走什么", "通关", "通关变了几个百分点", "多过几个底注"], [[k, f"{p:.1%}", say(a, 1), say(b)] for k, p, a, b in rows])]
    out += ["", *text.table(["阶段", "通关", "平均过几个底注", "比上一阶段多过", "通关多几个百分点"], [[w, f"{p:.1%}", f"{m:.2f}", d and say(d) or "", q and say(q, 1) or ""] for w, _, p, m, d, q in climbed(name)])]
    out += ["", *told_lifts(name), "第 8 底注的 Boss，别的都一样，再多一样东西，过关率多几个百分点：" + "，".join(f"{k} {v:+.1f} ±{e:.1f}" for k, (v, e) in one_more(name).items())]
    out.append("同样 18 到 21 级，第 8 底注的 Boss 过几成：" + "，".join(f"{w} {q:.0%}（{n} 场）" for w, n, q in alike(name)))
    for what in BEFORE:
        if x := swapped(name, what):
            out += ["", *text.table([f"旧的是“{what}”", "通关", "平均过几个底注"], [[f"{a}出牌，{b}商店", f"{p:.1%}", f"{m:.2f}"] for (a, b), (p, m) in x.items()])]
    if x := money(name):
        out += ["", *text.table(["每个底注几元", *(f"第 {a} 底注" for a in x)], [[k, *(f"{v[k]:.1f}" for v in x.values())] for k in (*EARN, *SPEND)])]
        some, same = early(name)
        out.append("打过第 2 底注时手里的钱：" + "，".join(f"{c:.0f} 元（{n:,} 局，{v:.1f} 级）用过隐者的 {h:.0%}，过第 5 底注 {p:.0%}、通关 {w:.0%}" for n, c, v, p, w, h in some) + "。等级一样，钱少的一半和多的一半过第 5 底注：" + "，".join(f"{v} 级 {p:.0%} 对 {r:.0%}" for v, (_, p, r) in same.items()))
    out += [f"开局多给 {d} 元：通关 {p:.1%}，{say(a, 1)} 个百分点，多过 {say(b)} 个底注" for d, p, a, b in gifted(name)]
    out += [f"{k}：通关 {p:.1%}，{say(a, 1)} 个百分点，多过 {say(b)} 个底注" for k, p, a, b in thrifty(name)]
    return out


def main():
    what, names = (sys.argv[1] if len(sys.argv) > 1 else "tell"), sys.argv[2:] or ["mean0"]
    {"score": lambda: [score(n) for n in names], "without": lambda: [without(n) for n in names], "ladder": ladder, "lifts": lambda: [lifts(n) for n in names], "swap": lambda: [swap(n) for n in names], "purse": lambda: [purses(n) for n in names], "gift": lambda: [gift(n) for n in names], "thrift": lambda: [thrift(n) for n in names], "skill": lambda: print("\n".join(f"第 4 底注起，家底一样时，{n} 比 {names[0]} 过 Boss 的机会多 {v:+.2f} ±{e:.2f} 个百分点" for n, (v, e) in skill(names).items())), "tell": lambda: [print("\n".join(tell(n))) for n in names]}[what]()


if __name__ == "__main__":
    main()
