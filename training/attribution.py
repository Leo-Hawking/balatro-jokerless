"""第一版归因：通关率是从哪来的。都不训练，四块分开量。

    python -m training.attribution score mean0     # 从存好的牌局重放：Boss 那一手的分是哪几样乘出来的，等级、强化牌又是从哪来的。只用处理器，约 2 分钟
    python -m training.attribution without mean0   # 从策略手里一样一样拿走，同样的开局再打一遍，通关率各掉多少
    python -m training.attribution ladder          # 每个阶段练完的策略，都打同一批开局
    python -m training.attribution swap mean0      # 出牌、商店各换回刚开始冲第 8 底注时的那一个
    python -m training.attribution                 # 只读存好的结果

开局都是 rounds.py 考试用的那 8,192 个的前 GAMES 个，所以每一行都能成对地比。
拿走一样东西以后没有让它重新练，所以掉的是上限：重新练过的话，它会用别的补回来一些。
"""

import gzip
import itertools
import math
import multiprocessing
import pickle
import sys
import time
from collections import Counter

import numpy as np
import torch
from balatro_rl import HANDS, Env

from . import rounds
from .ante_two import DATA
from .confirm_plans import play_out
from .crew import Crew, drive
from .encoding import CODE, NEED, C, H, table
from .replay import goods
from .runner import PLANET_HAND, Stock
from .schools import pair
from .shopnet import called
from .tarot import decide

OUT, GAMES = DATA / "attribution", 4096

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
    返回 [(底注, Boss, 过没过, 目标分, 总分, 实际得分, 牌型, 等级, 翻几番 × 6, 裸牌多少分, 算出来多少分, 等级来源 × 6, 三种牌的来源 × 5 × 3, 牌组里这三种牌各几张, 牌组几张)]。"""
    game, root, log, *how = job  # how：开局状态和目标分倍数，测试时用
    env, rows, origin, opened = Env(int(root), *how), [], {}, False  # origin：槽位里的星球牌是谁给的；opened：正在拆的天体包是不是买的
    grown = {h: np.zeros(len(LEVEL_FROM)) for h in HANDS}
    made, best = {m: np.zeros(len(CARD_FROM)) for m in MADE}, None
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
        for e in env.step(a)[2]:
            if e[0] == "blind_started":
                best = [] if o["next_blind"] == "Boss" else None
                total, target = 0.0, o["targets"][2]
            elif e[0] == "hand_scored":
                if best is not None:
                    total += e[4]
                    if not dark and (not best or e[4] > best[0]):
                        best = [e[4], e[1], levels[e[1]], hand, a[1]]
            elif e[0] in ("blind_defeated", "won", "lost"):
                if best:
                    score, k, level, cards, picked = best
                    scoring, held = split(cards, picked, k)
                    boss = o["blinds"][2]
                    parts, low, high = shares(k, level, scoring, held if boss != "bl_hook" else [], boss)
                    deck = [c for zone in ("hand", "unseen", "discard") for c in o[zone] if c]
                    rows.append((game, o["ante"], boss, e[0] != "lost", target, total, score, k, level, *parts, low, high, *grown[k], *np.concatenate([made[m] for m in MADE]), *(sum(m in c[2:5] for c in deck) for m in MADE), len(deck)))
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
        *(f"{m}{i}" for m in MADE for i in range(len(CARD_FROM))), *(f"n_{m}" for m in MADE), "size")  # fmt: skip


def score(name, workers=12):
    x, begun = np.load(rounds.path(name)), time.time()
    logs = pickle.loads(gzip.decompress(rounds.path(name, tail="-logs.pkl.gz").read_bytes()))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        rows = [r for part in pool.imap(trace, [(g, r, l) for g, (r, l) in enumerate(zip(x["root"], logs))], chunksize=32) for r in part]
    OUT.mkdir(exist_ok=True)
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


def without(name, games=GAMES, only=None):
    """同一批开局，每种拿走一样东西各打一遍，混在一起打，省时间。照常打的那一份已经考过，不重打。"""
    runs, begun, cases = np.load(rounds.path(name))["runs"].tolist(), time.time(), [k for k in WITHOUT if k != "照常" and (only is None or k in only)]
    roots, level = rounds.openings()[:games], int(goods(runs[0]))
    end = play(pair(runs[0] if len(runs) == 1 else runs), [(r, None, 1.0, 0, Stock(level, ",".join(WITHOUT[k]))) for k in cases for r in roots], goods(runs[0]))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"without-{name}.npz", cases=np.array(cases), stage=end.reshape(len(cases), games))
    print(f"{name}：{len(cases)} 种，各 {games:,} 局，{time.time() - begun:.0f} 秒", flush=True)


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
FIRST = "每过一个底注都给分"  # 换回旧的出牌、旧的商店时，用这个阶段的


def ladder(games=GAMES):
    """每个阶段的几次训练平分这批开局。存下动作记录，好看等级、强化牌是哪个阶段涨起来的。"""
    OUT.mkdir(exist_ok=True)
    roots = rounds.openings()[:games]
    for n, (what, runs) in enumerate(STAGES.items()):
        if (f := OUT / f"ladder-{n}.npz").exists():
            continue
        begun, logs, stage, each = time.time(), [], [], np.array_split(np.arange(games), len(runs))
        for run, mine in zip(runs, each):
            got = play_out(run, 0, [roots[i] for i in mine], workers=8, most=9)
            logs, stage = logs + got[0], stage + got[1].tolist()
        f.with_name(f"ladder-{n}-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))
        np.savez_compressed(f, stage=np.array(stage), root=np.array(roots), what=what, runs=np.array(runs))
        print(f"{what}：通关 {np.mean(np.array(stage) == 24):.2%}，平均过 {np.mean(np.array(stage) // 3):.2f} 个底注，{time.time() - begun:.0f} 秒", flush=True)


def swap(name, games=GAMES):
    """新的出牌配旧的商店，旧的出牌配新的商店。旧的是 FIRST 那几次训练，平分这批开局。商店开放到哪一档，跟着商店网络走。"""
    run, roots, out = np.load(rounds.path(name))["runs"].tolist()[0], rounds.openings()[:games], {}
    new, old = pair(run), STAGES[FIRST]
    for key in ("新出牌，旧商店", "旧出牌，新商店"):
        out[key] = []
        for r, mine in zip(old, np.array_split(np.arange(games), len(old))):
            was, stock = pair(r), goods(r if key.endswith("旧商店") else run)
            out[key].append(play((new[0], was[1]) if key.endswith("旧商店") else (was[0], new[1]), [(roots[i], None, 1.0, 0, stock) for i in mine], stock))
        out[key] = np.concatenate(out[key])
        print(f"{key}：通关 {(out[key] == 24).mean():.2%}", flush=True)
    np.savez_compressed(OUT / f"swap-{name}.npz", **out)


def main():
    what, names = (sys.argv[1] if len(sys.argv) > 1 else "tell"), sys.argv[2:]
    {"score": lambda: [score(n) for n in names], "without": lambda: [without(n) for n in names], "ladder": ladder, "swap": lambda: [swap(n) for n in names]}[what]()


if __name__ == "__main__":
    main()
