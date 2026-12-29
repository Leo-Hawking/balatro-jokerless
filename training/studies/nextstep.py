"""第 12 份报告用的数：先强化再用死神抄、省玻璃、几份平均够、游戏允许而网络选不了的动作、哪类决定亏得最多。不训练。报告见 report_next.py。

    python -m training.studies.nextstep count       # 把存好的牌局逐步重放，数一遍，存进 data/training/answers/（十几秒）
    python -m training.studies.nextstep             # 把每一组数打印一遍

对照测试的结果也在 data/training/answers/ 里：next-combo、next-early（从拆开的塔罗包接着打）、think-hoard（省玻璃）、think-regret、think-worst（哪类决定亏得最多）、
k-*（几份取平均、投票）。跑它们的脚本备份在 data/training/lab1228/ask/。
"""

import ast
import gzip
import json
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from balatro_rl import ENHANCEMENTS, Env

from ..encoding import FIELDS, GRID, HIDDEN, N_USE, NUMS, T, by_width, digits, masks_within, preview, rules, small_enough, upload, width
from ..pool import FINAL
from ..replay import goods
from ..runner import PLANET_HAND
from ..shopnet import PENDING, choices
from ..tarot import AIMED
from . import confirm_schools as test
from .answers import HERE, REWARD, by_part, cube, gap, load, same_games, win
from .ledger import BOSS, C

NAME, GAMES = "main-mean", 1024  # 数的是三次训练取平均的那个网络，每批开局 1,024 局
ENH = {"c_justice": "m_glass", "c_chariot": "m_steel", "c_magician": "m_lucky", "c_empress": "m_mult", "c_heirophant": "m_bonus", "c_lovers": "m_wild", "c_devil": "m_gold", "c_tower": "m_stone"}
PAIR = ("c_justice", "c_chariot")
KEEP = ("c_justice", "c_chariot", "c_empress", "c_heirophant", "c_strength")  # 数它们拿到手以后隔多久才用
SLOT = ("Small", "Big", "Boss")
_enh = np.unravel_index(np.arange(HIDDEN), [len(f) for f in FIELDS])[2]
GLASS = np.append(_enh == 1 + ENHANCEMENTS.index("m_glass"), [False] * 2)  # 牌的编号 → 是不是玻璃


# ---------------------------------------------------------------- 逐步重放，数一遍


def chunk(job):
    """重放一批牌局。返回：拆塔罗包的记录、战斗中用死神的记录、强化牌用上以后的下一步、选不了的动作、手里有玻璃时的每次出牌、各类决定做了几次、拿到手的塔罗牌隔几个盲注才用。"""
    part, lo, hi = job
    stock = goods(test.stem())
    roots = np.load(test.path(NAME, part))["root"][lo:hi]
    logs = pickle.loads(gzip.decompress(test.path(NAME, part, "-logs.pkl.gz").read_bytes()))[lo:hi]
    packs, deaths, used, missed, points = [], [], [], {}, Counter()
    seen, info, kept = [], [], []
    for g, (root, log) in enumerate(zip(roots, logs), lo):
        env, now, wait, blind, got = Env(int(root)), None, [], 0, {k: [] for k in KEEP}
        for a in log:
            o = env.observe()
            phase, held, hand = o["phase"], [k for k, _ in o["consumables"]], o["hand"]
            points[phase] += 1
            since(got, held, blind)
            if a[0] == "use" and held[a[1]] in KEEP:
                kept.append((held[a[1]], o["ante"], blind - got[held[a[1]]].pop(0)))
            blind += a[0] == "play_blind"
            for x in missing(o, env, stock):
                missed.setdefault(x, []).append((part, g))
            if phase == "tarot_pack":
                if now is None:
                    now = {"game": (part, g), "ante": o["ante"], "choices": o["pack_choices"], "pack": list(o["pack"]), "held": held, "marks": [x and x[2] for x in hand], "took": [], "aims": []}
                    packs.append(now)
                if a[0] == "pick":
                    now["took"].append(o["pack"][a[1]]), now["aims"].append(a[2])
            else:
                now = None
            if phase == "hand" and a[0] == "use":
                key = held[a[1]]
                if key == "c_death":
                    deaths.append({"game": (part, g), "ante": o["ante"], "source": hand[a[2][1]][2], "held": [k for k in held if k in PAIR]})
                elif isinstance(a[2], int):
                    wait.append((key, o["ante"], [hand[p][:2] for p in range(len(hand)) if a[2] >> p & 1 and hand[p]]))
            elif phase == "hand":
                picked = [hand[p][:2] if hand[p] else None for p in range(len(hand)) if a[1] >> p & 1]
                glass = sum(x is not None and x[2] == "m_glass" for x in hand)
                if a[0] == "play" and glass:
                    seen.append(o), info.append((part, g, o["ante"], a[1], o["target"] - o["chips"], o["hands_left"]))
                if wait:
                    after = env.clone()
                    after.step(a)
                    over = a[0] == "play" and after.observe()["phase"] not in ("hand", "lost")
                    used += [(key, ante, a[0] == "play", any(c in picked for c in cards), over) for key, ante, cards in wait]
                    wait = []
            env.step(a)
    return packs, deaths, used, missed, digits(seen) if seen else None, np.array(info, float).reshape(-1, 6), points, kept


def since(got, held, blind):
    """got 记着手里每张牌是第几个盲注拿到的：新来的补上，不见了的（卖掉的）划掉最早那张。"""
    for k in got:
        more = held.count(k) - len(got[k])
        got[k] = got[k][max(-more, 0) :] + [blind] * more


def missing(o, env, stock):
    """这一刻游戏允许、网络却选不了的动作，写成几类。星球牌留着、天体包不拿、商店外面卖牌这几类不算。
    前两类没有用处。商店外面卖牌当初也当成没用，其实不是：槽满了，蓝封给的星球会白丢，见 make_room。"""
    phase, legal = o["phase"], env.legal_actions()
    held = [k for k, _ in o["consumables"]]
    out = set()
    if phase == "hand":
        out |= {("战斗中", held[a[1]]) for a in legal if a[0] == "use" and a[2] is None and held[a[1]] not in PLANET_HAND}
        if len({k for k in held if k in AIMED}) > N_USE:
            out.add(("战斗中", "第三种塔罗牌"))
        return out
    offered = {a[:2] for a in choices(o, env, stock, PENDING) if a is not None}
    for a in legal:
        if a[:2] in offered:
            continue
        if a[0] == "use" and phase in ("tarot_pack", "spectral_pack") and held[a[1]] not in PLANET_HAND:
            out.add((phase, "手里要选目标的牌" if held[a[1]] in AIMED else held[a[1]]))
        if a[0] == "buy_voucher":
            out.add(("优惠券", o["shop_vouchers"][a[1]][0]))
    return out


@torch.no_grad()
def spared(raw, info):
    """手里有玻璃时的每次出牌：这一手保底多少分、计分的玻璃几张、保底能过关的出法里最少用几张玻璃（没有就是 99）。"""
    out = np.zeros((len(info), 3))
    for i, part in by_width(raw):
        rows = np.arange(len(info)) if i is None else i.cpu().numpy()
        for lo in range(0, len(rows), 2048):
            at, r = rows[lo : lo + 2048], type(part)(part.cards[lo : lo + 2048], part.nums[lo : lo + 2048])
            w, n = width(r.cards), r.nums[:, NUMS.index("n_hand")]
            hand = r.cards[:, :w]
            seen = preview(hand, n, rules(r))
            glass = (seen.scores * torch.as_tensor(GLASS, device=hand.device)[hand][:, None].float()).sum(-1)
            can = masks_within(n, r.nums[:, NUMS.index("forced")], w) & small_enough(r)
            did = (GRID[w].masks[None] == torch.as_tensor(info[at, 3].astype(np.int64), device=hand.device)[:, None]).long().argmax(1)[:, None]
            need = torch.as_tensor(info[at, 4], device=hand.device)[:, None]
            least = torch.where(can & (seen.sure >= need), glass, 99.0).amin(1)
            out[at] = torch.stack([seen.sure.gather(1, did)[:, 0], glass.gather(1, did)[:, 0], least], 1).cpu().numpy()
    return out


def count(workers=12):
    jobs = [(p, lo, lo + 32) for p in test.PARTS for lo in range(0, GAMES, 32)]
    with ProcessPoolExecutor(workers) as pool:
        got = list(pool.map(chunk, jobs))
    glass = [(x[5], spared(upload(*x[4]), x[5])) for x in got if x[4] is not None]
    missed = {}
    for x in got:
        for k, v in x[3].items():
            missed.setdefault(k, []).extend(v)
    out = {
        "packs": [r for x in got for r in x[0]], "deaths": [r for x in got for r in x[1]], "used": [r for x in got for r in x[2]],
        "missed": {k: (len(v), len(set(v))) for k, v in missed.items()}, "glass": np.concatenate([np.hstack(g) for g in glass]), "points": sum((x[6] for x in got), Counter()), "kept": [r for x in got for r in x[7]],
    }  # fmt: skip
    (HERE / "habits.pkl").write_bytes(gzip.compress(pickle.dumps(out), 4))
    print(f"数完 {len(jobs) * 32:,} 局")


def habits():
    f = HERE / "habits.pkl"
    return pickle.loads(gzip.decompress(f.read_bytes())) if f.exists() else None


N = GAMES * len(test.PARTS)


# ---------------------------------------------------------------- 先强化，再用死神抄


def copying():
    """三种场合各有多少机会、做了几次。

    两张都能拿的包里同时有死神和正义或战车：(次数, 两张都拿, 其中先强化, 其中死神抄的就是刚强化的那张)；
    槽里拿着正义或战车、包里有死神：(次数, 其中发出来的牌里没有同样强化的, 拿了死神的)；
    战斗中两种都在手里、先用了死神：(次数, 其中抄的已经是玻璃或钢铁, 抄的是没强化的)。"""
    x = habits()
    both = [p for p in x["packs"] if p["choices"] == 2 and "c_death" in p["pack"] and any(k in p["pack"] for k in PAIR)]
    took = [p for p in both if "c_death" in p["took"] and any(k in p["took"] for k in PAIR)]
    order = lambda p: min(p["took"].index(k) for k in PAIR if k in p["took"])
    first = [p for p in took if order(p) < p["took"].index("c_death")]
    hit = [p for p in first if p["aims"][order(p)] >> p["aims"][p["took"].index("c_death")][1] & 1]
    held = [p for p in x["packs"] if "c_death" in p["pack"] and any(k in p["held"] for k in PAIR)]
    none = [p for p in held if not any(ENH[k] in p["marks"] for k in PAIR if k in p["held"])]
    early = [d for d in x["deaths"] if d["held"]]
    marks = Counter(d["source"] for d in early)
    return {
        "两张都能拿": (len(both), len(took), len(first), len(hit)), "手里有、包里有": (len(held), len(none), sum("c_death" in p["took"] for p in held)),
        "其中手里有正义": sum("c_justice" in p["held"] for p in held), "战斗中": (len(early), marks["m_glass"] + marks["m_steel"], marks[None]), "用死神": len(x["deaths"]), "开包时手里有能用的": sum(any(k in AIMED for k in p["held"]) for p in x["packs"]), "塔罗包": len(x["packs"]),
    }  # fmt: skip


def placed():
    """强化牌用上以后：{牌: (用了几次, 接着就出牌的比例, 这时强化的牌就在这一手里的比例, 这一手过关的比例, 接着弃牌时把它弃掉的比例)}。"""
    out = {}
    for k in ("c_justice", "c_empress", "c_heirophant", "c_chariot"):
        x = np.array([u[2:] for u in habits()["used"] if u[0] == k], float)
        play = x[:, 0] == 1
        out[k] = (len(x), play.mean(), x[play, 1].mean(), x[play, 2].mean(), x[~play, 1].mean())
    return out


def waited():
    """拿到手里的塔罗牌隔几个盲注才用：{牌: (用了几次, 平均隔几个, 第一个盲注就用掉的比例)}。"""
    out = {}
    for k in KEEP:
        x = np.array([n for key, _, n in habits()["kept"] if key == k])
        out[k] = len(x), x.mean(), (x <= 1).mean()
    return out


def saving():
    """玻璃牌：(每局打出几张, 其中白打的, 稳过关的手里占几成, 白打的手占稳过关的几成, 打出去的玻璃当普通牌也够的)。白打：同一手牌里有别的稳过关打法，用的玻璃更少。"""
    part, game, ante, did, need, hands, sure, used, least = habits()["glass"].T
    won = (used > 0) & (sure >= need)
    waste = won & (least < used)
    spare = won & (sure / 2**used >= need)
    return used.sum() / N, (used - least)[waste].sum() / N, won.sum() / (used > 0).sum(), waste.sum() / won.sum(), spare.sum() / won.sum()


def lack():
    """游戏允许、网络选不了的：[(场合, 哪张牌, 每局几次, 几成的局碰到过)]，按几成的局排。"""
    return sorted(((*k, n / N, g / N) for k, (n, g) in habits()["missed"].items()), key=lambda r: -r[3])


# ---------------------------------------------------------------- 成对打出来的


def duel(name, base, other, on=None, arm=4):
    """同样的局面、同样的牌，两种做法之差：先把一个局面的几遍平均，再按局面算误差。
    返回 {"通关": (原来, 改了, 差, 误差), "底注": …, "奖励": …, "n": 局面数}。on(每个局面的第一行) 选局面。"""
    z = load(name)
    who, stage = z["who"], z["stage"]
    ids, first, back = np.unique(who[:, 0].astype(int), return_index=True, return_inverse=True)
    keep = np.ones(len(ids), bool) if on is None else on(who[first])
    out = {"n": int(keep.sum())}
    for zh, f in (("通关", win), ("底注", lambda s: np.asarray(s) // 3), ("奖励", lambda s: np.concatenate([[0], np.cumsum(REWARD)])[np.asarray(s) // 3])):
        a, b = (np.bincount(back[who[:, arm] == k], f(stage[who[:, arm] == k]), len(ids)) / np.bincount(back[who[:, arm] == k], minlength=len(ids)) for k in (base, other))
        out[zh] = a[keep].mean(), b[keep].mean(), *gap((b - a)[keep])
    return out


# ---------------------------------------------------------------- 几份取平均


def pile():
    """同样的 3,072 个开局：{名目: 每局通没通关}。两份的是三种搭配。"""
    read = lambda *names: np.concatenate([win(load(n)["stage"]) for n in names])
    out = {n: win(same_games(k)) for n, k in (("起点", "base"), ("一份", "main"), ("三份平均", "main-mean"), ("三份投票", "vote"))}
    out["两份平均"] = np.mean([win(load(f"two-{x}")["stage"]) for x in ("12", "13", "23")], 0)
    out |= {"六份平均": read("k-six"), "九份平均": read("k-nine"), "一半，三份平均": read("k-half3"), "一半，一份": read(*(f"k-half1-{p}" for p in test.PARTS))}
    if load("k-vote2-3") is not None:
        out["两份投票"] = read(*(f"k-vote2-{p}" for p in test.PARTS))
    return out


def more(names, draws=4000):
    """通关率按“上限 − 损失 ÷ 份数”走，用一、二、三份的成绩定出上限和损失，再推五份、七份。区间是把开局重抽 4,000 次得到的。
    返回 (上限, 损失, {份数: (通关率, 低, 高, 比三份多, 低, 高)})。"""
    x = np.stack([pile()[n] for n in names])
    k = np.arange(1, len(names) + 1)
    solve = np.linalg.pinv(np.stack([np.ones(len(k)), -1 / k], 1))
    rng = np.random.default_rng(0)
    some = np.stack([solve @ x[:, rng.integers(0, x.shape[1], x.shape[1])].mean(1) for _ in range(draws)])
    top, lost = solve @ x.mean(1)
    ends = lambda v: np.percentile(v, [2.5, 97.5])
    return top, lost, {m: (top - lost / m, *ends(some[:, 0] - some[:, 1] / m), lost * (1 / 3 - 1 / m), *ends(some[:, 1] * (1 / 3 - 1 / m))) for m in (1, 2, 3, 5, 7, 9)}


def rounds():
    """几对差，区间按三批开局。"""
    x = pile()
    pairs = [("三份平均", "一份"), ("三份投票", "三份平均"), ("六份平均", "三份平均"), ("九份平均", "三份平均"), ("一半，三份平均", "三份平均"), ("一半，三份平均", "起点"), ("一半，一份", "一份")]
    return {n: v.mean() for n, v in x.items()}, {p: by_part(x[p[0]] - x[p[1]]) for p in pairs}


# ---------------------------------------------------------------- 还有多少空间


def room():
    """这一代 9 个版本打同样的开局，(至少一个通关的, 全部通关的, 各版本平均)。"""
    x = [win(same_games(k)) for k in ("base", "main", "main-mean", "vote", "join", "join-mean")] + [win(load(f"two-{k}")["stage"]) for k in ("12", "13", "23")]
    x = np.stack(x)
    return x.any(0).mean(), x.all(0).mean(), x.mean(), len(x)


def games_needed(more_, sure=0.84):
    """要有八成把握看出通关率差 more_，两边各要打多少局。同一批开局成对比，差的波动按“取平均”减“起点”实测。"""
    d = win(same_games("main-mean")) - win(same_games("base"))
    return d.var(ddof=1) * ((1.96 + sure) / more_) ** 2


# ---------------------------------------------------------------- 哪类决定亏得最多

WHERE = {"tarot_pack": "塔罗包里拿哪张", "shop": "货架前", "standard_pack": "标准包里拿哪张", "blind_select": "打还是跳", "hand": "出哪几张、弃哪几张", "spectral_pack": "幻灵包里拿哪张"}


def tables(name="think-regret"):
    """每个局面一张 选项 × 遍数 的表，内容是“最后通关的机会”：死在这个底注里是 0，过了就用下一家店开头的估价，通关是 1。
    返回 [(哪类决定, 底注, 表)]，第 0 个选项是它自己选的。"""
    z = load(name)
    who, value = z["who"].astype(int), np.where(z["stopped"], z["chance"][:, 7], win(z["stage"]))
    out = []
    for k in np.unique(who[:, 0]):
        on = who[:, 0] == k
        x = who[on]
        table = np.zeros((x[:, 3].max() + 1, x[:, 4].max() + 1))
        table[x[:, 3], x[:, 4]] = value[on]
        out.append((list(WHERE)[x[0, 1]], x[0, 2], table))
    return out


def halves(t):
    """一半遍数挑最好的一项，另一半量它比自己选的多多少，再对调。挑和量分开，才不会把运气当本事。"""
    odd, even = t[:, 1::2].mean(1), t[:, ::2].mean(1)
    return ((even[odd.argmax()] - even[0]) + (odd[even.argmax()] - odd[0])) / 2


def apart(t):
    """选项之间真实的差别（方差）：看到的方差减去遍数不够带来的那部分。各选项共用种子，先减掉每一遍的平均。"""
    k, n = t.shape
    left = (t - t.mean(0) - (t.mean(1) - t.mean())[:, None]) ** 2
    return t.mean(1).var(ddof=1) - left.sum() / ((k - 1) * (n - 1)) / n


def regret(name="think-regret"):
    """单独一步还能抠出多少。{哪类决定: {...}}，都按通关的机会算。

    赚：试走 8 遍挑、另外 8 遍量，平均每步多多少（没有第二个像样选项的局面算 0）。差别：它最想选的几个选项之间真实差多少（标准差），区间是把局面重抽 2,000 次得到的。
    一遍：一个选项走一遍，结果上下波动多少。要走：两个选项差“差别”的 1.4 倍时，每个选项走几遍才有八成把握看得出来。"""
    z, n, rng = load(name), load("think-n"), np.random.default_rng(0)
    x, out = dict(zip(np.unique(z["who"][:, 0]).astype(int), tables(name))), {}
    for c, k in enumerate(WHERE):
        at = np.flatnonzero(n["n"][:, 0] == c)
        t = [x[i][2] if i in x else None for i in at]
        some = [v for v in t if v is not None]
        real = np.array([apart(v) for v in some])
        again = np.array([real[rng.integers(0, len(real), len(real))].mean() for _ in range(2000)])
        size = lambda v: float(np.sqrt(max(v, 0)))
        pairs = size(np.mean([(v[1:] - v[0]).var(1, ddof=1).mean() for v in some]))
        spread = size(real.mean())
        out[k] = {
            "局面": len(at), "赚": gap([0.0 if v is None else halves(v) for v in t]), "差别": (spread, *(size(v) for v in np.percentile(again, [2.5, 97.5]))),
            "一遍": size(np.mean([v.var(1, ddof=1).mean() for v in some])), "要走": (2.8 * pairs / max(1.41 * spread, 1e-9)) ** 2, "每局": n["n"][at, 2].mean() * len(at) / n["scan"][c],
        }  # fmt: skip
    return out


def sifted(name="sift", until=8):
    """成批地试：每一类做法硬换一次，(类, 平均多多少, 误差, 几个局面, 每局碰到几次)，按把握从高到低排。until：只看前几个底注的局面。"""
    z = load(name)
    who, tags = z["who"].astype(int), z["tags"]
    value = np.where(z["stopped"], z["chance"][:, 7], win(z["stage"]))
    total, times = np.zeros((len(tags), 2)), np.zeros((len(tags), 2))
    np.add.at(total, (who[:, 0], who[:, 3]), value)
    np.add.at(times, (who[:, 0], who[:, 3]), 1)
    more_ = (total / times) @ [-1, 1]
    out = []
    for t, k in enumerate(z["kinds"]):
        on = (tags[:, 0] == t) & (tags[:, 4] <= until)
        if on.any():
            out.append((ast.literal_eval(str(k)), *gap(more_[on]), int(on.sum()), float(z["often"][t])))
    return sorted(out, key=lambda r: -(r[1] - r[2] / 1.96))


def recheck():
    """看着亏得最多的几十手，换一批牌再各走 96 遍。每个局面 (哪类决定, 第一遍看着亏多少, 复查亏多少, 误差, 复查最好的是第几个选项)。
    第一遍挑中的是哪个选项就复查哪个，不在复查里重新挑，免得又把运气当本事。"""
    z = load("think-worst")
    first = {k: t for k, (_, _, t) in zip(np.unique(load("think-regret")["who"][:, 0]).astype(int), tables("think-regret"))}
    out = []
    for k, (kind, _, t) in zip(np.unique(z["who"][:, 0]).astype(int), tables("think-worst")):
        d = first[k][1:] - first[k][0]
        best = 1 + int((d.mean(1) - d.std(1, ddof=1) / d.shape[1] ** 0.5).argmax())  # 和 think.py 挑局面时用的是同一个标准
        again = t[best] - t[0]
        out.append((kind, d[best - 1].mean(), again.mean(), 1.96 * again.std(ddof=1) / len(again) ** 0.5, best))
    return out



# ---------------------------------------------------------------- 拆包时用手里的牌：打开以后，没练过的网络怎么用

STRONG = {"c_justice": "m_glass", "c_chariot": "m_steel", "c_empress": "m_mult", "c_heirophant": "m_bonus", "c_lovers": "m_wild", "c_devil": "m_gold", "c_tower": "m_stone", "c_magician": "m_lucky"}


def _packs(job):
    """逐步重放，每个拆开的塔罗包、幻灵包记一行：手里有什么、包里有什么、每一步用了或拿了哪张、贴在哪几张牌上（牌按用之前的样子记）。"""
    root, log, g = job
    env, now, out = Env(int(root)), None, []
    pointed = lambda o, x: [o["hand"][i][:5] for i in ([i for i in range(len(o["hand"])) if x >> i & 1] if isinstance(x, int) else x or ())]
    for a in log:
        o = env.observe()
        if o["phase"] in ("tarot_pack", "spectral_pack"):
            if now is None:
                now = dict(game=g, ante=o["ante"], kind=o["phase"], choices=o["pack_choices"], pack=list(o["pack"]), held=[k for k, _ in o["consumables"]], moves=[])
                out.append(now)
            if a[0] in ("use", "pick"):
                key = o["consumables"][a[1]][0] if a[0] == "use" else o["pack"][a[1]]
                now["moves"].append((a[0], key, pointed(o, a[2]) if key in AIMED else [], o["last_used"]))
        else:
            now = None
        env.step(a)
    return out


def opened(workers=10):
    """打开“拆包时用手里的牌”，同样的 3,072 个开局、同一个取平均的网络，没有训练：{通关率、和不打开时的差、…}，和每个拆开的包。
    牌局存在 answers/handy-open.npz（跑法见 lab1228/ask/open6.py），第一次读会重放一遍，十几秒。"""
    z = load("handy-open")
    if z is None: return None
    f = HERE / "handy-packs.pkl"
    if not f.exists():
        logs = pickle.loads(gzip.decompress((HERE / "handy-open-logs.pkl.gz").read_bytes()))
        with ProcessPoolExecutor(workers) as ex:
            f.write_bytes(pickle.dumps([x for r in ex.map(_packs, zip(z["root"], logs, range(len(logs))), chunksize=64) for x in r]))
    old = np.concatenate([np.load(test.path("main-mean", p))["stage"][:len(z["root"]) // len(test.PARTS)] for p in test.PARTS])
    return dict(now=win(z["stage"]), old=win(old), use=z["use"], packs=pickle.loads(f.read_bytes()), n=len(z["root"]))


def chains(packs):
    """先强化（用手里的或拿包里的），再用死神照着抄刚强化的那张：每次一行 (游戏, 强化哪种, 强化是用手里的吗, 死神是用手里的吗)。
    还有死神抄了什么、愚者变成了什么、手里有强化牌包里有死神时怎么做的。"""
    made, copied, fools, chance = [], Counter(), Counter(), Counter()
    for p in packs:
        fresh = []  # 刚强化出来的牌：(牌, 哪张塔罗牌, 用手里的吗)
        for how, key, aim, last in p["moves"]:
            if key in STRONG:
                fresh += [((c[0], c[1], STRONG[key], c[3], c[4]), key, how == "use") for c in aim]
            elif key == "c_death" and len(aim) == 2:
                src = aim[1]  # 右边那张不变，左边的变成它
                copied[how, "玻璃牌" if src[2] == "m_glass" else "钢铁牌" if src[2] == "m_steel" else "别的强化牌" if src[2] else "带蜡封或版本的牌" if src[3] or src[4] else "没强化的牌"] += 1
                if hit := next((x for x in fresh if x[0] == src), None): made.append((p["game"], hit[1], hit[2], how == "use"))
            elif key == "c_fool" and how == "use":
                fools[last] += 1
        if p["kind"] == "tarot_pack" and set(p["held"]) & set(PAIR) and "c_death" in p["pack"]:
            used, took = any(m[0] == "use" and m[1] in PAIR for m in p["moves"]), any(m[1] == "c_death" for m in p["moves"])
            chance["先贴再拿死神" if used and took else "只拿死神" if took else "只贴" if used else "都没有"] += 1
    return made, copied, fools, chance


def handy_used():
    """打开选项以后，没练过的网络用了什么：通关率和不打开时的差、每种牌每局几次、先强化再抄几次、手里有正义或战车而包里有死神时怎么做、死神抄了什么、愚者变成了什么。"""
    x = opened(); made, copied, fools, chance = chains(x["packs"])
    d = x["now"] * 1.0 - x["old"]
    used = Counter(k for p in x["packs"] for how, k, *_ in p["moves"] if how == "use")
    return {"通关": (x["now"].mean(), x["old"].mean(), d.mean(), 1.96 * d.std(ddof=1) / len(d) ** 0.5), "每局用几次": x["use"].mean(), "用过的局": (x["use"] > 0).mean(), "每种每局几次": {k: round(v / x["n"], 3) for k, v in used.most_common()},
            "先强化再抄": (len(made), len({m[0] for m in made})), "手里有强化、包里有死神": dict(chance), "死神抄了": dict(copied), "愚者变成": dict(fools)}


KINDS = ("combo", "death", "fool", "other")  # 手里有强化或花色牌、包里有死神或神秘生物；手里有死神；手里有愚者；别的


def handy_try():
    """拆着包、手里有能用的牌的 1,700 个真实局面，从这里接着打（handy6.py），同样的牌各打 3 遍：选项关着；打开、随它自己；打开、第一步和它反着来。
    返回 {类: {"n": 几个局面, "close": 关着的通关率, "open": 打开的, "diff": 打开减关着, "used": 它第一步就用的占几成, "right": 它用了的，用减不用, "miss": 它没用的，硬用减它自己}}，差都是 (差, 95% 误差)。"""
    z = load("handy-try")
    if z is None: return None
    who, v = z["who"], win(z["stage"]) * 1.0
    n = int(who[:, 1].max()) + 1; m = np.full((n, 3), np.nan)
    for k in range(3):
        on = who[:, 3] == k; c = np.bincount(who[on, 1], minlength=n)
        m[c > 0, k] = np.bincount(who[on, 1], v[on], n)[c > 0] / c[c > 0]
    kind = np.zeros(n, int); kind[who[:, 1]] = who[:, 0]
    first = z["first"].astype(bool)
    dif = lambda d: (d.mean(), 1.96 * d.std(ddof=1) / len(d) ** 0.5)
    out = {}
    can = np.isfinite(m[:, 2])  # 有得用才打第三种；手里只有用不出去的（比如还没用过别的牌时的愚者），就只有前两种
    for name, on in [(k, kind == i) for i, k in enumerate(KINDS)] + [("all", kind >= 0)]:
        u, q = on & first & can, on & ~first & can
        out[name] = dict(n=int(on.sum()), close=m[on, 0].mean(), open=m[on, 1].mean(), diff=dif(m[on, 1] - m[on, 0]), used=u.sum() / (u.sum() + q.sum()), right=dif(m[u, 1] - m[u, 2]), miss=dif(m[q, 2] - m[q, 1]))
    return out


def handy_miss():
    """上次硬做过“先贴再抄”的 800 个局面（next-combo），打开选项以后，没练过的网络第一步会不会贴；它不贴的，硬做一套值多少，它给“贴”的机会有多大。
    只有正义的：(几个局面, 第一步就贴的占几成, 会贴的局面硬做的差, 不贴的硬做的差, 不贴的里面给贴的机会不到 1% 的占几成)。差都是 (差, 95% 误差)。"""
    z = load("handy-miss")
    if z is None: return None
    on, pick, d = z["just"], z["pick"], z["d"]
    dif = lambda q: (d[q].mean(), 1.96 * d[q].std(ddof=1) / q.sum() ** 0.5)
    return int(on.sum()), pick[on].mean(), dif(on & pick), dif(on & ~pick), (z["prob"][on & ~pick] < 0.01).mean()

# ---------------------------------------------------------------- 外部审计以后补查的


def third():
    """手里有正义、包里有死神的 546 个局面（next-combo），三种做法：照它自己打、只指定先贴、指定先贴再抄。中间那种上一版漏报了，是外部审计找出来的。
    返回 {名目: {"n": 几个, "rate": 三种的通关率, "first": 只先贴减它自己, "both": 整套减它自己, "more": 整套减只先贴, "told": 价值头估的三种涨多少（贴完、贴完再抄、只抄）, "real": 前两种实测涨多少}}。
    差是 (差, 95% 误差)；told、real 用训练的奖励算（一局打满是 1）。名目里的 rare、some 是它没先贴的，按打开选项以后没练过的网络给“先贴”的机会到没到 1% 分。"""
    z, h = load("next-combo"), load("handy-miss")
    if z is None or h is None: return None
    w, n = z["who"], len(h["just"])
    pays = np.concatenate([[0], np.cumsum(REWARD)])[z["stage"] // 3]
    each = lambda v: np.stack([np.bincount(w[w[:, 4] == k, 0], v[w[:, 4] == k], n) / np.bincount(w[w[:, 4] == k, 0], minlength=n) for k in (0, 2, 1)], 1)
    m, r, told = each(win(z["stage"]) * 1.0), each(pays), z["value"][:, 1:] - z["value"][:, :1]
    just, pick, rare = h["just"], h["pick"], h["prob"] < 0.01
    kinds = {"all": just, "took": just & pick, "some": just & ~pick & ~rare, "rare": just & ~pick & rare, "same": just & z["same"], "other": just & ~z["same"]}
    return {k: {"n": int(on.sum()), "rate": m[on].mean(0), "first": gap((m[:, 1] - m[:, 0])[on]), "both": gap((m[:, 2] - m[:, 0])[on]), "more": gap((m[:, 2] - m[:, 1])[on]),
                "told": np.nanmean(told[on], 0), "real": (gap((r[:, 1] - r[:, 0])[on]), gap((r[:, 2] - r[:, 0])[on]))} for k, on in kinds.items()}


AUDIT = {"vote": (0.0308, 0.0189), "main-mean": (0.0346, 0.0215)}  # 外部审计在旧的 3,072 个开局上量的，每个触发的局面多几成，95% 误差


def last_shop():
    """最后一家店别急着走，换 8,192 个没用过的开局确认（lastshop.more）：{打法: {"n": 开局, "p8": 它自己打的通关率, "hit": 触发几局, "cash": 离店时剩的钱（中位）, "arms": [(通关率, 触发的局面里比马上离店多多少, 摊到全部开局多多少)],
    "rich": 钱在 45 元以上时“卖不卖随它”差多少, "off": 审计量的比这次多多少, "pool": 两次合起来}}。"""
    out = {}
    for name in ("vote", "main-mean"):
        if (x := load(f"lastshop-{name}")) is None: continue
        won, n = win(x["end"]) * 1.0, len(x["root"])
        base, arms = won[:, :, 0].mean(1), []
        for w in range(won.shape[2]):
            d = won[:, :, w].mean(1) - base; whole = np.zeros(n); whole[x["game"]] = d
            arms.append((won[:, :, w].mean(), gap(d), gap(whole)))
        rich, sold = x["cash"] >= 45, won[:, :, 3].mean(1) - base
        far, mine = AUDIT[name], arms[2][1]; w = [1 / v[1] ** 2 for v in (far, mine)]  # 审计那次和这一次按误差合起来
        out[name] = {"n": n, "p8": gap(win(x["stage"]) * 1.0), "hit": len(won), "tries": won.shape[1], "cash": float(np.median(x["cash"])), "arms": arms, "rich": (int(rich.sum()), gap(sold[rich])),
                     "off": (far[0] - mine[0], (far[1] ** 2 + mine[1] ** 2) ** 0.5), "pool": ((w[0] * far[0] + w[1] * mine[0]) / sum(w), sum(w) ** -0.5)}
    if len(out) == 2:
        a, b = (win(load(f"lastshop-{k}")["stage"]) * 1.0 for k in ("vote", "main-mean")); out["vote"]["ahead"] = gap(a - b)
    return out


def steps_through():
    """同样 8,192 个新开局，两种打法各过到第几底注：{打法: (过了第 1 到第 8 底注的占几成, 走到那一关的局里过了几成)}。"""
    out = {}
    for name in ("vote", "main-mean"):
        if (x := load(f"lastshop-{name}")) is not None:
            passed = np.array([(x["stage"] >= 3 * k).mean() for k in range(9)]); out[name] = passed[1:], passed[1:] / passed[:-1]
    return out


def credits():
    """λ 会不会把隔得远的功劳弄丢（credit.py）：取平均的网络照训练时那样按概率抽，2,880 局普通开局，每个商店决定用不同的 λ 各算一次优势（通关那一列，1 是必胜）。
    λ=1 是一直等到最后的真实结果。每一类都减去同一时候（同一底注、同一个盲注前）全部决定的平均，因为训练时也要减平均，整体偏高偏低不影响学什么。
    true 那几列先把估价按时候校准到真的赢的比例（各配一条直线，分两半互相拟合），再算一遍：开练头几次更新，价值头要做的就是这件事。
    返回 {"games", "n", "low": 估的比真的低多少 (平均, 误差), "first": 开局第一个决定 (估, 真), "solo": 三份各自练到最后 11 次更新时，同样抽着打的通关率, "ante": 各底注 [(估, 真)], "rows": [(名目, 几次, λ=0.9, λ=1, 少记, 校准后 λ=0.9, 校准后少记)], "noise": {λ: 波动},
    "blind": 审计提的另一种算法，同一家店里不打折、隔一个盲注才乘 0.9：(离店, 波动)}，成对的都是 (平均, 95% 误差)，按局聚类。"""
    z = load("credit")
    if z is None: return None
    at = np.lexsort((np.arange(len(z["game"])), z["game"])); g, place, kind, card, ante, free, v, won = (z[k][at] for k in ("game", "place", "kind", "card", "ante", "free", "value", "won"))
    free, v, won, place = free > 0, v.astype(float), won.astype(float), np.unique(place, return_inverse=True)[1]; names, tarots = z["names"].tolist(), list(T)
    end = np.r_[g[1:] != g[:-1], True]; left = np.flatnonzero(end)[np.cumsum(np.r_[False, end[:-1]])] - np.arange(len(g)); by = np.argsort(left, kind="stable"); cut = np.searchsorted(left[by], np.arange(left.max() + 2))

    def gae(v, lam):  # 和 joint.credit 一样，从每局最后一个决定往回算
        d, out, acc = np.where(end, won, np.r_[v[1:], 0]) - v, np.zeros(len(v)), np.zeros(g.max() + 1)
        for k in range(left.max() + 1):
            i = by[cut[k] : cut[k + 1]]; out[i] = acc[g[i]] = d[i] + lam * acc[g[i]]
        return out

    fixed = v.copy()
    for p in range(place.max() + 1):
        for half in (0, 1):
            a, b = (place == p) & (g % 2 != half), (place == p) & (g % 2 == half)
            if a.sum() > 50: fixed[b] = np.clip(np.polyval(np.polyfit(v[a], won[a], 1), v[b]), 0, 1)
    pl, gg = place[free], g[free]; n_p = np.bincount(pl)

    def same(x, on):  # 比同一时候的平均高多少；“同一时候的平均”自己的误差也算进去
        x, on = x[free], on[free]; r = x - (np.bincount(pl, x) / n_p)[pl]; n = on.sum(); mean = r[on].mean()
        inf = np.where(on, r - mean, 0) / n - (np.bincount(pl[on], minlength=len(n_p))[pl] / n) * r / n_p[pl]
        return mean, 1.96 * float(np.sqrt((np.bincount(gg, inf) ** 2).sum()))

    old, true, old2, true2 = gae(v, 0.9), gae(v, 1.0), gae(fixed, 0.9), gae(fixed, 1.0)
    assert np.abs(old - z["win"][at][:, z["lams"].tolist().index(0.9)]).max() < 1e-5
    did = lambda k: kind == names.index(k); keep = did("buy_card") & (card >= 0)
    rows = [("离店", did("leave_shop")), ("买塔罗牌留着", keep)] + [(k, keep & (card == tarots.index(k))) for k in ("c_strength", "c_justice", "c_chariot", "c_death")]
    rows += [("从包里拿塔罗牌", did("pick") & (card >= 0)), ("用手里的牌", did("use")), ("换货", did("reroll")), ("开包", did("open_pack")), ("买优惠券", did("buy_voucher")), ("买星球牌", did("buy_and_use"))]
    low = won[free] - v[free]; w = np.bincount(gg, low - low.mean())
    begin = np.r_[True, g[1:] != g[:-1]]; own = [json.loads(x) for k in (131, 132, 133) for x in (HERE.parent / f"T8-T8121-s{k}-main" / "metrics.jsonl").read_text().splitlines()[-11:]]; own = [r["plans"]["free"][:2] for r in own if "free" in r["plans"]]
    return {"games": len(np.unique(g)), "n": int(free.sum()), "first": (v[begin].mean(), won[begin].mean()), "solo": sum(n * x[-1] for n, x in own) / sum(n for n, _ in own), "low": (low.mean(), 1.96 * float(np.sqrt((w**2).sum())) / len(low)), "ante": [(v[free & (ante == k)].mean(), won[free & (ante == k)].mean()) for k in range(1, 9)],
            "rows": [(k, int((on & free).sum()), same(old, on), same(true, on), same(true - old, on), same(old2, on), same(true2 - old2, on)) for k, on in rows], "noise": {f"{x:g}": float(z["win"][at][free, i].std()) for i, x in enumerate(z["lams"])},
            "blind": (same(z["win"][at][:, -1].astype(float), did("leave_shop")), float(z["win"][at][free, -1].std()))}


MET = {"正义+死神": 1460, "战车+死神": 783, "手里有死神": 2291, "别的+死神": 1983, "别的": 5781}  # 取平均的网络打 8,192 局，拆包时手里、包里都有能用在牌上的牌，每一类有几局遇上（twice.py 开头印的）


def two_steps():
    """拆包时估价看两步（twice.py）：同样的局面，看一步和看两步，选不选都还是网络自己定。第一步会变的那些局面，两种各打几遍，同一批种子；第一步不变的没有打。
    返回 {名目: {"n": 看了几个局面, "used": 第一步用手里的，看一步、看两步各占几成, "moved": 第一步会变的占几成, "played": 打了几个, "one", "two": 打了的那些各通关几成, "diff": 差, "game": 摊到每局}}。没有死神的那类两种估价一样，不会变。"""
    z = load("twice")
    if z is None: return None
    kind, moved = z["kind"], z["changed"]; n = np.bincount(z["where"], minlength=len(kind))
    v = np.stack([np.bincount(z["where"], win(z["stage"][:, k]), len(kind)) / np.maximum(n, 1) for k in (0, 1)], 1); d = v[:, 1] - v[:, 0]
    out = {}
    for k in dict.fromkeys(kind.tolist()):
        on = kind == k; did = on & moved & (n > 0)
        if did.sum() > 5: out[k] = {"n": int(on.sum()), "used": z["used"][on].mean(0), "moved": moved[on].mean(), "played": int(did.sum()), "one": v[did, 0].mean(), "two": v[did, 1].mean(), "diff": gap(d[did]), "game": MET[k] / 8192 * moved[on].mean() * np.array(gap(d[did]))}
    did = moved & (n > 0); each = np.array([v["game"] for v in out.values()])
    out["合起来"] = {"n": len(kind), "used": z["used"].mean(0), "moved": moved.mean(), "played": int(did.sum()), "one": v[did, 0].mean(), "two": v[did, 1].mean(), "diff": gap(d[did]), "game": (each[:, 0].sum(), (each[:, 1] ** 2).sum() ** 0.5)}
    return out


def make_room():
    """打牌时先腾一个槽，好接住蓝封给的星球（makeroom.py）。局面取自取平均的网络打的 8,192 个没用过的开局，每局最多一个。触发只看当时看得见的：保底分够过关、留着的蓝封比空槽多、手里有能用在牌上的塔罗牌。
    返回 {"n": 几个局面, "times": 每种打几遍, "own": 照它自己打, "room": 先用掉手里一张, "diff": 差, "often": 几成的局遇得上, "game": 摊到每局, "guess": 价值头自己估涨多少, "by": [(用掉哪张, 几个, 差)]}。"""
    z = load("makeroom")
    if z is None: return None
    w, v = z["who"], win(z["stage"]) * 1.0; n = w[:, 0].max() + 1; each = np.bincount(w[:, 0], minlength=n) / 2; on = each > 0
    m = np.stack([np.bincount(w[w[:, 2] == k, 0], v[w[:, 2] == k], n) for k in (0, 1)], 1)[on] / each[on][:, None]; d = m[:, 1] - m[:, 0]
    kind = np.zeros(n, int); kind[w[:, 0]] = w[:, 3]; kind, names, often = kind[on], {i: k for k, i in T.items()} if isinstance(T, dict) else list(T), float(z["n_games"] / z["n_all"])
    many = [k for k in np.unique(kind) if (kind == k).sum() > 50]; rest = ~np.isin(kind, many)
    return {"n": len(m), "times": int(each.max()), "own": m[:, 0].mean(), "room": m[:, 1].mean(), "diff": gap(d), "often": often, "game": tuple(often * x for x in gap(d)), "guess": float(z["gain"][z["gain"] > -5].mean()),
            "by": sorted(((names[k], int((kind == k).sum()), gap(d[kind == k])) for k in many), key=lambda x: -x[1]) + ([("其他", int(rest.sum()), gap(d[rest]))] if rest.sum() > 30 else [])}


def gain_guess():
    """审计建议专门养一个网络，预测“换个做法能多赢多少”。先拿成批试过的 21,888 个对照试：按局分五份，用四份拟合（做法的类别、局面的统计数、商店网络自己的内部特征，岭回归），预测没看过的那一份。
    返回 {"n": 几个, "true": 同一类里真实差别的标准差, "noise": 光凭运气的标准差, "r": 同一类里预测和实测的相关, "best": 预测最高的 1% (预测, 实测), "good": 预测为正的 (占几成, 预测, 实测), "worst": 预测最低的一成 (预测, 实测)}，实测是 (平均, 95% 误差)。"""
    z = load("gain-guess")
    if z is None: return None
    k, real, guess = z["kind"], z["real"], z["guess"]
    within = lambda v: v - (np.bincount(k, v) / np.bincount(k))[k]
    top, low, good = guess >= np.quantile(guess, 0.99), guess <= np.quantile(guess, 0.1), guess > 0
    return {"n": len(k), "true": max(within(real).var() - z["noise"].mean(), 0) ** 0.5, "noise": z["noise"].mean() ** 0.5, "r": float(np.corrcoef(within(guess), within(real))[0, 1]),
            "best": (guess[top].mean(), gap(real[top])), "good": (good.mean(), guess[good].mean(), gap(real[good])), "worst": (guess[low].mean(), gap(real[low]))}


def keep_rule(sd=0.563, games=6144, bar=0.02):
    """原来定的“涨满 2 个百分点才换掉旧的”有多严：真的涨了 g 的一轮，考 6,144 局能过线的机会。sd 是同一批开局上两个网络输赢之差的标准差（投票和取平均的比，976 局不同）。返回 {真涨多少: 机会}。"""
    from math import erf
    return {g: 0.5 * (1 + erf((g - bar) / (sd / games**0.5) / 2**0.5)) for g in (0.0, 0.005, 0.01, 0.015, 0.02, 0.03)}


# ---------------------------------------------------------------- 按过关率的倒数给 Boss 加权

BOOK = ("base", "main", "main-mean", "vote")  # 练之前、单次训练、三次取平均、三次投票，存好的牌局合起来看


def _fights(names):
    """[(第几局, 底注, Boss 编号, 过没过, 走到哪里)]，和一共几局。"""
    out, off = [], 0
    for n in names:
        z = load(f"ledger-{n}"); a = z["antes"]; b = a[a[:, C["boss1"]] >= 0]
        out.append(np.stack([b[:, 0] + off, b[:, C["ante"]], b[:, C["boss1"]], b[:, C["won"]], b[:, C["stage"]]], 1)); off += int(z["games"])
    return np.concatenate(out).astype(int), off


def bosses():
    """每种 Boss：过关率、倒数权重（平均是 1）、每局碰几次，都按 BOOK 合起来算；要是和不难的 Boss 一样好过，能多通关多少；
    练的时候一场的输赢平均给多大的奖惩（价值头知道 Boss 是谁，过关率 p 的一场，奖惩的方差是 p(1-p)），它占全部的几成，按倒数加权以后占几成。
    后两样按取平均和投票两种打法算。"""
    x, n = _fights(BOOK); y, m = _fights(("main-mean", "vote"))
    names = [i for i in range(len(BOSS)) if (x[:, 2] == i).any()]
    rate = {i: x[x[:, 2] == i, 3].mean() for i in names}; w = {i: 1 / rate[i] for i in names}
    mean = sum(w[i] * (x[:, 2] == i).mean() for i in names); w = {i: v / mean for i, v in w.items()}
    now = {i: y[y[:, 2] == i, 3].mean() for i in names if (y[:, 2] == i).any()}
    easy = [i for i, p in now.items() if p > 0.94 and BOSS[i] not in FINAL]
    bell = BOSS.index("bl_final_bell")
    signal = {i: (y[:, 2] == i).sum() * p * (1 - p) for i, p in now.items()}
    total, weighed = sum(signal.values()), sum(signal[i] * w[i] ** 2 for i in signal)
    out = {}
    for i in names:
        cost = 0.0
        for a in range(1, 9):
            q = (y[:, 2] == i) & (y[:, 1] == a)
            if q.sum() < 5: continue
            like = (y[:, 1] == a) & (y[:, 2] == bell if a == 8 else np.isin(y[:, 2], easy))
            ok = q & (y[:, 3] == 1)
            cost += q.sum() / m * (y[like, 3].mean() - y[q, 3].mean()) * ((y[ok, 4] == 24).mean() if ok.any() else 0)
        out[BOSS[i]] = dict(rate=rate[i], weight=w[i], often=(x[:, 2] == i).sum() / n, cost=cost, share=signal.get(i, 0) / total, weighed=signal.get(i, 0) * w[i] ** 2 / weighed)
    return out


def boss_antes():
    """取平均的网络：走到并打过第 1 到第 8 底注 Boss 的局，各占几成。"""
    z = load("ledger-main-mean"); a = z["antes"]; stage = a[np.unique(a[:, 0], return_index=True)[1], C["stage"]]
    return [(stage >= 3 * k).sum() / int(z["games"]) for k in range(1, 9)]


def boss_swap():
    """第 8 底注用标签重抽 Boss，打和跳各走一遍的那批局面（half.py late）。最后的 Boss 只有两种，重抽就是换成另一种。
    返回 [(在小盲还是大盲跳, 本来是谁, 打的通关率, 跳的通关率, 现在奖励的差, 按倒数加权以后奖励的差)]，奖励都按第 8 底注的奖励是 1 来算。"""
    z, w = load("late"), {b: v["weight"] for b, v in bosses().items()}
    kinds = z["kinds"].tolist(); v, who = cube(z, win(z["stage"])); out = []
    for t, where in ((1, "小盲"), (2, "大盲")):
        for j, b in enumerate(kinds):
            play, skip = (v[who[:, 0] == t][:, j, k].mean() for k in (0, 1))
            out.append((where, b, play, skip, skip - play, skip * w[kinds[1 - j]] - play * w[b]))
    return out


def boss_practice():
    """上次专门在 Boss 门口练的场数，和练完以后同样的家底从门口开打，过关率涨了多少：{Boss: (门口几场, 底注开头几场, 涨多少, 95% 误差)}。没有考过的只有场数。"""
    from ..reporting.report_schools import practised
    f = lambda n, p: test.OUT / f"bosses-{n}-{p}.npz"
    kinds = np.load(f("base", test.PARTS[0]), allow_pickle=True)["kinds"].tolist()
    d = np.concatenate([(lambda u, v: u.reshape(*u.shape[:2], -1).mean(2) - v.reshape(*v.shape[:2], -1).mean(2))(*(np.load(f(n, p), allow_pickle=True)["door"] for n in ("main-mean", "base"))) for p in test.PARTS])
    grow = {b: (d[:, j].mean(), 1.96 * d[:, j].std(ddof=1) / len(d) ** 0.5) for j, b in enumerate(kinds)}
    count = {b: tuple(practised("main", k, b)[:, 1].sum() for k in ("door", "ante")) for b in BOSS}
    return {b: (*n, *grow.get(b, (None, None))) for b, n in count.items() if n[0]}

def main():
    if sys.argv[1:] == ["count"]:
        return count()
    for f in (copying, handy_used, handy_try, handy_miss, third, last_shop, credits, two_steps, make_room, gain_guess, keep_rule, bosses, boss_swap, boss_practice, boss_antes, placed, waited, saving, lack, rounds, room, regret):
        print(f"\n## {f.__name__}：{f.__doc__.splitlines()[0]}")
        got = f()
        for k, v in got.items() if isinstance(got, dict) else enumerate(got if isinstance(got, (list, tuple)) else [got]):
            print("  ", k, v)


if __name__ == "__main__":
    main()
