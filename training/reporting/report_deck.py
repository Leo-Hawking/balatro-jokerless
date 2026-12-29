"""改造牌组这一阶段的统计报告，一个网页文件：python -m training.reporting.report_deck

只读存好的结果，几秒写出 data/training/reports/ 里的第 6 份。正文在 report_deck_text.py。要先跑完这些（R 是正式训练的运行名，S 是它的起点）：

    python -m training.studies.confirm_deck                                   # 没用过的开局上的成绩，逐步重放
    python -m training.studies.special S1 R1 S2 R2                             # 开局送特殊牌组，练之前和练之后
    python -m training.studies.gifts R --only 蓝封 死神 --without 最后一击前 只学 --games 1024   # 蓝封和死神，照规则打还能加多少。S 也要
    python -m training.studies.cards R --games 512；再加 --part 叠；再加 --part 放   # 每种强化值多少，叠加再复制值多少，贴在哪张牌上值多少
    python -m training.studies.anatomy 91 92 93                               # 确认局里每个盲注一行，看为什么输、什么样的局走得远
    python -m training.studies.forks R                                        # 什么时候开标准包划算。旧配方的四个配对试验也要：起点没有标准包，不会挑
    python -m training.studies.forks T8-T862-s82-five --pack Voucher --games 2048 --keep 2000   # 店里的优惠券，扣掉价钱还值不值，只量了一个策略
    python -m training.studies.full_evidence S --only 优惠券                   # 开局白送一张优惠券值多少，上一阶段量过
"""

import json
import pickle
from collections import Counter

import numpy as np

from ..ante_two import DATA
from ..encoding import SLOTS
from ..studies import anatomy, cards, confirm, forks, gifts, special
from ..studies.confirm_deck import NO_CARDS, NO_GHOST, OUT, cases, legs
from ..studies.confirm_full import FULL, START, gather, load
from ..studies.full_evidence import NOTHING
from ..studies.full_evidence import load as evidence
from ..studies.journey import ANTES
from ..studies.pilots import final
from . import reports
from .charts import columns, diagram, dots, page, table
from .report_full import ANTE, by_ante, count, plus, read, size
from .report_joint import one, pct

TWO = [("上一阶段", "--s0"), ("练完", "--s1")]
PAIRS = ("mlp", "five")  # 配对试验：旧配方，和五点都用上的新配方。各从四个起点练 100 次更新
BUYER = "T8-T862-s82-five"  # 只拿这一个策略量过在店里买优惠券值不值


def interval(x):
    """平均数和 95% 区间。每次训练只有一个数的，按训练之间的差别算；每次训练有一整行牌局的（训练 × 局，局数不齐的补 nan），只按牌局的运气算。"""
    x = np.asarray(x, float)
    if x.ndim == 1:
        return confirm.interval(x)
    mean = np.nanmean(x, 1).mean()
    wide = 1.96 * (np.nanvar(x, 1, ddof=1) / (~np.isnan(x)).sum(1)).sum() ** 0.5 / len(x)
    return mean, mean - wide, mean + wide


above = lambda x: interval(x)[1] > 0
half = lambda x: (lambda m, low, high: (m, high - m))(*interval(x))
gap = lambda x: "{}&nbsp;±{:.2f}".format(plus(half(x)[0]), half(x)[1])  # 表格里不要在 ± 前面换行
won = lambda stage: np.asarray(stage) // 3  # 打过几个盲注 → 过了几个底注


def watched(path=reports.path("watch")):
    """回放网页里的六局：每局一个字典，见 watch.py。加上最后一关打到多少分。"""
    text = path.read_text()
    found = json.JSONDecoder().raw_decode(text[text.index("const D=") + 8 :])[0]
    for g in found["games"]:
        last = g["steps"][-1]
        g["end"] = g["scenes"][-1]["name"], last["c"] + (last.get("score") or [0])[-1], last["t"]
    return {k: found[k] for k in ("run", "total", "mean", "won", "games")}


class Data:
    def __init__(self, tag="deck", out=OUT):
        todo = cases(tag)
        self.seeds, self.runs = list(todo), {s: c[FULL][0] for s, c in todo.items()}
        self.starts = {s: c[START][0] for s, c in todo.items()}
        self.legs = {s: legs(r)[1:] for s, r in self.runs.items()}  # 这个阶段的几段
        self.cfg = {s: [json.loads((DATA / r / "config.json").read_text()) for r in rs] for s, rs in self.legs.items()}
        names = list(next(iter(todo.values())))
        self.p = {n: gather(todo, n, out=out) for n in names}  # 训练 × (过第 1 到第 8 底注的比例, 平均过几个)
        self.stage = {n: np.concatenate([load(s, n, out) for s in self.seeds]) for n in names}
        self.each = {n: [pickle.loads((out / f"{s}-{n}.pkl").read_bytes()) for s in self.seeds] for n in names}  # 每次训练按底注的统计
        self.trip = {n: sum(x, Counter()) for n, x in self.each.items()}
        self.best = max((pickle.loads((out / f"{s}-farthest.pkl").read_bytes()) for s in self.seeds), key=lambda x: x[2])  # 走得最远的一局：(开局种子, 动作记录, 打过几个盲注)
        self.games = len(load(self.seeds[0], FULL, out))
        self.replayed = sum(n[1, "start"] for n in self.each[FULL])
        self.size = size(self.runs[self.seeds[0]])
        self.curve, self.logs = [], []
        for rs in self.legs.values():  # 几段首尾相接，更新次数接着数
            at, points, rows = 0, [], []
            for r in rs:
                points += [(at + e["update"], e["antes"]) for e in read(r, "evals.jsonl") if e["update"] or not at]
                log = read(r, "metrics.jsonl")
                rows += log
                at += len(log)
            self.curve.append(points), self.logs.append(rows)
        # ---- 各项小实验，每次训练一份。不是每次训练都做了
        self.tested = [s for s, r in self.runs.items() if forks.path(r).exists() and cards.path(r, 512).exists()]
        self.of = {"starts": [self.starts[s] for s in self.tested], "runs": [self.runs[s] for s in self.tested]}
        both = self.of["starts"] + self.of["runs"]
        self.special = {r: special.played(r) for r in both}
        self.kinds = special.kinds()
        self.alone = special.alone()  # 牌组只有一种改动的那几组
        self.steps = {who: special.prices(np.mean([f(r) for r in self.of["runs"]], 0), special.steps()) for who, f in (("实际", lambda r: won(self.special[r]["stage"])), ("它以为", special.believed))}  # 改牌组每一段值多少
        self.price = {w: special.prices(np.mean([won(self.special[r]["stage"]) for r in self.of[w]], 0), special.parts()) for w in ("starts", "runs")}
        self.blue = {r: gifts.load(r, 1024) for r in both}
        self.cards = {r: cards.load(r, 512) for r in self.of["runs"]}
        self.pairs = {t: {s: f"T8-T86{i}-s8{i}-{t}" for i, s in enumerate(range(91, 95), 1)} for t in PAIRS}
        self.forks = {r: json.loads(forks.path(r).read_text()) for r in (*self.pairs["mlp"].values(), *self.of["runs"])}
        self.fights = {n: anatomy.tables(n, self.seeds) for n in (START, FULL)}  # 每个打过的盲注一行，每次训练一张表
        self.strikes = [anatomy.habits(x, self.games) for x in anatomy.struck(FULL, self.seeds)]  # 手里有了必过的牌以后怎么找蓝封，每次训练一份
        self.small = {(a, h): anatomy.purpose(FULL, self.seeds, a, h) for a in ((1, 2), (3, 4), (5, 6, 7, 8)) for h in ("High Card", "Pair")}  # 小牌打来干什么，每次训练一行
        self.late = {n: np.concatenate([np.load(anatomy.path(s, n, "late.npz"))["x"] for s in self.seeds]) for n in (START, FULL)}  # 走到第 8 底注的局，牌组什么样
        self.pushed = np.concatenate([np.load(anatomy.path(s, FULL, "late.npz"))["pushed"] for s in self.seeds])  # 每局用了几张换花色的塔罗牌，见 anatomy.pushed
        self.acts = anatomy.acts(FULL, self.seeds)  # 平均每局做几次这种决定
        self.watch = watched()
        self.fire = {k: np.subtract(x["fire"], x["rest"]) for k, x in json.loads((DATA / self.watch["run"] / "fire.json").read_text()).items()}  # 要拿火祭的每个局面：拿它比改拿第二选择多过几个底注
        self.step = {k: np.array(x) for k, x in json.loads((DATA / self.watch["run"] / "fire-1001177-246.json").read_text())}  # 回放第 5 局第 246 步，每种选法往后打 512 次各过几个底注
        self.same = np.array([won(np.load(DATA / r / f"roots_{self.cfg[s][-1]['updates']}.npz")["stage"]) for s, r in self.runs.items()])  # 几个练完的策略打同样的 2,048 个开局
        self.tickets = json.loads(forks.path(BUYER, forks.VOUCHER).read_text())
        found = [evidence(r) for r in self.starts.values()]
        self.gain = {k: np.array([(won(x[k]) - won(x[NOTHING])).mean() for x in found]) for k in found[0] if k != NOTHING}
        self.gifted = len(found[0][NOTHING])
        self.trial = {t: np.array([won(final(r)).mean() for r in rs.values()]) for t, rs in self.pairs.items()}
        self.built = {t: np.array([won(special.played(r)["stage"]) for r in rs.values()]) for t, rs in self.pairs.items()}  # 配对试验打随机改过的牌组：起点 × 局

    def per(self, name, ante, key, over="start"):
        """每局平均。over 换成别的名目，就是每家店、每场战斗平均。"""
        n, at = self.trip[name], lambda k: (ante, *(k if isinstance(k, tuple) else (k,)))
        return n[at(key)] / max(n[at(over)], 1)

    def rate(self, name, ante, slot):
        n = self.trip[name]
        return n[ante, slot, "won"] / max(n[ante, slot, "games"], 1)

    def hands(self, name, ante):
        """这个底注里各种牌型占出牌次数的比例。"""
        n = self.trip[name]
        got = {k[2]: v for k, v in n.items() if k[:2] == (ante, "hand")}
        return {h: v / sum(got.values()) for h, v in got.items()}

    def whole(self, name, *key, antes=ANTES):
        """几个底注合起来的总数。"""
        return sum(self.trip[name][(a, *key)] for a in antes)

    def sent(self, name, which="runs"):
        """开局送一样东西（gifts 里的名目），每局多过几个底注：训练 × 局。which 是 runs 或 starts。"""
        return np.array([won(self.blue[r][name]["stage"]) - won(self.blue[r][gifts.NOTHING]["stage"]) for r in self.of[which]], float)

    def kept(self, name, which="runs"):
        """开局送一样东西，每个打过的盲注平均留住几张蓝封。"""
        return np.mean([self.blue[r][name]["blue"] for r in self.of[which]])

    def worth(self, name):
        """送几张强化牌（cards 里的名目）：(每局多过几个底注，训练 × 局, 价值头自己估多几个, 通关的比例)。"""
        gains, guess, top = [], [], []
        for x in self.cards.values():
            base = x[cards.NOTHING]
            gains.append(won(x[name]["stage"]) - won(base["stage"]))
            guess.append(np.mean(x[name]["guess"]) - np.mean(base["guess"]))
            top.append((np.array(x[name]["stage"]) == 24).mean())
        return np.array(gains, float), np.mean(guess), np.mean(top)

    def fork(self, name, old=False):
        """同一个商店局面开标准包比直接走多过几个底注：训练 × 局面，不齐的补 nan，没有这种局面的训练跳过。old 是旧配方练 100 次更新的四个策略。"""
        found = [np.subtract(x["open"], x["leave"]) for r in (self.pairs["mlp"].values() if old else self.of["runs"]) if (x := self.forks[r].get(name))]
        out = np.full((len(found), max(map(len, found))), np.nan)
        for row, x in zip(out, found):
            row[: len(x)] = x
        return out

    def ticket(self, name):
        """离店时买得起店里的优惠券，买比不买多过几个底注：(平均, 95% 区间的一半)。name 是 forks 里的分组或者优惠券的名字。只量了一个策略，区间只含牌局的运气。"""
        more = np.subtract(self.tickets[name]["open"], self.tickets[name]["leave"])
        return more.mean(), 1.96 * more.std() / len(more) ** 0.5

    def decks(self, kind, which="runs"):
        """送特殊牌组的局，每局过几个底注：训练 × 局。"""
        return np.array([won(self.special[r]["stage"][self.kinds[kind]]) for r in self.of[which]], float)


def antes_chart(d):
    a, b = (d.p[n].mean(0)[:8] for n in (START, FULL))
    change = d.p[FULL] - d.p[START]
    data = table(["", *ANTE, "平均过几个"], [[label, *map(one, d.p[n].mean(0)[:8]), f"{d.p[n][:, 8].mean():.2f}"] for n, (label, _) in zip((START, FULL), TWO)]
                 + [["变化（百分点）", *("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in interval(c))).replace("-", "−") for c in change.T[:8]), "{:+.2f} [{:+.2f}, {:+.2f}]".format(*interval(change[:, 8])).replace("-", "−")]])  # fmt: skip
    return columns(ANTE, [(label, x, color) for (label, color), x in zip(TWO, (a, b))], 1, np.arange(0, 1.01, 0.25), lambda x, *_: pct(x) if x >= 0.0995 or not x else one(x), "打过每个底注的局占全部开局的比例"), data


def deck_chart(d, name=FULL):
    """每个底注开打时，牌组里各种强牌平均几张。"""
    sorts = [("叠了两种以上的牌", "stacked", "--s1"), ("蓝封", ("deck", "Blue"), "--s2"), ("玻璃和钢铁", None, "--s3")]
    f = lambda key: (lambda a: d.per(name, a, key)) if key else (lambda a: d.per(name, a, ("deck", "m_glass")) + d.per(name, a, ("deck", "m_steel")))
    return by_ante(d, name, [(title, f(key), color) for title, key, color in sorts], None, 0.5, count, "牌组里各种强牌的张数")


def cards_chart(d):
    """送随机 4 张同一种强化的牌值多少，空心小点是价值头自己估的。"""
    value = {k: d.worth(f"4 张{k}") for k in cards.KINDS}
    order = sorted(value, key=lambda k: -value[k][0].mean())
    top = np.ceil(max(half(v[0])[0] + half(v[0])[1] for v in value.values()) * 2) / 2
    low = min(0, np.floor(min(half(v[0])[0] - half(v[0])[1] for v in value.values()) * 2) / 2)
    rows = [(k, [(value[k][0].mean(), "--s1", False), (value[k][1], "--s2", True)], (*interval(value[k][0])[1:], "--s1"),
             [[plus(value[k][0].mean()), "实际多过几个底注", "--s1"], [plus(value[k][1]), "价值头以为", "--s2"]]) for k in order]
    data = table(["送随机 4 张", "实际多过几个底注", "价值头以为", "通关"], [[k, gap(value[k][0]), plus(value[k][1]), one(value[k][2])] for k in order])
    return dots(rows, low, top, np.arange(low, top + 0.01, 0.5), lambda x: f"{x:.1f}".replace("-", "−") if x else "0", "每种强化值多少", left=120, step=30), data, value


STACKS = ("钢铁、多彩、红封", "加倍率、镭射、红封", "玻璃、多彩、红封")
WAYS = ("分给 3 张牌", "叠在 1 张上", "叠在 1 张上，再复制成 2 张", "叠在 1 张上，再复制成 4 张")


def stack_chart(d):
    """同样三种强化，分开放、叠起来、叠好再复制。"""
    value = {(k, w): d.worth(f"{k}：{w}") for k in STACKS for w in WAYS}
    short = ("分给 3 张牌", "叠在 1 张上", "复制成 2 张", "复制成 4 张")
    top = np.ceil(max(v[0].mean() for v in value.values()) * 2) / 2
    chart = columns(short, [(k, [max(value[k, w][0].mean(), 0) for w in WAYS], c) for k, c in zip(STACKS, ("--s1", "--s2", "--s3"))], top, np.arange(0, top + 0.01, 0.5), lambda x, *_: f"{x:.1f}" if x * 2 % 1 == 0 else f"{x:.2f}", "叠加和复制值多少")
    data = table(["多过几个底注", *short], [[k, *(gap(value[k, w][0]) for w in WAYS)] for k in STACKS] + [[f"通关，{k}", *(one(value[k, w][2]) for w in WAYS)] for k in STACKS])
    return chart, data, value


SPOTS = ("随机 4 张", "4 张 K", "4 张 8", "4 张 2", "同一种花色的 10 到 K", "同一种花色的 2 到 5")


def place_table(d):
    """同一种强化贴在不同的 4 张牌上，实际多过几个底注，价值头以为多过几个。"""
    value = {(k, s): d.worth(f"{k}：{s}") for k in ("玻璃", "多彩", "紫封", "钢铁", "蓝封") for s in SPOTS}
    marks = list(dict.fromkeys(k for k, _ in value))
    rows = [[f"{k}，{what}", *(f(value[k, s]) for s in SPOTS)] for k in marks for what, f in (("实际", lambda v: gap(v[0])), ("价值头以为", lambda v: plus(v[1])))]
    return table(["多过几个底注", *(s.replace("同一种花色的", "同花色").replace("随机 4 张", "随便贴") for s in SPOTS)], rows), value


RANKS = {"2 到 4": (2, 3, 4), "5 到 9": (5, 6, 7, 8, 9), "10 到 K": (10, 11, 12, 13), "A": (14,)}


def rank_table(d):
    """开打每个底注时，牌组里的玻璃牌、钢铁牌做在什么点数上。最后一行是不挑的话会有多少。"""
    def share(name, mark):
        n = {k: sum(d.whole(name, "rank", mark, r) for r in rs) for k, rs in RANKS.items()}
        return [pct(v / max(sum(n.values()), 1)) for v in n.values()]

    rows = [[f"{title}，{label}", *share(name, mark)] for title, mark in (("玻璃牌", "m_glass"), ("钢铁牌", "m_steel")) for name, (label, _) in zip((START, FULL), TWO)]
    return table(["做在什么点数上", *RANKS], [*rows, ["随便贴", *(pct(len(rs) / 13) for rs in RANKS.values())]])


def special_chart(d):
    """各类特殊牌组，练之前和练之后平均过几个底注。"""
    normal = [d.p[n][:, 8] for n in (START, FULL)]
    rows = [("普通开局", *normal), *((k, d.decks(k, "starts"), d.decks(k)) for k in d.kinds)]
    top = np.ceil(max(b.mean() for *_, b in rows) * 2) / 2
    low = np.floor(min(a.mean() for _, a, _ in rows) * 2) / 2
    marks = [(k, [(a.mean(), "--s0", False), (b.mean(), "--s1", False)], (a.mean(), b.mean(), "--axis"), [[f"{a.mean():.2f}", "上一阶段", "--s0"], [f"{b.mean():.2f}", "练完", "--s1"]]) for k, a, b in rows]
    data = table(["开局", "几局", "上一阶段平均过几个底注", "练完", "多过几个"], [[k, f"{d.kinds[k].sum() * len(d.tested):,}" if k in d.kinds else f"{d.games * len(d.seeds):,}", f"{a.mean():.2f}", f"{b.mean():.2f}", gap(b - a)] for k, a, b in rows])
    return dots(marks, low, top, np.arange(low, top + 0.01, 0.5), lambda x: f"{x:.1f}", "特殊牌组平均过几个底注", left=230, step=34), data, rows


FORKS = ("第 1 底注", "第 2 底注", "第 3 底注以后", "前两个底注，这家店没有天体包、塔罗包", "前两个底注，牌组里还没有强化过的牌", "前两个底注，开完还剩 5 元以上", "前两个底注，开完剩不到 5 元")


def fork_table(d):
    return table(["用剩下的钱开一个标准包，比直接离店多过几个底注", "旧配方练 100 次更新", "练完"], [[k, gap(d.fork(k, True)), gap(d.fork(k))] for k in FORKS])


def ticket_table(d):
    """每种优惠券：开局白送值多少，在店里花钱买来值多少。"""
    order = sorted(forks.TICKETS.values(), key=lambda k: -d.ticket(k)[0])
    show = lambda x: "{}&nbsp;±{:.2f}".format(plus(x[0]), x[1])
    return table(["优惠券，多过几个底注", "在店里买，扣掉价钱", "开局白送"], [[k, show(d.ticket(k)), gap(d.gain[f"优惠券：{k}"])] for k in order])


def structure_chart(d):
    play, shop = d.size
    boxes = [
        (0, 0, 232, 122, "战斗中看到什么", ["8 张手牌、没抽到的牌、弃牌堆", "牌型等级、目标分、剩余次数", "Boss、钱、手里的塔罗牌", "每种选法得几分，补牌的机会"], "--s0"),
        (284, 0, 232, 104, "出牌网络", ["每张牌过同一个小网络再汇总", "合上局面，给每种选法打分", f"{play:.1f} 万个参数"], "--s1"),
        (568, 0, 292, 56, "① 先定做哪一类", ["出牌、弃牌，或者先用手里的塔罗牌"], "--s1"),
        (568, 72, 292, 56, "② 再定选哪几张", ["218 种选法里挑分量最大的"], "--s1"),
        (284, 152, 232, 56, "价值头", ["过第 1 到第 8 底注各有多大机会"], "--s2"),
        (568, 152, 292, 76, "③ 试一步：贴在哪张牌上", ["塔罗牌、幻灵牌的每种用法都换上去", "看价值头涨多少，挑涨得最多的"], "--s2"),
        (0, 272, 232, 122, "商店里看到什么", ["货架、卡包、价格、钱", "牌型等级、各种牌型打过几次", "整副牌的花色、点数、强化", "下一个盲注和 Boss"], "--s0"),
        (284, 272, 232, 104, "商店网络", ["每样东西过同一个小网络", "合上局面，给每个选项打分", f"{shop:.1f} 万个参数"], "--s3"),
        (568, 272, 292, 122, "④ 最多 16 个选项里挑一个", ["买星球牌、塔罗牌，马上用或者留着", "开卡包，刷新货架，离店", "用掉或卖掉手里的塔罗牌", "拆包时拿哪张，或者都不要"], "--s3"),
    ]
    arrows = [((232, 52), (283, 52)), ((516, 28), (567, 28)), ((516, 90), (567, 90)), ((400, 104), (400, 151)), ((516, 180), (567, 180)), ((400, 208), (400, 271)), ((232, 324), (283, 324)), ((516, 324), (567, 324))]
    return diagram(boxes, arrows, [(410, 244, "告诉商店：包里每张牌值多少")], 396, "两个网络怎么分工")


def hazard_chart(d):
    """24 个盲注，开打的局里在这里输掉多少。"""
    risk = {n: np.array([anatomy.hazard(t) for t in d.fights[n]]) for n in (START, FULL)}
    enough = [a for a in ANTES if min(((t["ante"] == a) & (t["slot"] == 2)).sum() for t in d.fights[FULL]) >= 100]
    names, mean = [f"第 {a} 底注" for a in enough], risk[FULL].mean(0).reshape(8, 3)
    top = np.ceil(mean[: len(enough)].max() * 10) / 10
    chart = columns(names, [(name, [mean[a - 1, i] for a in enough], c) for i, (name, c) in enumerate(zip(("小盲", "大盲", "Boss"), ("--s1", "--s2", "--s3")))], top, np.arange(0, top + 0.001, 0.1), lambda x, *_: pct(x), "每个盲注开打的局里输掉多少")
    cell = lambda n, a, i: (lambda m, low, high: f"{one(m)} [{one(low)}, {one(high)}]")(*interval(risk[n][:, 3 * (a - 1) + i]))
    data = table(["开打的局里输掉", *names], [[f"{slot}，{label}", *(cell(n, a, i) for a in enough)] for i, slot in enumerate(("小盲", "大盲", "Boss")) for n, (label, _) in zip((START, FULL), TWO)])
    return chart, data


def power_chart(d):
    """Boss 战按“一手大牌占目标分的几成”分开看通过率。返回图、数据表、{上一阶段或练完: 每一档的平均通过率} 和按底注分开的结果。"""
    both = {k: np.array([anatomy.by_power(t) for t in d.fights[k]]) for k in (START, FULL)}
    names, mean = list(anatomy.POWER), {k: x.mean(0) for k, x in both.items()}
    chart = columns(names, [(label, list(mean[k]), c) for k, (label, c) in zip(both, TWO)], 1, np.arange(0, 1.01, 0.25), lambda v, *_: pct(v), "一手大牌够目标分的几成，和 Boss 战的通过率")
    each = anatomy.by_ante(d.fights[FULL])
    rows = [[f"第 {a} 底注 Boss", *("" if np.isnan(r) else pct(r) for r in own), pct(real), pct(guess)] for a, (_, own, _, real, guess) in each.items()]
    data = table(["通过率", *names, "合起来", "只看这个比例猜"], [[f"全部 Boss，{label}", *("{} [{}, {}]".format(*map(pct, interval(c))) for c in x.T), "", ""] for x, (label, _) in zip(both.values(), TWO)] + [[f"{r[0]}，练完", *r[1:]] for r in rows])
    return chart, data, mean, each


def route_chart(d, ante):
    """这个底注开打时，按蓝封张数和主牌型分开的通关比例。返回图、数据表和 蓝封档 × 打法 × (几局, 过这个底注的比例, 通关的比例)。"""
    n, passed, won = np.moveaxis(sum(anatomy.routes(t, ante) for t in d.fights[FULL]), 2, 0)
    x, names = np.stack([n, passed / np.maximum(n, 1), won / np.maximum(n, 1)], 2), list(anatomy.SEALED)
    top = np.ceil(x[..., 2].max() * 10 + 0.3) / 10
    chart = columns(names, [(k, list(x[:, i, 2]), c) for i, (k, c) in enumerate(zip(anatomy.ROUTES, ("--s1", "--s2", "--s3")))], top, np.arange(0, top + 0.001, 0.1), lambda v, *_: pct(v) if v >= 0.0995 or not v else one(v), "通关的比例")
    share = lambda p, m: f"{p:.1%} ±{100 * 1.96 * (p * (1 - p) / max(m, 1)) ** 0.5:.1f}"
    data = table(["", "几局", f"过第 {ante} 底注", "通关"], [[f"{a}，{b}", f"{int(x[i, j, 0]):,}", share(x[i, j, 1], x[i, j, 0]), share(x[i, j, 2], x[i, j, 0])] for i, a in enumerate(names) for j, b in enumerate(anatomy.ROUTES)])
    return chart, data, x


LOST = (("再多一手大牌就能过", "--s1"), ("一手大牌都没凑出来", "--s2"))  # 两个问题，不互斥


def lost_kinds(t):
    """输掉的盲注里，LOST 的两种情况各占多少。再多一手，按这场战斗里大牌的平均得分算；一手都没有时，按没有强化的大牌算。"""
    return np.array([(t["total"] + t["extra"] >= t["target"]).mean(), (t["big"] == 0).mean()])


def why_chart(d, name=FULL):
    """输掉的盲注为什么输。返回图、数据表和 {底注: 训练 × 两种情况的比例}。"""
    lost = {a: [t[(t["ante"] == a) & (t["won"] == 0)] for t in d.fights[name]] for a in ANTES}
    lost = {a: ts for a, ts in lost.items() if min(map(len, ts)) >= 30}
    share = {a: np.array([lost_kinds(t) for t in ts]) for a, ts in lost.items()}
    names = [f"第 {a} 底注" for a in lost]
    chart = columns(names, [(what, [share[a].mean(0)[i] for a in lost], c) for i, (what, c) in enumerate(LOST)], 1, np.arange(0, 1.01, 0.25), lambda x, *_: pct(x), "输掉的盲注为什么输")
    every = {a: np.array([anatomy.why(t) for t in ts]) for a, ts in lost.items()}
    show = lambda i, f: [f(every[a].mean(0)[i]) for a in lost]
    data = table(["输掉的盲注", *names], [["一共几个", *(f"{sum(map(len, ts)):,}" for ts in lost.values())], *([what, *("{} [{}, {}]".format(*map(pct, interval(share[a][:, i]))) for a in lost)] for i, (what, _) in enumerate(LOST)),
        ["总分占目标分（中位数）", *show(4, pct)], ["打到目标分八成以上的", *show(5, pct)], ["开打时手里的钱（中位数，元）", *show(6, lambda v: f"{v:.0f}")]])  # fmt: skip
    return chart, data, share


def factor_chart(d, ante=5):
    """别的都一样时，每多一样，过这个底注的机会多几个百分点。返回图、数据表和 {底注: 训练 × 因素}。"""
    antes = [a for a in (3, 5, 7) if min(((t["ante"] == a) & (t["slot"] == 0)).sum() for t in d.fights[FULL]) >= 300]
    found = {a: 100 * np.array([anatomy.factors(t, a) for t in d.fights[FULL]]) for a in antes}
    names, x = list(anatomy.FACTORS), found[ante]
    order = sorted(range(len(names)), key=lambda i: -x[:, i].mean())
    write = lambda v: f"{v:+.1f}".replace("-", "−")
    span = {i: interval(x[:, i]) for i in order}
    low, high = np.floor(min(v[1] for v in span.values()) / 2) * 2, np.ceil(max(v[2] for v in span.values()) / 2) * 2
    rows = [(names[i], [(span[i][0], "--s1", False)], (*span[i][1:], "--s1"), [[write(span[i][0]), "个百分点", "--s1"], [f"{write(span[i][1])} 到 {write(span[i][2])}", "95% 区间", ""]]) for i in order]
    data = table(["多几个百分点", *(f"第 {a} 底注" for a in antes)], [[names[i], *("{} [{}, {}]".format(*map(write, interval(found[a][:, i]))) for a in antes)] for i in order])
    return dots(rows, low, high, np.arange(low, high + 0.01, 2), lambda v: f"{v:.0f}".replace("-", "−"), "什么能让过关的机会变大", left=230, step=32), data, found


def ends(d, name):
    """每局输在哪：24 个盲注各占全部开局的比例，最后一项是通关。"""
    return np.bincount(d.stage[name], minlength=len(SLOTS) * len(ANTES) + 1) / len(d.stage[name])


def main():
    from .report_deck_text import body  # 正文单独放，这里只管数据和图

    text = page("目前的策略：结构、决策和牌局统计", body(Data()))
    print(f"写好 {reports.save('deck', text)}（{len(text) / 1e3:.0f} KB）")


assert {NO_CARDS, NO_GHOST} <= set(cases().get(91, {NO_CARDS: 0, NO_GHOST: 0}))

if __name__ == "__main__":
    main()
