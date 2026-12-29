"""打法条件、改造奖励和 Transformer 的统计报告，一个网页文件：python -m training.reporting.report_plans

只读存好的结果，几秒写出 data/training/reports/ 里的第 7 份。正文在 report_plans_text.py。要先跑完：

    python -m training.joint --start T8-T881-s91-deck --seed 101 --tag plans …     # 六次正式训练，完整参数见报告最后一节
    python -m training.studies.confirm_plans 101 102 103                                   # 没用过的开局上的成绩，逐步重放拆开
"""

import json
import pickle
from collections import Counter

import numpy as np
from balatro_rl import HANDS

from ..ante_two import DATA
from ..plans import NAMES, PLANS
from ..studies import confirm_plans as test
from ..studies.confirm import interval
from ..studies.confirm_plans import FIGHT, HOME, NEW, OLD, RUNS, START
from ..studies.journey import ANTES
from . import reports
from .charts import columns, dots, lines, page, table
from .report_joint import one, pct

COLOR = dict(zip(NAMES, ("--s0", "--s1", "--s2", "--s3")))
HEAD = [f"第 {a}<br>底注" for a in ANTES]  # 宽表的表头，分两行才放得下
TAGS, STEP = {OLD: "plans", NEW: "former"}, 6  # 训练过程的图，每 6 次更新一个点
at_home, at_fight = {k: i for i, k in enumerate(HOME)}, {k: i for i, k in enumerate(FIGHT)}
plus = lambda x, *_: f"{x:+.2f}".replace("-", "−")
two = lambda x, *_: f"{x:.2f}"


def gap(x, f=plus):
    """平均数和 95% 区间，每次训练一个数。"""
    return "{}（{} 到 {}）".format(*map(f, interval(x)))


class Data:
    def __init__(self):
        self.seeds, self.names, self.games = list(RUNS), list(test.cases(next(iter(RUNS)))), test.GAMES
        self.p = {n: test.gather(n, seeds=self.seeds) for n in self.names}  # 每次训练一行：过各底注的比例，最后一列是平均过几个
        self.parts = {n: [pickle.loads(test.path(s, n, ".pkl").read_bytes()) for s in self.seeds] for n in self.names}
        self.rows = {net: [self.lines(s, tag, "metrics.jsonl") for s in self.seeds] for net, tag in TAGS.items()}
        self.cfg = json.loads((DATA / test.cases(self.seeds[0])[f"{OLD}·{NAMES[0]}"][0] / "config.json").read_text())

    def lines(self, seed, tag, name):
        run = next(r for r, *_ in test.cases(seed).values() if r.endswith(tag))
        return [json.loads(x) for x in (DATA / run / name).read_text().splitlines()]

    def mean(self, name):
        return self.p[name][:, 8]

    def diff(self, a, b):
        """同一次训练、同样的开局上，a 比 b 平均多过几个底注。"""
        return self.p[a][:, 8] - self.p[b][:, 8]

    def home(self, name, column, ante, f=np.mean):
        """走到第 ante 底注的局，开打时某一项的平均。每次训练一个数。"""
        return np.array([f(x["homes"][x["homes"][:, 1] == ante][:, at_home[column]]) for x in self.parts[name]])

    def did(self, name, *want, antes=ANTES):
        """平均每局做几次。want 是动作和是什么，是什么可以给一组。"""
        kind, what = want[0], want[1] if len(want) > 1 else None
        fits = lambda key: key[0] in antes and key[1] == kind and (what is None or key[2] in what)
        return np.array([sum(v for k, v in x["did"].items() if fits(k)) / self.games for x in self.parts[name]])

    def total(self, name, *want, antes=ANTES):
        """三次训练合起来一共做了几次。"""
        return int(round(self.did(name, *want, antes=antes).sum() * self.games))

    def fight(self, name, column, slot=None, antes=ANTES, f=np.mean, boss=None):
        """打过的盲注里某一项的平均。每次训练一个数。"""
        out = []
        for x in self.parts[name]:
            t = x["fights"]
            on = np.isin(t[:, 1], list(antes)) & (True if slot is None else t[:, 2] == slot) & (True if boss is None else t[:, 3] == boss)
            out.append(f(t[on][:, at_fight[column]]) if on.any() else np.nan)
        return np.array(out)

    def span(self, net, plan, first, last):
        """第 first 到第 last 次更新里原样开局的局：(平均过几个底注, 牌组改到几成)。三次训练合在一起。"""
        some = [r["plans"][plan] for run in self.rows[net] for r in run[first - 1 : last] if plan in r["plans"]]
        return tuple(np.average([f(x) for x in some], weights=[x[0] for x in some]) for f in (lambda x: sum(x[1]), lambda x: x[2]))

    def curve(self, net, plan):
        """训练过程，每 STEP 次更新合成一个点：(到第几次更新, 平均过几个底注, 牌组改到几成)。"""
        return np.array([(u, *self.span(net, plan, u - STEP + 1, u)) for u in range(STEP, min(map(len, self.rows[net])) + 1, STEP)]).T


# ---------------------------------------------------------------- 图


def level_chart(d):
    """每种打法平均过几个底注，两个网络分开列。"""
    rows, low, high = [], [], []
    for net in (OLD, NEW):
        for way in NAMES:
            x = d.mean(f"{net}·{way}")
            m, a, b = interval(x)
            low.append(min(a, *x)), high.append(max(b, *x))
            rows.append((f"{net}·{way}", [*((v, COLOR[way], True) for v in x), (m, COLOR[way], False)], (a, b, COLOR[way]), [(f"{m:.2f}", "三次训练的平均"), (f"{a:.2f} 到 {b:.2f}", "95% 区间"), ("、".join(f"{v:.2f}" for v in x), "每次训练")]))
    base = d.mean(START).mean()
    low, high = np.floor(min(*low, base) * 5) / 5, np.ceil(max(*high, base) * 5) / 5
    return dots(rows, low, high, np.arange(low, high + 0.01, 0.2), lambda v: f"{v:.1f}", "每种打法平均过几个底注", left=210, step=30, mark=(base, f"上一阶段 {base:.2f}"))


def gain_chart(d, pairs, colors, label):
    """成对的差值。pairs：[(名字, 每次训练的差)]。"""
    rows = []
    for (name, x), color in zip(pairs, colors):
        m, a, b = interval(x)
        rows.append((name, [*((v, color, True) for v in x), (m, color, False)], (a, b, color), [(plus(m), "三次训练的平均"), (f"{plus(a)} 到 {plus(b)}", "95% 区间"), ("、".join(map(plus, x)), "每次训练")]))
    far = max(0.2, np.ceil(max(abs(v) for _, ps, s, _ in rows for v in (s[0], s[1], *(p[0] for p in ps))) * 5) / 5)
    step = 0.2 if far <= 1 else 0.5
    return dots(rows, -far, far, np.arange(-far, far + 0.01, step), lambda v: plus(v) if abs(v) > 1e-6 else "0", label, left=210, step=34, mark=(0, "没有差别"))


def route(d, net, way):
    """打过各个底注的比例，指定这种打法的减照常打的，百分点。每次训练一行。"""
    return 100 * (d.p[f"{net}·{way}"][:, :8] - d.p[f"{net}·{NAMES[0]}"][:, :8])


def route_chart(d, net):
    """改造在哪几个底注亏、哪几个底注赚。"""
    gaps = [(w, route(d, net, w).mean(0), COLOR[w]) for w in NAMES[1:]]
    far = max(2, 2 * np.ceil(max(abs(v).max() for _, v, _ in gaps) / 2))
    say = lambda v, tip=False: (f"{v:+.1f}" if tip else f"{v:+.0f}" if v else "0").replace("-", "−")
    return lines(np.array(ANTES), gaps, -far, far, np.arange(-far, far + 0.1, 2 if far <= 8 else 4), ANTES, say, lambda v: f"{v:.0f}", "各底注比照常打多过几个百分点", mark=(0, "照常打"), note="第几底注")


def route_table(d):
    say = lambda x: "{}（{} 到 {}）".format(*(f"{v:+.1f}".replace("-", "−") for v in interval(x)))
    return table(["百分点", *(f"第 {a} 底注" for a in ANTES)], [[f"{net}·{w}", *(say(x) for x in route(d, net, w).T)] for net in (OLD, NEW) for w in NAMES[1:]])


def learn_chart(d, net, what):
    """训练过程。what：1 是平均过几个底注，2 是牌组改到几成。"""
    got = {k: d.curve(net, p) for k, p in zip(NAMES, PLANS) if what == 1 or p != "free"}
    xs = next(iter(got.values()))[0]
    top = max(x[what].max() for x in got.values())
    low, high, tick = (np.floor(min(x[1].min() for x in got.values()) * 2) / 2, np.ceil(top * 2) / 2, 0.5) if what == 1 else (0, np.ceil(top * 10) / 10, 0.1)
    fmt = (lambda v, tip=False: f"{v:.2f}" if tip else f"{v:.1f}") if what == 1 else (lambda v, tip=False: f"{v:.1%}" if tip else f"{v:.0%}")
    return lines(xs, [(k, x[what], COLOR[k]) for k, x in got.items()], low, high, np.arange(low, high + 0.001, tick), xs[1::2], fmt, lambda v: f"{v:.0f}", "训练过程", note="更新次数")


def deck_chart(d, net, column, ways, fmt, top, tick):
    """走到各底注时牌组什么样。"""
    names = [START, *(f"{net}·{w}" for w in ways)]
    colors = ["--soft", *(COLOR[w] for w in ways)]
    return columns([f"第 {a} 底注" for a in ANTES], [(n.split("·")[-1], [d.home(n, column, a).mean() for a in ANTES], c) for n, c in zip(names, colors)], top, tick, fmt, column)


# ---------------------------------------------------------------- 表


def pass_table(d, names):
    head = ["", "平均过几个", *HEAD]
    return table(head, [[n, "{:.2f}（{:.2f} 到 {:.2f}）".format(*interval(d.mean(n))), *(one(v) if a > 5 else pct(v) for a, v in zip(ANTES, d.p[n].mean(0)))] for n in names])


def hand_table(d, names, antes):
    """打出的每一手是什么牌型，占几成。"""
    rows = []
    for n in names:
        total = [sum(x["fights"][np.isin(x["fights"][:, 1], antes)][:, at_fight[f"打{h}"]].sum() for x in d.parts[n]) for h in HANDS]
        rows.append((n, np.array(total) / sum(total)))
    return rows


def boss_rates(d, name, antes=(5, 6, 7), least=60):
    """{Boss 编号: (过关比例, 场数)}，三次训练合在一起。"""
    won, n = Counter(), Counter()
    for x in d.parts[name]:
        t = x["fights"]
        for b, w in t[(t[:, 2] == 2) & np.isin(t[:, 1], antes)][:, [at_fight["boss"], at_fight["won"]]]:
            n[int(b)] += 1
            won[int(b)] += w
    return {b: (won[b] / n[b], n[b]) for b in n if n[b] >= least}


def main():
    from .report_plans_text import body  # 正文单独放，这里只管数据和图

    text = page("持续改造牌组划不划算，Transformer 有没有用", body(Data()))
    print(f"写好 {reports.save('plans', text)}（{len(text) / 1e3:.0f} KB）")


if __name__ == "__main__":
    main()
