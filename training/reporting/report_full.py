"""整局训练（目标第八底注）的统计报告，一个网页文件：python -m training.reporting.report_full

只读存好的结果（confirm_full、full_evidence、whatif、farther、各次训练的目录），几秒写出 data/training/reports/ 里的第 5 份。正文在 report_full_text.py。
"""

import json
import pickle
from collections import Counter

import numpy as np
from scipy.stats import t as student

from ..ante_two import DATA
from ..encoding import SLOTS
from ..replay import network, store
from ..studies.confirm import interval
from ..studies.confirm_full import FULL, OUT, START, cases, cleared, gather, load
from ..studies.farther import path as far_path
from ..studies.full_evidence import MIXES, NOTHING, STARTS
from ..studies.full_evidence import load as evidence
from ..studies.journey import ANTES, reached
from ..studies.pilots import final, versus
from . import reports
from .charts import columns, dots, lines, page, table
from .report_joint import one, pct, signed, span

ANTE = [f"第 {a} 底注" for a in ANTES]
TWO = [("起点", "--s0"), ("练到第八底注", "--s1")]
plus = lambda x: f"{round(x, 2) + 0:+.2f}".replace("-", "−")  # 加 0 是为了不写出 −0.00
GAP = lambda gap, half: f"{plus(gap)}&nbsp;±{half:.2f}"  # 表格里不要在 ± 前面换行
count = lambda x, exact=False: f"{x:.2f}" if exact else f"{x:.1f}".removesuffix(".0")
PILOTS = {  # 小规模试验：--tag → (改了什么, 属于哪一类)。都从同样的起点练 60 次更新，除了写出来的地方，设置都和第一行相同
    "line2": ("线性：1、3、5……15 份", "奖励曲线"), "flat": ("每个底注一样多", "奖励曲线"), "exp15": ("指数：每个底注是前一个的 1.5 倍", "奖励曲线"), "exp18": ("指数：1.8 倍", "奖励曲线"),
    "easy": ("新局减到 400，另加 100 局目标分调低的", "样本从哪来"), "deep": ("新局减到 400，另加 250 局从第 3 底注以后的开头接着打", "样本从哪来"),
    "lowent": ("鼓励随机的系数减到 0.3 倍", "怎么更新"), "lam": ("奖励往前传得更远（λ 从 0.95 到 0.985）", "怎么更新"), "lam90": ("奖励往前传得更近（λ 从 0.95 到 0.9）", "怎么更新"),
    "big": ("每次更新 1,200 局，只更新 30 次，总局数一样", "怎么更新"),
    "wide": ("网络加宽，{wide} 万个参数", "网络大小"), "attn": ("加宽并加两层注意力，{attn} 万个参数", "网络大小"),
}  # fmt: skip
NEVER = "幻灵：所有牌型各升一级"  # 黑洞的效果。白送实验里量了，但这个挑战里它不会出现（docs/MECHANICS.md 第 1 条），所以不画进图里


def read(run, name):
    return [json.loads(x) for x in (DATA / run / name).read_text().splitlines()]


def size(run):
    """出牌网络和商店网络各有多少万个参数。"""
    return [sum(p.numel() for p in net.parameters()) / 1e4 for net in (network(run), store(run, raw=True))]


def curve(run):
    """训练途中每次评估：[(更新次数, 打过第 1 到第 8 底注的比例)]，都是同一份 2,048 局。"""
    return [(e["update"], e["antes"]) for e in read(run, "evals.jsonl")]


class Data:
    def __init__(self, tag="main"):
        todo = cases(tag)
        self.seeds, self.runs = list(todo), {s: c[FULL][0] for s, c in todo.items()}
        self.starts = {s: c[START][0] for s, c in todo.items()}
        self.cfg = {s: json.loads((DATA / r / "config.json").read_text()) for s, r in self.runs.items()}
        names = list(next(iter(todo.values())))
        self.p = {n: gather(todo, n) for n in names}  # 训练 × (过第 1 到第 8 底注的比例, 平均打过几个)
        self.stage = {n: np.concatenate([load(s, n) for s in self.seeds]) for n in names}
        self.each = {n: [pickle.loads((OUT / f"{s}-{n}.pkl").read_bytes()) for s in self.seeds] for n in names}  # 每次训练按底注的统计
        self.trip = {n: sum(x, Counter()) for n, x in self.each.items()}
        self.best = max((pickle.loads((OUT / f"{s}-farthest.pkl").read_bytes()) for s in self.seeds), key=lambda x: x[2])  # 走得最远的一局：(开局种子, 动作记录, 打过几个盲注)
        self.size = {"main": size(self.runs[self.seeds[0]]), **{tag: size(f"T8-T43-s51-{tag}") for tag in ("wide", "attn")}}
        self.curve = [curve(r) for r in self.runs.values()]
        self.logs = [read(r, "metrics.jsonl") for r in self.runs.values()]
        far = [np.load(far_path(r, 4096, 1.0))["stage"] for r in self.starts.values()]
        self.direct, self.tried = np.mean([cleared(s) for s in far], 0), sum(map(len, far))  # 不训练直接往下打
        self.told = [json.loads((DATA / r / "whatif.json").read_text()) for r in self.runs.values()]
        found = [evidence(r) for r in self.runs.values()]
        self.gain = {k: np.array([(x[k] // 3 - x[NOTHING] // 3).mean() for x in found]) for k in found[0] if k != NOTHING}  # 名目 → 每次训练平均多打过几个底注
        self.gifted = len(found[0][NOTHING])
        self.mix = {k: np.mean([cleared(x[k]) for x in found], 0) for k in (*MIXES, NOTHING)}  # 新旧拼接：(过第 1 到第 8 底注的比例, 平均打过几个)
        self.pilots = {tag: {p.parent.name.split("-")[1]: final(p.parent.name) for p in sorted(DATA.glob(f"T8-*-s5?-{tag}/run.md"))} for tag in PILOTS}  # 改法 → {起点: 每局打过几个盲注}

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


def antes_chart(d):
    a, b = (d.p[n].mean(0)[:8] for n in (START, FULL))
    data = table(["", *ANTE, "平均打过几个"], [[label, *map(one, d.p[n].mean(0)[:8]), f"{d.p[n][:, 8].mean():.2f}"] for n, (label, _) in zip((START, FULL), TWO)]
                 + [["变化（百分点）", *(span(c, signed) for c in (d.p[FULL] - d.p[START]).T[:8]), "{:+.2f} [{:+.2f}, {:+.2f}]".format(*interval((d.p[FULL] - d.p[START])[:, 8]))]])  # fmt: skip
    return columns(ANTE, [(label, x, color) for (label, color), x in zip(TWO, (a, b))], 1, np.arange(0, 1.01, 0.25), lambda x, *_: pct(x) if x >= 0.0995 or not x else one(x), "打过每个底注的局占全部开局的比例"), data


def curve_chart(d):
    at, runs = [u for u, _ in d.curve[0]], np.array([[p for _, p in run] for run in d.curve]).mean(0)  # 评估 × 底注
    keep = [k for k in range(2, 8) if runs[-1, k] > 0.02][:3]
    top = np.ceil(runs[:, keep].max() * 10) / 10
    series = [(f"过第 {k + 1} 底注", runs[:, k], c) for k, c in zip(keep, ("--s1", "--s2", "--s3"))]
    step = 50 if at[-1] >= 150 else 10
    chart = lines(at, series, 0, top, np.arange(0, top + 0.001, 0.1), np.arange(0, at[-1] + 1, step), lambda v, exact=False: one(v) if exact else pct(v), lambda v: f"{v:.0f}", "训练过程中打过各底注的比例", note="更新次数")
    return chart, table(["更新次数", *ANTE, "平均打过几个"], [[u, *map(one, r), f"{sum(r):.2f}"] for u, r in zip(at, runs)]), runs


def by_ante(d, name, series, top, step, fmt, label, least=100):
    """横轴是底注的折线图。series: [(名字, 每个底注的值, 颜色)]，只画走到的局够多的底注。"""
    antes = reached(d.trip[name], least)
    rows = [(title, [f(a) for a in antes], color) for title, f, color in series]
    top = top or np.ceil(max(max(v) for _, v, _ in rows) / step) * step
    return lines(antes, rows, 0, top, np.arange(0, top + step / 2, step), antes, fmt, lambda v: f"{v:.0f}", label, note="第几底注"), rows, antes


def next_chart(d):
    """开局白送一样东西，平均多打过几个底注。只画买得到的。"""
    value = {name: interval(d.gain[name]) for name in STARTS if name not in (NOTHING, NEVER)}
    order = sorted(value, key=lambda n: -value[n][0])
    color = lambda n: {"标准": "--s1", "幻灵": "--s2", "优惠": "--s3"}.get(n[:2], "--s0")
    low, high = np.floor(min(v[1] for v in value.values()) * 5) / 5, np.ceil(max(v[2] for v in value.values()) * 5) / 5
    write = lambda x: f"{x:+.2f}".replace("-", "−")
    rows = [(n, [(value[n][0], color(n), False)], (*value[n][1:], color(n)), [[write(value[n][0]), "平均多打过几个底注", color(n)], [f"{write(value[n][1])} 到 {write(value[n][2])}", "95% 区间", ""]]) for n in order]
    tick = np.arange(low, high + 0.001, 0.2)
    data = table(["开局白送", "平均多打过几个底注"], [[n, "{} [{}, {}]".format(*map(write, value[n]))] for n in order])
    return dots(rows, low, high, tick, lambda x: f"{x:.1f}".replace("-", "−") if round(x, 1) else "0", "开局白送一样东西值多少", left=250, step=29), data, value


def luck(d):
    """重新训练的运气：同样的设置各练一次，两次结果之差的 95% 范围（一半）。

    差值的方差从两处合起来估：四次正式训练前 60 次更新的进步，和线性、平均两种奖励在各个起点上的差值。
    """
    rise = [sum(at[60]) - sum(at[0]) for at in map(dict, d.curve)]
    gaps = [versus(stage, d.pilots["line2"][s])[0] for s, stage in d.pilots["flat"].items()]
    free = np.array([len(rise) - 1, len(gaps) - 1])
    return student.ppf(0.975, free.sum()) * np.average([2 * np.var(rise, ddof=1), np.var(gaps, ddof=1)], weights=free) ** 0.5


def against(d, tag, start=None):
    """这种改法比对照平均多打过几个底注：(差值, 95% 区间的一半)。不指定起点就把练过的起点合起来算。区间含牌局的运气和重新训练的运气。"""
    gaps = [versus(stage, d.pilots["line2"][s]) for s, stage in d.pilots[tag].items() if start in (None, s)]
    return np.mean([g for g, _ in gaps]), sum(h**2 + luck(d) ** 2 for _, h in gaps) ** 0.5 / len(gaps)


def pilot_table(d):
    """每种改法一行，都从同一个起点（43）练出来，所以各列对得上。"""
    rows, tags = [], list(PILOTS)
    for tag, (name, kind) in PILOTS.items():
        stage, first = d.pilots[tag]["T43"], tag == tags[0] or PILOTS[tags[tags.index(tag) - 1]][1] != kind
        gap = "对照" if tag == "line2" else GAP(*against(d, tag, "T43"))
        rows.append([kind * first, name.format(**{k: f"{sum(x):.0f}" for k, x in d.size.items()}), *(pct((stage >= 3 * a).mean()) for a in (2, 3, 4, 5)), f"{(stage // 3).mean():.2f}", gap])
    return table(["", "改了什么", *(f"过第 {a} 底注" for a in (2, 3, 4, 5)), "平均打过", "和对照比"], rows, text=True)


def curve_table(d, tags=("line2", "flat", "exp15")):
    """奖励曲线的对比，每个起点一行。单元格是平均打过几个底注，括号里是和同一行线性奖励的差值。"""
    order = {f"T{run.split('-s')[1].split('-')[0]}": i for i, run in enumerate(d.starts.values(), 1)}  # 起点 → 塔罗牌阶段的第几次训练

    def cell(tag, start):
        if start not in d.pilots[tag]:
            return "没有练"
        mean = f"{(d.pilots[tag][start] // 3).mean():.2f}"
        return mean if tag == "line2" else f"{mean}（{plus(versus(d.pilots[tag][start], d.pilots['line2'][start])[0])}）"

    rows = [[f"塔罗牌阶段的第 {order[s]} 次训练", *(cell(tag, s) for tag in tags)] for s in sorted(d.pilots["flat"])]
    return table(["从哪里接着练", *(PILOTS[tag][0] for tag in tags)], [*rows, ["平均差值", "对照", *(GAP(*against(d, tag)) for tag in tags[1:])]], text=True)


def boss_rates(d, name=FULL):
    """{Boss: {底注: (打过, 开打)}}"""
    out = {}
    for (a, what, *rest), v in d.trip[name].items():
        if what == "boss":
            won, games = out.setdefault(rest[0], {}).get(a, (0, 0))
            out[rest[0]][a] = (won + v * (rest[1] == "won"), games + v * (rest[1] == "games"))
    return out


def ends(d, name):
    """每局输在哪：24 个盲注各占全部开局的比例，最后一项是通关。"""
    return np.bincount(d.stage[name], minlength=3 * len(ANTES) + 1) / len(d.stage[name])


def main():
    from .report_full_text import body  # 正文单独放，这里只管数据和图

    text = page("整局训练：统计报告", body(Data()))
    print(f"写好 {reports.save('full', text)}（{len(text) / 1e3:.0f} KB）")


assert len(SLOTS) * len(ANTES) == 24  # 报告里按 24 个盲注来写

if __name__ == "__main__":
    main()
