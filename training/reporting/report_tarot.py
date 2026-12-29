"""塔罗牌训练的统计报告，一个网页文件：python -m training.reporting.report_tarot

只读存好的结果（confirm_tarot、tarot_evidence、各次训练的目录），几秒写出 data/training/reports/ 里的第 4 份。正文在 report_tarot_text.py。
"""

import json
import pickle
from collections import Counter

import numpy as np

from ..ante_two import DATA
from ..evaluate import run as evaluate
from ..joint import BOSSES
from ..replay import HAND, SLOT, TO, policy, store
from ..splits import DEV_PILOT
from ..studies.confirm import interval
from ..studies.confirm_tarot import ANYWHERE, BAN, CONTRASTS, NO_PACKS, OUT, PLAIN, RESCUE, RULE, SOON, START, TAROT, cases, load
from ..studies.study import full_name
from ..studies.tarot_evidence import GIFTS, NEXT, farther_path, gifts_path, next_path, timing_path
from ..studies.tarot_study import NAME, SHORT
from ..tarot import AIMED
from . import reports
from .charts import columns, dots, lines, page, table, twin
from .report_joint import one, pct, signed, span

PLACES = list(SLOT)[1:]
SHOPS = [TO[p] for p in PLACES]
TWO = [("不加塔罗牌", "--s0"), ("加塔罗牌", "--s1")]
STYLED = (START, PLAIN, TAROT, RULE)
PARTS = {RESCUE: "补上：最后一手打不够就先用掉", TAROT: "加塔罗牌（完整策略）", NO_PACKS: "去掉：开塔罗包", ANYWHERE: "去掉：挑目标（随便挑）", SOON: "去掉：挑时机（到手就用）", BAN: "去掉：买塔罗牌", RULE: "起点 + 手写的塔罗规则", PLAIN: "对照：同样多练，不加塔罗牌", START: "起点"}


def read(run, name):
    return [json.loads(x) for x in (DATA / run / name).read_text().splitlines()]


def curve(run):
    """训练途中每次评估的 P2。最后一次评估换了一份清单，不能和前面连成一条线，所以用途中那份 2,048 局补打一遍，存下来。"""
    path, evals = DATA / run / "last-2048.json", read(run, "evals.jsonl")
    if not path.exists():
        path.write_text(json.dumps(float((evaluate(DEV_PILOT, policy(run), None, "ante2", store(run))["stage"] == 6).mean())))
    return [(e["update"], e["P2"]) for e in evals[:-1]] + [(evals[-1]["update"], json.loads(path.read_text()))]


def gains(paths):
    """白送的每样东西 × 每次训练：P2 比什么都不送多多少。"""
    won = np.array([np.load(p)["won"].astype(float).mean(1) for p in paths])
    return (won[:, 1:] - won[:, :1]).T


class Data:
    def __init__(self):
        todo = cases()
        self.seeds, names = list(todo), list(next(iter(todo.values())))
        self.p1, self.p2 = ({n: np.array([(load(s, n) >= k).mean() for s in self.seeds]) for n in names} for k in (3, 6))
        self.gap = {title: self.p2[a] - self.p2[b] for title, a, b in CONTRASTS}
        self.stage = {n: np.concatenate([load(s, n) for s in self.seeds]) for n in names}
        self.runs = {json.loads(p.read_text())["seed"]: p.parent.name for p in DATA.glob("T-*-main/config.json")}
        self.cfg = {s: json.loads((DATA / r / "config.json").read_text()) for s, r in self.runs.items()}
        saved = {n: [pickle.loads((OUT / f"{s}-{n}.pkl").read_bytes()) for s in self.seeds] for n in STYLED}
        self.tally, self.study = ({n: sum((b[k] for b in saved[n]), Counter()) for n in STYLED} for k in ("tally", "study"))
        self.ledger = {n: sum((b["tarot"][0] for b in saved[n]), Counter()) for n in (TAROT, RULE)}
        self.uses = [u for b in saved[TAROT] for u in b["tarot"][1]]
        self.each = [b["tarot"][0] for b in saved[TAROT]]  # 每次训练各自的买法
        self.showdowns = [f for b in saved[TAROT] for f in b["fights"]]  # 每一场第二底注的 Boss 战
        both = {TAROT: [self.runs[s] for s in self.seeds]}
        both[PLAIN] = [r.replace("T-", "J-", 1) for r in both[TAROT]]
        self.curve = {n: [curve(r) for r in runs] for n, runs in both.items()}  # 每次训练的 [(更新次数, P2)]
        self.logs = {n: [read(r, "metrics.jsonl") for r in runs] for n, runs in both.items()}
        self.fights = {n: np.array([[self._boss(s, n, b) for b in BOSSES] for s in self.seeds]) for n in (PLAIN, TAROT)}  # 种子 × Boss × (打过, 开打)
        self.gifts = dict(zip(GIFTS, gains(gifts_path(r) for r in both[TAROT])))  # 塔罗牌 → 每次训练的提高
        self.next = dict(zip(NEXT, gains(next_path(r) for r in both[TAROT])))  # 还没放进商店的东西 → 每次训练的提高
        self.timing = [json.loads(timing_path(r).read_text()) for r in both[TAROT]]
        stage = [np.load(farther_path(r)) for r in both[TAROT]]
        self.farther = {n: np.array([[(x[k] >= done).mean() for done in (3, 6, 9)] for x in stage]) for n, k in ((PLAIN, "plain"), (TAROT, "tarot"))}  # 没练过第三底注，直接往下打：种子 × 过第几底注

    @staticmethod
    def _boss(seed, name, *bosses):
        stage = load(seed, name)
        at = np.isin(load(seed, name, "boss"), bosses) & (stage >= 5)
        return (stage[at] == 6).sum(), at.sum()

    def beat(self, name, bosses):
        """每次训练打过这几种第二底注 Boss 的比例。"""
        return np.array([won / fights for won, fights in (self._boss(s, name, *bosses) for s in self.seeds)])

    def per(self, n, place, *key):
        """每店平均。"""
        return self.study[n][(place, *key)] / self.study[n][place, "visit"]

    def used(self, tarot=None, place=None):
        """战斗中用掉几张。"""
        return sum(v for k, v in self.ledger[TAROT].items() if k[0] == "used" and k[2] != "shop" and tarot in (None, k[1]) and place in (None, k[2]))

    def rate(self, tarot, n=None):
        """买得起时买下的比例。"""
        n = n or self.ledger[TAROT]
        return n["bought", tarot] / max(n["offer", tarot], 1)


def parts_chart(d):
    rows = []
    for n, label in PARTS.items():
        mean, low, high = interval(d.p2[n])
        color = "--s1" if n == TAROT else "--s0"
        rows.append((label, [*((v, color, True) for v in d.p2[n]), (mean, color, False)], (low, high, color), [[one(mean), "平均", color], [f"{low:.1%}–{high:.1%}", "95% 区间", ""]]))
    values = np.concatenate([[*interval(d.p2[n]), *d.p2[n]] for n in PARTS])
    low, high = np.floor(values.min() * 20) / 20, np.ceil(values.max() * 20) / 20
    data = table(["", *(f"训练 {i + 1}" for i in range(len(d.seeds))), "平均 [95% 区间]", "比完整策略（百分点）"],
                 [[label, *map(one, d.p2[n]), span(d.p2[n]), "" if n == TAROT else span(d.p2[n] - d.p2[TAROT], signed)] for n, label in PARTS.items()])  # fmt: skip
    return dots(rows, low, high, np.arange(low, high + 0.001, 0.05), pct, "每次去掉一样之后的 P2", left=225), data


def value_chart(d):
    """每种塔罗牌：白送一张值多少，和它自己愿不愿意买。"""
    value = {t: interval(x) for t, x in d.gifts.items()}
    order = sorted(value, key=lambda t: -value[t][0])
    color = lambda t: "--s1" if t in AIMED else "--s2"
    low, high = np.floor(min(v[1] for v in value.values()) * 50) / 50, np.ceil(max(v[2] for v in value.values()) * 50) / 50
    rows = [(SHORT[t], *value[t], d.rate(t), color(t), [[signed(value[t][0]), "白送一张，P2 提高几个百分点", color(t)], [pct(d.rate(t)), "买得起时买下", ""], [NAME[t].split("（")[1].rstrip("）"), "", ""]]) for t in order]
    chart = twin(rows, np.arange(low, high + 0.001, 0.02), np.arange(0, 1.01, 0.25), ("白送一张，P2 提高几个百分点", "买得起时买下的比例"), (lambda x: f"{x * 100:.0f}".replace("-", "−"), pct), "每种塔罗牌的价值和购买比例")
    data = table(["塔罗牌", "白送一张（百分点）", "买得起时买下", *(f"训练 {i + 1}" for i in range(len(d.seeds)))], [[NAME[t], span(d.gifts[t], signed), pct(d.rate(t)), *(pct(d.rate(t, n)) for n in d.each)] for t in order])
    rank = lambda x: np.argsort(np.argsort(x))
    return chart, data, np.corrcoef(rank([value[t][0] for t in order]), rank([d.rate(t) for t in order]))[0, 1]


def next_chart(d):
    """还没放进商店的东西，开局白送一样值多少。"""
    value = {name: interval(x) for name, x in d.next.items()}
    order = sorted(value, key=lambda n: -value[n][0])
    color = lambda n: {"标准": "--s1", "幻灵": "--s2", "优惠": "--s3"}.get(n[:2], "--s0")
    low, high = np.floor(min(v[1] for v in value.values()) * 50) / 50, np.ceil(max(v[2] for v in value.values()) * 50) / 50
    rows = [(n, [(value[n][0], color(n), False)], (*value[n][1:], color(n)), [[signed(value[n][0]), "P2 提高几个百分点", color(n)], [f"{signed(value[n][1])} 到 {signed(value[n][2])}", "95% 区间", ""]]) for n in order]
    write = lambda x: f"{x * 100:.0f}".replace("-", "−") if round(x * 100) else "0"
    return dots(rows, low, high, np.arange(low, high + 0.001, 0.02), write, "还没放进商店的东西值多少", left=250, step=29), table(["开局白送", "P2 提高（百分点）"], [[n, span(d.next[n], signed)] for n in order])


def when_chart(d):
    value = [d.used(place=p) / d.ledger[TAROT]["games"] for p in SLOT]
    top = np.ceil(max(value) * 5) / 5
    return columns(list(SLOT.values()), [("每局用几张", value, "--s1")], top, np.arange(0, top + 0.01, 0.2), lambda x, *_: f"{x:.2f}".rstrip("0").rstrip(".") if x else "0", "每个盲注平均用掉几张塔罗牌", unit="张")


def boss_chart(d):
    a, b = (d.fights[n][..., 0] / np.maximum(d.fights[n][..., 1], 1) for n in (PLAIN, TAROT))  # 种子 × Boss
    n, order = d.fights[TAROT][..., 1].sum(0), b.mean(0).argsort()
    rows = [(full_name(BOSSES[j]), [(a[:, j].mean(), "--s0", False), (b[:, j].mean(), "--s1", False)], (*sorted((a[:, j].mean(), b[:, j].mean())), "--s1"),
             [[pct(b[:, j].mean()), "加塔罗牌", "--s1"], [pct(a[:, j].mean()), "不加塔罗牌", "--s0"], [f"{n[j]:,}", "场", ""]]) for j in order]  # fmt: skip
    low = np.floor(min(a.mean(0).min(), b.mean(0).min()) * 5) / 5
    data = table(["Boss（限制）", "不加塔罗牌", "加塔罗牌", "提高（百分点）", "场数"], [[full_name(BOSSES[j]), pct(a[:, j].mean()), pct(b[:, j].mean()), span(b[:, j] - a[:, j], signed), f"{n[j]:,}"] for j in order])
    return dots(rows, low, 1, np.arange(low, 1.01, 0.1), pct, "第二底注每种 Boss 的通过率", left=230, step=30), data, dict(zip(BOSSES, zip(a.mean(0), b.mean(0))))


def curve_chart(d):
    at = [u for u, _ in d.curve[TAROT][0]]
    mean = {n: np.mean([[p for _, p in run] for run in runs], 0) for n, runs in d.curve.items()}
    low, high = np.floor(min(v.min() for v in mean.values()) * 20) / 20, np.ceil(max(v.max() for v in mean.values()) * 20) / 20
    chart = lines(at, [(label, mean[n], color) for n, (label, color) in zip((PLAIN, TAROT), TWO)], low, high, np.arange(low, high + 0.001, 0.05), np.arange(0, at[-1] + 1, 20), lambda v, exact=False: one(v) if exact else pct(v),
                  lambda v: f"{v:.0f}", "训练过程中的 P2", note="更新次数")  # fmt: skip
    return chart, table(["更新次数", "不加塔罗牌", "加塔罗牌"], [[u, one(x), one(y)] for u, x, y in zip(at, mean[PLAIN], mean[TAROT])]), mean


def money_chart(d):
    leave = {n: [d.per(n, p, "leave") for p in PLACES] for n in (PLAIN, TAROT)}
    top = np.ceil(max(map(max, leave.values())) / 5) * 5
    chart = columns(SHOPS, [(label, leave[n], color) for n, (label, color) in zip((PLAIN, TAROT), TWO)], top, np.arange(0, top + 1, 5), lambda x, *_: f"{x:.0f}" if x == int(x) else f"{x:.1f}", "离店时的钱", unit="元")
    return chart, table(["", *SHOPS], [[label, *(f"{x:.1f}" for x in leave[n])] for n, (label, _) in zip((PLAIN, TAROT), TWO)]), leave


def hands_chart(d):
    def share(n):
        total = sum(v for k, v in d.tally[n].items() if k[:2] == ("Boss2", "points"))
        return {h: d.tally[n]["Boss2", "points", h] / total for h in HAND}

    a, b = share(PLAIN), share(TAROT)
    names = sorted(HAND, key=lambda h: -a[h] - b[h])[:6]
    series = [(label, [*(x[h] for h in names), 1 - sum(x[h] for h in names)], color) for (label, color), x in zip(TWO, (a, b))]
    top = np.ceil(max(max(v) for _, v, _ in series) * 5) / 5
    return columns([*(HAND[h] for h in names), "其他"], series, top, np.arange(0, top + 0.01, 0.2), pct, "第二底注 Boss 战的得分来自哪种牌型"), a, b


def main():
    from .report_tarot_text import body  # 正文单独放，这里只管数据和图

    text = page("加上塔罗牌：统计报告", body(Data()))
    print(f"写好 {reports.save('tarot', text)}（{len(text) / 1e3:.0f} KB）")


if __name__ == "__main__":
    main()
