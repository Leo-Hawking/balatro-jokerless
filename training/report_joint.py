"""出牌和商店联合训练的统计报告，一个网页文件：python -m training.report_joint

只读存好的结果（confirm_joint、evidence、各次训练的目录），几秒写出 data/training/joint_report.html。
"""

import json
import pickle
from collections import Counter

import numpy as np

from .ante_two import DATA
from .charts import columns, dots, figure, fold, legend, lines, page, table, tiles
from .confirm import interval
from .confirm_joint import CONTRASTS, NEW, OLD, OUT, cases, load, runs
from .evidence import UPS
from .joint import BOSSES
from .probe import STRAIGHTS
from .replay import HAND, SLOT, TO, describe
from .splits import CONFIRM3
from .study import BOSS, habits, limits, money

BP, BV, PB, PV, FROZEN = "加 Boss 练习", "纯新局", "旧出牌+新商店", "新出牌+按价值", "冻结出牌"
SHOPS = [TO[p] for p in list(SLOT)[1:]]
pct = lambda x, *_: f"{x:.0%}"
one = lambda x, *_: f"{x:.1%}"
signed = lambda x, *_: f"{x * 100:+.1f}".replace("-", "−")
span = lambda x, f=one: "{} [{}, {}]".format(*map(f, interval(x)))


def html(markdown, drop=()):
    """replay、study 里现成的 Markdown 表格转成网页表格，标题转成小标题。drop 是不要的小节。"""
    out, block, skip = [], [], False
    for line in [*markdown, ""]:
        if line.startswith("### "):
            skip = line[4:] in drop
        if skip:
            continue
        if line.startswith("|"):
            block.append([c.strip(" ") for c in line.strip("|").split("|")])  # 全角空格是缩进，要留着
            continue
        if block:
            out.append(table(block[0], block[2:]))
            block = []
        if line.startswith("### "):
            out.append(f"<h3>{line[4:]}</h3>")
        elif line:
            out.append(f"<p>{line}</p>")
    return "".join(out)


class Data:
    def __init__(self):
        todo = cases()
        self.pairs, self.final = [s for s, r in todo.items() if BP in r], [s for s, r in todo.items() if NEW in r]
        rate = lambda seeds, names, k: {n: np.array([(load(s, n) >= k).mean() for s in seeds]) for n in names}
        names = list(todo[self.final[0]])
        self.p1, self.p2 = (rate(self.final, names, k) for k in (3, 6))
        self.arms = rate(self.pairs, (BP, BV), 6)
        self.frozen = rate([s for s, r in todo.items() if FROZEN in r], (FROZEN, BV), 6)
        self.stage = {n: np.concatenate([load(s, n) for s in self.final]) for n in names}
        self.tally, self.study = {}, {}
        for n in (OLD, NEW):
            both = [pickle.loads((OUT / f"{s}-{n}.pkl").read_bytes()) for s in self.final]
            self.tally[n], self.study[n] = (sum((b[k] for b in both), Counter()) for k in ("tally", "study"))
        curve = lambda seeds: [json.loads((OUT / f"{s}-curve.json").read_text()) for s in seeds]
        self.curve, self.pair_curve = curve(self.final), curve(self.pairs)
        grab = lambda what, seeds: [dict(np.load(OUT / f"{s}-{what}.npz")) for s in seeds]
        self.planets, self.duel, self.bosses, self.pair_bosses = grab("planets", self.final), grab("duel", self.final), grab("bosses", self.final), grab("bosses", self.pairs)
        self.rules = np.array([r["won"].mean(1) for r in grab("rules", self.final)])  # 种子 × (各条规则 + 商店网络)
        self.runs = {**runs("practice50", "plain50"), **runs("final")}
        rows = [json.loads(x) for x in (DATA / self.runs[self.final[0]]["final"] / "metrics.jsonl").read_text().splitlines()]
        self.seconds, self.updates, self.launched = rows[-1]["seconds"], len(rows), rows[-1]["launched"]
        evals = [[json.loads(x) for x in (DATA / self.runs[s]["final"] / "evals.jsonl").read_text().splitlines()] for s in self.final]
        self.clock = np.mean([[e["seconds"] for e in run] for run in evals], 0)  # 每个检查点用了多少秒
        before = [[json.loads(x) for x in (DATA / self.runs[s]["start"] / "evals.jsonl").read_text().splitlines()] for s in self.final]
        self.plateau = {e["seen"]: np.mean([run[i]["P2"] for run in before]) for i, e in enumerate(before[0])}  # 起点那次训练的曲线
        self.rows = {k: np.mean([r[k]["rows"] for r in rows]) for k in ("play", "shop")} | {"free": np.mean([r["shop"]["free"] for r in rows])}

    def per(self, n, place, *key):
        """每店平均。"""
        return self.study[n][(place, *key)] / self.study[n][place, "visit"]


def swap(d):
    rows, names = [], (("旧出牌 + 按价值买", OLD), ("新出牌 + 按价值买", PV), ("旧出牌 + 新商店", PB), ("新出牌 + 新商店", NEW))
    for label, n in names:
        mean, low, high = interval(d.p2[n])
        color = "--s1" if n == NEW else "--s0"
        rows.append((label, [*((v, color, True) for v in d.p2[n]), (mean, color, False)], (low, high, color), [[one(mean), "平均", color], [f"{low:.1%}–{high:.1%}", "95% 区间", ""]]))
    values = [v for _, n in names for v in interval(d.p2[n])]
    low, high = np.floor(min(values) * 20) / 20, np.ceil(max(values) * 20) / 20
    chart = dots(rows, low, high, np.arange(low, high + 0.001, 0.05), pct, "四种组合的 P2")
    return chart, table(["组合", *(f"种子 {s}" for s in d.final), "平均 [95% 区间]"], [[label, *map(one, d.p2[n]), span(d.p2[n])] for label, n in names])


def rule_chart(d):
    rows, names = [], [*STRAIGHTS, "商店网络"]
    for i, n in enumerate(names):
        mean, low, high = interval(d.rules[:, i])
        color = "--s1" if n == "商店网络" else "--s0"
        rows.append((n, [*((v, color, True) for v in d.rules[:, i]), (mean, color, False)], (low, high, color), [[one(mean), "平均", color], [f"{low:.1%}–{high:.1%}", "95% 区间", ""]]))
    low, high = np.floor(d.rules.min() * 20) / 20, np.ceil(d.rules.max() * 20) / 20
    chart = dots(rows, low, high, np.arange(low, high + 0.001, 0.05), pct, "手写规则一处一处改的 P2")
    data = table(["商店规则", "P2 [95% 区间]", "比原来的规则（百分点）"], [[n, span(d.rules[:, i]), span(d.rules[:, i] - d.rules[:, 0], signed) if i else ""] for i, n in enumerate(names)])
    return chart, data


def curves(runs, arms, top=0.8):
    """arms: (标签, 名字, 颜色)。每个点是各次训练的平均。"""
    mean = {a: np.mean([[p for _, p in c[a]] for c in runs], 0) for a, *_ in arms}
    xs = np.mean([[x / 1e4 for x, _ in c[a]] for c in runs for a, *_ in arms], 0)
    start = np.mean([c["start"] for c in runs])
    chart = lines(xs, [(name, mean[a], color) for a, name, color in arms], 0, top, np.arange(0, top + 0.01, 0.2), np.arange(0, xs[-1] + 1, 100 if xs[-1] > 200 else 20), lambda v, exact=False: one(v) if exact else pct(v),
                  lambda v: f"{v:.0f}", "训练过程中的 P2", mark=(start, f"起点：旧出牌 + 按价值买 {start:.1%}"), note="出牌决策数（万次）")  # fmt: skip
    return chart, table(["更新次数", "出牌决策", *(name for _, name, _ in arms)], [[10 * i, f"{x:.0f} 万", *(one(mean[a][i]) for a, *_ in arms)] for i, x in enumerate(xs)])


def boss_chart(d):
    rate = lambda runs, k: np.array([r[k].mean(0) for r in runs])  # 种子 × (18 种 Boss + 没有限制)
    old, new, ahead = (rate(d.bosses, k) for k in ("old", "new", "ahead"))
    free, order, deep = new[:, -1].mean(), new.mean(0)[:-1].argsort(), len(d.bosses[0]["ahead"])
    room = ahead - np.array([r["new"][:deep].mean(0) for r in d.bosses])  # 推演只打了前面几个局面，只能和同样的局面比
    rows = [(BOSS[BOSSES[j]], [(old[:, j].mean(), "--s0", False), (new[:, j].mean(), "--s1", False)], (*sorted((old[:, j].mean(), new[:, j].mean())), "--s1"),
             [[pct(new[:, j].mean()), "训练后的出牌", "--s1"], [pct(old[:, j].mean()), "训练前的出牌", "--s0"], [BOSSES[j][3:], "英文代号", ""]]) for j in order]  # fmt: skip
    chart = dots(rows, 0, 1, np.arange(0, 1.01, 0.2), pct, "每种 Boss 的通过率，训练前后", left=230, step=30, mark=(free, f"没有限制时 {free:.0%}"))
    whole = lambda x: f"{x * 100:+.0f}".replace("-", "−") if round(x * 100) else "0"
    data = table(["限制（Boss）", "训练前的出牌", "训练后的出牌", "提高（百分点）", f"推演再多过（{deep * len(d.bosses)} 场）"],
                 [[f"{BOSS[BOSSES[j]]}（{BOSSES[j][3:]}）", pct(old[:, j].mean()), pct(new[:, j].mean()), span(new[:, j] - old[:, j], signed), whole(room[:, j].mean())] for j in order])  # fmt: skip
    return chart, data


def hands_chart(d):
    def share(n):
        total = sum(v for k, v in d.tally[n].items() if k[:2] == ("Boss2", "points"))
        return {h: d.tally[n]["Boss2", "points", h] / total for h in HAND}

    a, b, names = share(OLD), share(NEW), ("Flush", "Straight", "Full House", "Pair", "Two Pair", "Three of a Kind")
    series = [(label, [*(x[h] for h in names), 1 - sum(x[h] for h in names)], color) for label, x, color in (("训练前", a, "--s0"), ("训练后", b, "--s1"))]
    top = np.ceil(max(max(v) for _, v, _ in series) * 5) / 5
    return columns([*(HAND[h] for h in names), "其他"], series, top, np.arange(0, top + 0.01, 0.2), pct, "第二底注 Boss 战的得分来自哪种牌型"), a, b


def planet_chart(d):
    names = list(UPS)[1:]
    gain = {who: np.array([[(r[who][i].astype(float) - r[who][0]).mean() for i in range(1, len(UPS))] for r in d.planets]) for who in ("start", "final")}
    top = np.ceil(max(g.mean(0).max() for g in gain.values()) * 20) / 20
    chart = columns([n.replace("升一级", "") for n in names], [("旧策略", gain["start"].mean(0), "--s0"), ("新策略", gain["final"].mean(0), "--s1")], top, np.arange(0, top + 0.01, 0.05),
                    lambda x, *_: f"{x * 100:.0f}", "开局送一级，P2 提高几个百分点", unit="百分点")  # fmt: skip
    return chart, table(["开局送一级", "旧策略", "新策略"], [[n, *(span(gain[w][:, i], signed) for w in ("start", "final"))] for i, n in enumerate(names)]), gain


def duel_table(d):
    rows, gap = [], {}
    for who, label in (("start", "旧策略"), ("final", "新策略")):
        own = np.concatenate([r[f"{who}_own"] for r in d.duel])
        diff = np.array([(r[f"{who}_won"][:, 1].mean() - r[f"{who}_won"][:, 0].mean()) for r in d.duel])
        gap[who] = diff
        won = np.concatenate([r[f"{who}_won"].mean(2) for r in d.duel])
        rows.append([label, f"{len(own):,}", pct((own == 0).mean()), pct((own == 1).mean()), one(won[:, 0].mean()), one(won[:, 1].mean()), span(diff, signed)])
    return table(["", "遇到的局面", "自己拿同花", "自己拿顺子", "拿同花后的 P2", "拿顺子后的 P2", "顺子比同花（百分点）"], rows), gap


def money_chart(d):
    leave = {n: [d.per(n, p, "leave") for p in list(SLOT)[1:]] for n in (OLD, NEW)}
    top = np.ceil(max(map(max, leave.values())) / 5) * 5
    return columns(SHOPS, [("训练前", leave[OLD], "--s0"), ("训练后", leave[NEW], "--s1")], top, np.arange(0, top + 1, 5), lambda x, *_: f"{x:.0f}" if x == int(x) else f"{x:.1f}", "离店时的钱", unit="元"), leave


def main():
    from .report_text import body  # 正文单独放，这里只管数据和图

    text = page("出牌和商店联合训练：统计报告", body(Data()))
    (DATA / "joint_report.html").write_text(text)
    print(f"写好 {DATA / 'joint_report.html'}（{len(text) / 1e3:.0f} KB）")


if __name__ == "__main__":
    main()
