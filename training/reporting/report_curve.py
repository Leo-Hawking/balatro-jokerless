"""多练普通开局、后期给分更重，这一阶段的统计报告，一个网页文件：python -m training.reporting.report_curve

只读存好的结果，十几秒写出 data/training/reports/ 里的第 8 份。要先跑完：

    python -m training.joint --start T8-T891-s101-plans --seed 111 --tag plain --curve line2 …    # 六次正式训练，完整参数见报告最后一节
    python -m training.studies.confirm_curve 111 112 113                                                  # 没用过的开局上的成绩，逐步重放拆开
    python -m training.reporting.report_curve think                                                        # 价值头对白送的牌怎么估，存一份，约 1 分钟
    python -m training.studies.known --save data/training/confirm8/known.json …                           # 只换 Boss、只换跳盲奖励，选择变多少
"""

import json
import pickle
import re
import sys
from collections import Counter

import numpy as np
from scipy.stats import t as student

from .. import vote
from ..ante_two import DATA
from ..rewards import worths
from ..studies import confirm_curve as test
from ..studies import confirm_plans, each, ends, headstart, lastshop, levels
from ..studies.branches import spread
from ..studies.confirm import interval
from ..studies.confirm_curve import PLAIN, START, STEEP
from ..studies.journey import ANTES
from ..studies.skips import NAMES as TAG_NAME
from . import report_plans as r
from . import report_plans_text as t
from . import reports
from .charts import bars, dots, figure, fold, legend, lines, page, table, tiles
from .report_joint import pct
from .report_plans import plus, two
from .report_plans_text import above, below, verdict

TITLE = "多练、后期给分更重、三个策略投票，哪样让通关率涨得多"
COLOR = {START: "--soft", PLAIN: "--s1", STEEP: "--s2"}
CURVE, STEP = {PLAIN: "line2", STEEP: "exp1.5"}, 6  # 训练过程的图，每 6 次更新一个点
points = lambda x: "{:+.1f}（{:+.1f} 到 {:+.1f}）".format(*(100 * v for v in interval(x))).replace("-", "−")  # 比例之差，百分点


class Data(r.Data):
    def __init__(self):
        self.seeds, self.names, self.games = list(test.RUNS), [START, PLAIN, STEEP], test.GAMES
        self.p = {n: test.gather(n) for n in self.names}
        self.parts = {n: [pickle.loads(test.path(s, n, ".pkl").read_bytes()) for s in self.seeds] for n in self.names}
        self.rows = {n: [[json.loads(x) for x in (DATA / test.cases(s)[n] / "metrics.jsonl").read_text().splitlines()] for s in self.seeds] for n in (PLAIN, STEEP)}
        self.cfg = json.loads((DATA / test.cases(self.seeds[0])[PLAIN] / "config.json").read_text())

    def win(self, name):
        return self.p[name][:, 7]

    def path(self, name, f):
        """训练中的普通开局，每 STEP 次更新合成一个点。f 从过各底注的比例里取一个数。"""
        runs, out = self.rows[name], []
        for u in range(STEP, min(map(len, runs)) + 1, STEP):
            some = [x["plans"]["free"] for run in runs for x in run[u - STEP : u]]
            out.append((u, np.average([f(x[1]) for x in some], weights=[x[0] for x in some])))
        return np.array(out).T


def sure(x, unit=" 个百分点"):
    """通关率之差，说成半句话，前面要接“和谁比，”。"""
    m = 100 * abs(np.mean(x))
    mean, low, high = (f"{100 * v:+.1f}".replace("-", "−") for v in interval(x))
    return f"高 {m:.1f}{unit}" if above(x) else f"低 {m:.1f}{unit}" if below(x) else f"分不出高下（{mean}{unit}，区间 {low} 到 {high}）"


# ---------------------------------------------------------------- 成绩


each_ = lambda x: "、".join(f"{100 * v:+.1f}" for v in x).replace("-", "−")


def summary(d):
    more, curve, both = d.win(PLAIN) - d.win(START), d.win(STEEP) - d.win(PLAIN), d.win(STEEP) - d.win(START)
    got = {zh: x for zh, x in voted().items() if zh != START}
    return tiles([
        ("多打普通开局", " → ".join(f"{d.win(n).mean():.1%}" for n in (START, PLAIN)), f"通关率。平均过 {d.mean(START).mean():.2f} → {d.mean(PLAIN).mean():.2f} 个底注"),
        ("后期给分更重", f"{d.win(STEEP).mean():.1%}", f"通关率，1.5 倍曲线。平均过 {d.mean(STEEP).mean():.2f} 个底注"),
        *([("三个策略一起投票", "、".join(f"{x[:, 7].mean():.1%}" for _, x in got.values()), "通关率，两种曲线各一组。平均过 " + "、".join(f"{x[:, 8].mean():.2f}" for _, x in got.values()) + " 个底注")] if got else []),
    ]) + f"""
<h2>结论</h2>
<ol>
{team()}
<li><b>{'多打普通开局有用' if above(more) or above(d.diff(PLAIN, START)) else '多打普通开局，这一次没有带来看得出的提高'}。</b>和起点比，通关率{sure(more)}，平均{verdict(d.diff(PLAIN, START))}。三次训练分别差 {each_(more)} 个百分点：练同样的东西，练出来的好坏能差这么多，比要看的效果还大。</li>
<li><b>{'后期给分更重，通关率更高' if above(curve) else '后期给分更重，通关率反而更低' if below(curve) else '后期给分更重，看不出更好'}。</b>和现在的曲线比，通关率{sure(curve)}，平均{verdict(d.diff(STEEP, PLAIN))}。和起点比，通关率{sure(both)}，平均{verdict(d.diff(STEEP, START))}。</li>
<li><b>牌组改好以后值多少，网络已经知道。</b>训练之前量的：各种塔罗牌白送 3 张，价值头估的和真打的相关 0.97。所以这一阶段没有另外给“牌力涨了”的分。缺的是一局里改牌的机会，见“训练之前先量了什么”。</li>
</ol>
"""


def team():
    """投票的结论，一条。只说这一阶段练出来的两组。"""
    if not (got := {zh: x for zh, x in voted().items() if zh != START}):
        return ""
    say = "；".join(f"{zh}这一组，通关率 {one[:, 7].mean():.1%} → {all_[:, 7].mean():.1%}，{verdict(all_[:, 8] - one[:, 8])}" for zh, (one, all_) in got.items())
    good = all(above(all_[:, 7] - one[:, 7]) for one, all_ in got.values())
    one, all_ = vote.gather("mix")
    if len(one) == 3:
        say += f"。同一次训练的两个版本还可以把参数取平均，合成一个网络，计算量不变，通关率 {one[:, 7].mean():.1%} → {all_[:, 7].mean():.1%}"
    return f"<li><b>{'三次训练的策略一起投票，不用再训练就更强' if good else '三次训练的策略一起投票，看不出更强'}。</b>{say}。单个策略里还有不少没学准的地方，多半在后期。</li>"


def noise(d):
    """训练之间的差别有多大、牌局运气占多少，要练几次才看得清 2 个百分点。返回一段话。"""
    each_run = {n: [test.load(s, n) == 24 for s in d.seeds] for n in d.names}
    apart = np.mean([np.std([x.mean() for x in runs], ddof=1) for runs in each_run.values()])
    luck = np.mean([x.std() / len(x) ** 0.5 for runs in each_run.values() for x in runs])
    gap = np.std(d.win(PLAIN) - d.win(START), ddof=1)
    need = next(n for n in range(3, 100) if student.ppf(0.975, n - 1) * gap / n**0.5 <= 0.02)
    return f"""<p>同一组的三次训练，通关率的标准差平均 {100 * apart:.1f} 个百分点，其中牌局的运气只占 {100 * luck:.1f} 个，其余是训练本身不稳。粗算一下，照这样要看清 2 个百分点的差别，大约得练 {need} 次，三次不够。所以下一步先想办法让训练稳下来，而不是加评估的局数。</p>"""


def scores(d):
    names = [START, PLAIN, STEEP]
    rows, low, high = [], [], []
    for n in names:
        x = d.win(n)
        m, a, b = interval(x)
        low.append(min(a, *x)), high.append(max(b, *x))
        rows.append((n, [*((v, COLOR[n], True) for v in x), (m, COLOR[n], False)], (a, b, COLOR[n]), [(f"{m:.1%}", "三次训练的平均"), (f"{a:.1%} 到 {b:.1%}", "95% 区间"), ("、".join(f"{v:.1%}" for v in x), "每次训练")]))
    low, high = max(0, np.floor(min(low) * 20) / 20), np.ceil(max(high) * 20) / 20
    win = dots(rows, low, high, np.arange(low, high + 0.001, 0.05), lambda v: f"{v:.0%}", "通关率", left=130, step=34)
    pairs = [(f"{PLAIN} 减 {START}", d.diff(PLAIN, START)), (f"{STEEP} 减 {START}", d.diff(STEEP, START)), (f"{STEEP} 减 {PLAIN}", d.diff(STEEP, PLAIN))]
    gaps = [(f"{a} 减 {b}", 100 * (d.p[a] - d.p[b])[:, :8].mean(0), c) for a, b, c in ((PLAIN, START, "--s1"), (STEEP, START, "--s2"))]
    most = max(abs(v).max() for _, v, _ in gaps)
    step = 1 if most <= 4 else 2 if most <= 8 else 4
    far = step * np.ceil(most / step)  # 刻度总含 0
    say = lambda v, tip=False: (f"{v:+.1f}" if tip else f"{v:+.0f}" if v else "0").replace("-", "−")
    ante = lines(np.array(ANTES), gaps, -far, far, np.arange(-far, far + 0.1, step), ANTES, say, lambda v: f"{v:.0f}", "各底注比起点多过几个百分点", mark=(0, "起点"), note="第几底注")
    return f"""
<h2>成绩</h2>
<p>每次训练 {d.games:,} 个没用过的开局，三个策略打的是同一批。空心点是每次训练，实心点是平均，横线是 95% 区间。</p>
{figure("通关率", "过第 8 底注 Boss 的局，占全部开局的比例。", win)}
{r.pass_table(d, names)}
{noise(d)}
{figure("平均多过几个底注", "碰到虚线就是分不出高下。", r.gain_chart(d, pairs, ["--s1", "--s2", "--soft"], "平均多过几个底注"))}
{figure("多过的在哪几个底注", "打过各个底注 Boss 的比例，减去起点的，百分点。", ante, table(["百分点", *(f"第 {a} 底注" for a in ANTES)], [[f"{a} 减 {b}", *(points(x) for x in (d.p[a] - d.p[b])[:, :8].T)] for a, b in ((PLAIN, START), (STEEP, START), (STEEP, PLAIN))]), legend([(n, c) for n, _, c in gaps]))}
"""


def learning(d):
    got = {n: d.path(n, sum) for n in (PLAIN, STEEP)}
    won = {n: d.path(n, lambda p: p[-1]) for n in (PLAIN, STEEP)}
    xs = got[PLAIN][0]
    ys = np.concatenate([x[1] for x in got.values()])
    low, high = np.floor(ys.min() * 5) / 5, np.ceil(ys.max() * 5) / 5
    far = lines(xs, [(n, x[1], COLOR[n]) for n, x in got.items()], low, high, np.arange(low, high + 0.01, 0.2), xs[1::2], lambda v, tip=False: f"{v:.2f}" if tip else f"{v:.1f}", lambda v: f"{v:.0f}", "训练中平均过几个底注", note="更新次数")
    top = np.ceil(max(x[1].max() for x in won.values()) * 50) / 50
    win = lines(xs, [(n, x[1], COLOR[n]) for n, x in won.items()], 0, top, np.arange(0, top + 0.001, 0.02), xs[1::2], lambda v, tip=False: f"{v:.1%}" if tip else f"{v:.0%}", lambda v: f"{v:.0f}", "训练中的通关率", note="更新次数")
    data = table(["更新次数", *(f"{n}，{what}" for what in ("平均过几个", "通关") for n in got)], [[f"{x - STEP + 1:.0f} 到 {x:.0f}", *(two(g[1][i]) for g in got.values()), *(f"{g[1][i]:.1%}" for g in won.values())] for i, x in enumerate(xs)])
    last = {n: (np.mean(x[1][-2:]) - np.mean(x[1][-4:-2])) * 100 for n, x in won.items()}
    dip = [f"{n}从 {y[1]:.2f} 掉到 {y[2:].min():.2f}，最后回到 {y[-1]:.2f}" for n, (_, y) in got.items()]
    return f"""
<h2>训练过程</h2>
<p>训练里的普通开局，每 {STEP} 次更新一个点，三次训练合在一起，每个点约 {400 * STEP * 3:,} 局。训练时动作带随机，所以比评估低。最左边那个点偏低是假象：先打完的都是输得早的短局。</p>
<p>中间有一个坑。策略从第 5 次更新开始变，学习率几次更新就爬到全速，原来练稳的打法先被晃散，等学习率慢慢降到 0 才收回来：{"；".join(dip)}。所以大部分更新多半是在补自己晃掉的，真正往上走的只有最后一小段。最后 12 次更新和再往前 12 次比，通关率的变化：{"，".join(f"{n} {v:+.1f}".replace("-", "−") for n, v in last.items())} 个百分点。</p>
{figure("平均过几个底注", "", far, data)}
{figure("通关率", "", win)}
"""


# ---------------------------------------------------------------- 打法


BIG = [r.at_fight[f"打{h}"] for h in ("Straight", "Flush", "Full House", "Four of a Kind", "Straight Flush", "Five of a Kind", "Flush House", "Flush Five")]


def losses(d):
    """输在哪个底注的哪种盲注，输的时候差多少分、大牌型打出来几手。"""
    at = r.at_fight
    t = {n: np.concatenate([x["fights"] for x in d.parts[n]]) for n in d.names}
    lost = {n: x[x[:, at["won"]] == 0] for n, x in t.items()}
    every, slot = d.games * len(d.seeds), ("小盲", "大盲", "Boss")
    share = lambda x, a, s=None: ((x[:, at["ante"]] == a) & (True if s is None else x[:, at["slot"]] == s)).sum() / every
    where = table(["占全部开局", *(f"第 {a} 底注" for a in ANTES), "通关"], [[n, *(f"{share(lost[n], a):.1%}" for a in ANTES), f"{d.win(n).mean():.1%}"] for n in d.names])
    split = "".join(f"<h4>{n}</h4>" + table(["", *(f"第 {a} 底注" for a in ANTES)], [[zh, *(f"{share(lost[n], a, s):.1%}" for a in ANTES)] for s, zh in enumerate(slot)]) for n in d.names)
    rows, said = [], {}
    for lo in (1, 3, 5, 7):
        for zh, x in (("输的", lost[PLAIN]), ("赢的", t[PLAIN][t[PLAIN][:, at["won"]] == 1])):
            x = x[(x[:, at["ante"]] >= lo) & (x[:, at["ante"]] <= lo + 1)]
            big, got = x[:, BIG].sum(1), x[:, at["total"]] / x[:, at["target"]]
            close = (big > 0) & (x[:, at["total"]] + x[:, at["best"]] >= x[:, at["target"]])
            said[lo, zh] = np.stack([big, close])
            rows.append([f"第 {lo}、{lo + 1} 底注，{zh}", f"{len(x):,}", *(f"{(big == k).mean():.0%}" for k in (0, 1, 2)), f"{(big >= 3).mean():.0%}", *((f"{close.mean():.0%}", f"{np.median(got):.0%}") if zh == "输的" else ("", ""))])
    (bad, near), (good, _) = (np.concatenate([said[lo, zh] for lo in (1, 3, 5, 7)], 1) for zh in ("输的", "赢的"))
    return f"""<h2>还输在哪</h2>
<p>死在各个底注的局：</p>
{where}
{fold("分成小盲、大盲、Boss", split)}
<p>每个盲注打出几手大牌型，也就是顺子、同花、葫芦、四条和更大的（{PLAIN}）：</p>
{table(["盲注", "场数", "大牌型 0 手", "1 手", "2 手", "3 手以上", "再来一手就够", "得分到目标的几成"], rows)}
<p>赢的盲注里 {(good == 1).mean():.0%} 只靠一手大牌型。输的里面，{(bad == 0).mean():.0%} 一手都没有；另外 {near.mean():.0%} 打出来过，再来一手同样分数的就够。最后一列是中位数。</p>"""


def homes(d):
    """走到各底注时的家底。"""
    what = [("最高的牌型几级", "top", "{:.1f}"), ("有几块钱", "cash", "{:.0f}"), ("牌组几张", "size", "{:.1f}"), ("最多的花色占几成", "suit", "{:.0%}"), ("最多的点数几张", "rank", "{:.1f}"),
            ("玻璃牌几张", "m_glass", "{:.2f}"), ("钢铁牌几张", "m_steel", "{:.2f}"), ("蓝封几张", "Blue", "{:.2f}"), ("红封几张", "Red", "{:.2f}"), ("紫封几张", "Purple", "{:.2f}"), ("多彩牌几张", "polychrome", "{:.2f}"),
            ("每回合出牌几次", "hands", "{:.2f}"), ("弃牌几次", "discards", "{:.2f}"), ("手牌上限", "room", "{:.2f}")]  # fmt: skip
    out = []
    for a in (3, 5, 7, 8):
        rows = [[zh, *(form.format(d.home(n, k, a).mean()) for n in d.names)] for zh, k, form in what]
        rows.append(["走到这里的局占几成", *(pct(d.p[n][:, a - 2].mean()) for n in d.names)])
        out.append(fold(f"第 {a} 底注", table(["", *d.names], rows)))
    return f"<h2>走到各底注时的家底</h2><p>小盲开打之前，只算走到这个底注的局。</p>{''.join(out)}"


def cash(d):
    """每个底注离店时剩几块钱，打 Boss 前那家店单独算。"""
    left = lambda n, a: d.did(n, "money", antes=(a,)).sum() / d.did(n, "leave", antes=(a,)).sum()
    last = lambda n, a: d.did(n, "before_boss", ("money",), antes=(a,)).sum() / d.did(n, "before_boss", ("shops",), antes=(a,)).sum()
    head = ["", *(f"第 {a} 底注" for a in ANTES)]
    return f"""<h3>离店时剩几块钱</h3>
{table(head, [[f"{n}，{zh}", *(f"{f(n, a):.0f}" for a in ANTES)] for zh, f in (("所有店", left), ("Boss 前那家", last)) for n in d.names])}
<p>第 8 底注 Boss 前那家是最后一次花钱的机会，剩下的钱都没用。训练之前量过，那时候全花光，走到这里的局通关能多 3 个百分点。</p>"""


def shops(d):
    skipped = {n: Counter() for n in d.names}
    for n, c in skipped.items():
        for x in d.parts[n]:
            for (_, kind, *what), v in x["did"].items():
                if kind == "skip":
                    c[what[1]] += 100 * v / d.games / len(d.seeds)
    tags = table(["跳过时的标签", *d.names], [[TAG_NAME[k], *(f"{c[k]:.1f}" for c in skipped.values())] for k in sorted(TAG_NAME, key=lambda k: -skipped[PLAIN][k]) if max(c[k] for c in skipped.values()) > 0.1])
    ticket = {n: dict(t.tickets(d, n)) for n in d.names}
    keys = sorted({k for c in ticket.values() for k in c}, key=lambda k: -ticket[PLAIN].get(k, 0))
    return f"""<h2>商店里做什么</h2>
<p>平均每局几次：</p>
{t.shop_table(d, d.names)}
{fold("优惠券，平均 100 局买几张", table(["", *d.names], [[k, *(f"{ticket[n].get(k, 0):.1f}" for n in d.names)] for k in keys]))}
{fold(f"星球牌用掉还是卖掉，平均 100 局几张（{PLAIN}）", t.stars(d, PLAIN))}
{fold("跳过的盲注占几成", "".join(f"<h4>{n}</h4>{t.leaps(d, n)}" for n in d.names))}
{fold("跳过拿的是哪种标签，平均 100 局几次", tags)}
{cash(d)}
{habits(d)}
{known(d)}"""


def habits(d):
    """两种曲线的打法差在哪：几十样逐次训练成对比，只列区间不含 0 的。"""
    packs = {"arcana": "塔罗包", "celestial": "天体包", "spectral": "幻灵包", "standard": "标准包"}
    acts = {"买单张塔罗牌": ("tarot",), "买单张星球牌": ("planet",), "刷新": ("reroll",), "从标准包拿牌": ("added",), "买优惠券": ("voucher",), "跳过盲注": ("skip",), "卖掉牌": ("sold",),
            "用死神": ("used", ("c_death",)), "用倒吊人": ("used", ("c_hanged_man",)), "用正义": ("used", ("c_justice",))}  # fmt: skip
    have = {"最高的牌型几级": "top", "玻璃牌几张": "m_glass", "钢铁牌几张": "m_steel", "蓝封几张": "Blue", "红封几张": "Red", "多彩牌几张": "polychrome", "牌组几张": "size", "最多的花色占几成": "suit", "最多的点数几张": "rank", "每回合出牌几次": "hands", "弃牌几次": "discards", "手牌上限": "room"}
    all_ = {f"每局开{zh}": lambda n, k=k: d.did(n, "pack", (k,)) for k, zh in packs.items()}
    all_ |= {f"每局{zh}": lambda n, w=w: d.did(n, *w) for zh, w in acts.items()}
    all_ |= {f"第 {a} 底注离店时剩几块钱": lambda n, a=a: d.did(n, "money", antes=(a,)) / d.did(n, "leave", antes=(a,)) for a in ANTES}
    all_ |= {f"走到第 {a} 底注时，{zh}": lambda n, a=a, k=k: d.home(n, k, a) for a in (5, 7, 8) for zh, k in have.items()}
    got = {zh: [f(n) for n in d.names] for zh, f in all_.items()}
    rows = [[zh, *(two(x.mean()) for x in xs), r.gap(xs[2] - xs[1])] for zh, xs in got.items() if above(xs[2] - xs[1]) or below(xs[2] - xs[1])]
    return f"""<h3>两种曲线的打法差在哪</h3>
<p>比了 {len(all_)} 样，下面是区间不含 0 的 {len(rows)} 样，光凭运气也会碰上两三样：</p>
{table(["", *d.names, f"{STEEP} 减 {PLAIN}"], rows)}
<p>这几样指向同一件事：后期给分更重，它就更肯为后期投资，多开标准包拿带蓝封、多彩的牌，也多留一点钱。代价是前 4 个底注稍微难过一点，算下来通关率没有拉开。</p>"""


def known(d):
    """只换 Boss、只换跳盲奖励，选择变多少。没跑过 known 就是空的。"""
    file = test.OUT / "known.json"
    if not file.exists():
        return ""
    got = json.loads(file.read_text())
    rows = [[name, what, f"{a:.1%}", f"{b:.0%}", f"{c:.2f}"] for name, x in got["runs"].items() for what, (a, b, c) in x.items()]
    return f"""<h3>底注一开始就知道的事，它用不用</h3>
<p>原版里，上一个 Boss 打完，下一个底注的 Boss 和两张跳盲标签就定了。Boss 一直写在商店网络的输入里；两张标签这一阶段才补上，以前要到选那个盲注时才看得到。同样的 {got["states"]} 个局面（第 2 到第 6 底注的第一家店），别的都不变，只换其中一样：</p>
{table(["策略", "只换什么", "选择平均变多少", "最想做的事会变的局面", "估价上下差几个底注"], rows)}
<p>“选择平均变多少”：0% 是完全不看，100% 是换一个就全变。练完以后，只换跳盲奖励，{got["runs"][PLAIN]["只换跳盲奖励"][1]:.0%} 的局面最想做的事会变，说明它在第一家店就会照着奖励调整。</p>"""


def voted():
    """{哪一组: (单个, 投票)}，只留三批开局都打完的。"""
    got = {zh: vote.gather(who) for who, zh in (("start", START), ("plain", PLAIN), ("steep", STEEP))}
    return {zh: x for zh, x in got.items() if len(x[0]) == 3}


def votes():
    """三个策略一起投票，和单个比。没量过的不写。"""
    got = voted()
    if not got:
        return ""
    rows = [[f"{zh}，{what}", f"{x[:, 8].mean():.2f}", *(f"{v:.1%}" for v in x[:, :8].mean(0))] for zh, both in got.items() for what, x in zip(("单个", "三个投票"), both)]
    more = [[f"{zh}，投票减单个", r.gap(all_[:, 8] - one[:, 8]), points(all_[:, 7] - one[:, 7])] for zh, (one, all_) in got.items()]
    early, late = ([np.mean([100 * (all_ - one)[:, a].mean() for one, all_ in got.values()]) for a in part] for part in (range(3), range(4, 8)))
    gain = [(zh, 100 * (all_ - one)[:, :8].mean(0), COLOR[zh]) for zh, (one, all_) in got.items()]
    top, low = 2 * np.ceil(max(v.max() for _, v, _ in gain) / 2), min(-1, np.floor(min(v.min() for _, v, _ in gain)))
    say = lambda v, tip=False: (f"{v:+.1f}" if tip else f"{v:+.0f}" if v else "0").replace("-", "−")
    chart = lines(np.array(ANTES), gain, low, top, np.arange(0, top + 0.1, 2), ANTES, say, lambda v: f"{v:.0f}", "投票比单个多过几个百分点", mark=(0, "单个策略"), note="第几底注")
    each_ante = table(["百分点", *(f"第 {a} 底注" for a in ANTES)], [[zh, *(points(x) for x in (all_ - one)[:, :8].T)] for zh, (one, all_) in got.items()])
    return f"""<h2>三个策略一起投票</h2>
<p>三次训练互相独立，学偏的地方也不一样。把三个策略合起来用，每个局面各打一次分，取平均分最高的做法，不用再训练：</p>
{table(["", "平均过几个", *(f"第 {a} 底注" for a in ANTES)], rows)}
{table(["", "多过几个底注", "通关率多几个百分点"], more)}
{figure("越往后，投票多过的越多", "打过各个底注 Boss 的比例，投票减单个，百分点。", chart, each_ante, legend([(zh, c) for zh, _, c in gain]))}
<p>单个和投票打的是同一批开局，每次训练取 2,048 个，所以单个的数和上一节略有出入。起点那组用的是上次评估的开局，不能直接和另外两组比。过前 3 个底注的比例平均只差 {np.mean(early):+.1f} 个百分点，第 5 到第 8 底注差 {np.mean(late):+.1f} 个。代价是每一步要算三遍网络。</p>
{agreed()}
{between()}
{merged()}"""


def agreed():
    """同一个局面，几个策略最想做的事有多少一样，见 vote.agree。没量过的不写。"""
    file = vote.OUT / "agree-plain.json"
    if not file.exists():
        return ""
    got = json.loads(file.read_text())
    two_same = {side: [got[side][str(a)][2] for a in ANTES] for side in ("商店", "出牌")}
    shop, play = two_same["商店"], two_same["出牌"]
    return f"""<p>为什么有用：同一个局面，任意两个策略最想做的事一样的占几成（{PLAIN}那组，{sum(v[0] for x in got.values() for v in x.values()) / 1e4:.1f} 万个局面）：</p>
{table(["", *(f"第 {a} 底注" for a in ANTES)], [[side, *(f"{v:.0%}" for v in x)] for side, x in two_same.items()])}
<p>商店里从 {shop[0]:.0%} 降到 {shop[-1]:.0%}，越往后意见越不一致。走得到后期的局少，每次训练碰到的又不一样，学偏的地方就各不相同，投票能抵消一部分。出牌一直只有一半上下（{play[0]:.0%} 到 {play[-1]:.0%}），多半是很多选法差不多好，比如多弃哪张散牌。</p>"""


def between():
    """两组投票互相比。每组只有一个投票，误差只算得出牌局的运气。"""
    a, b = (np.concatenate([x[1] for x in vote.stages(who).values()] or [[]]) for who in ("plain", "steep"))
    if not len(a) or len(a) != len(b):
        return ""
    won, far = (b == 24).astype(float) - (a == 24), (b // 3).astype(float) - a // 3
    say = lambda x, k, form: "{:{f}}（±{:.{p}f}）".format(k * x.mean(), 1.96 * k * x.std() / len(x) ** 0.5, f="+" + form, p=form[1]).replace("-", "−")
    return f"<p>两组投票之间，{STEEP}比{PLAIN}通关 {say(won, 100, '.1f')} 个百分点，平均 {say(far, 1, '.2f')} 个底注。这里的误差只算了牌局的运气：每组只有三次训练合成的一个投票，换三次训练可能就反过来，所以还不能说哪条曲线更好。</p>"


def merged():
    """同一次训练的两个版本，参数取平均合成一个，和它俩比。没量过的不写。"""
    one, all_ = vote.gather("mix")
    if len(one) < 3:
        return ""
    far, won = all_[:, 8] - one[:, 8], all_[:, 7] - one[:, 7]
    say = "也更强，而且不多花计算" if above(far) or above(won) else "反而更弱" if below(far) else "没有投票那样的提高"
    rows = [[zh, f"{x[:, 8].mean():.2f}", *(f"{v:.1%}" for v in x[:, :8].mean(0))] for zh, x in (("合之前", one), ("合成一个", all_))]
    _, both = vote.gather("both")
    if len(both) == 3:
        rows.append(["三个合成的再投票", f"{both[:, 8].mean():.2f}", *(f"{v:.1%}" for v in both[:, :8].mean(0))])
        say += f"。三个合成的网络再一起投票（每次训练 2,048 局），通关率 {both[:, 7].mean():.1%}"
    return f"""<h3>另一种合起来的办法：两个网络合成一个</h3>
<p>每次训练的两个版本是从同一个起点练出来的，可以把参数逐项取平均，合成一个，大小和计算量都不变。打同一批开局，每次训练 {test.GAMES:,} 局，和合之前的两个的平均比：</p>
{table(["", "平均过几个", *(f"第 {a} 底注" for a in ANTES)], rows)}
<p>合成以后平均{verdict(far)}，通关率{sure(won)}，{say}。三次训练之间参数隔得太远，按道理不能这样合，没有试。</p>"""


# ---------------------------------------------------------------- 训练之前量的


def before():
    """不训练的四项测试，用的是起点那三个策略（训练记录第 37 条）。"""
    runs = confirm_plans.RUNS
    base = [confirm_plans.load(s, f"{confirm_plans.OLD}·{confirm_plans.NAMES[0]}") for s in runs]
    far, won = (lambda x: (x // 3).mean()), (lambda x: (x == 24).mean())
    cut, rand = ends.gather(), headstart.gather()
    gift = lambda n: np.array([far(x["gift"][n]) - far(b[: len(x["gift"][n])]) for x, b in zip(cut, base)])
    rows = [[f"开局从两端删 {n} 张", r.gap(gift(n)), f"{np.mean([won(x['gift'][n]) for x in cut]):.1%}"] for n in ends.CUTS]
    rows += [[f"开局随便删 {round(20 * s)} 张", r.gap(rand[3, s, False][0] - rand[3, 0, False][0]), ""] for s in headstart.SHARES]
    label = {"只换目标": "普通开局，倒吊人改成专删两端", "倒吊人优先": "再加上见到倒吊人尽量拿", "死神也优先": "再加上死神也尽量拿"}
    rows += [[label[a], r.gap(np.array([far(x[a]["stage"]) - far(b[: len(x[a]["stage"])]) for x, b in zip(cut, base)])), f"{np.mean([won(x[a]['stage']) for x in cut]):.1%}"] for a in ends.ARMS]
    plain = np.mean([won(b[: ends.GIFT]) for b in base]), np.mean([won(b[: ends.GAMES]) for b in base])
    real, thought = each.gather(), json.loads((test.OUT / "thought.json").read_text())
    worth = {(a, k): np.array([far(x[a, k]) - far(x[a, ""]) for x in real]) for a in each.STAGES for k in each.KINDS}
    guess = {(a, k): np.mean(thought["each"][f"{a}|{k}"]) - np.mean(thought["each"][f"{a}|"]) for a in each.STAGES for k in each.KINDS}
    corr = np.corrcoef([guess[c] for c in worth], [x.mean() for x in worth.values()])[0, 1]
    order = sorted(each.KINDS, key=lambda k: -worth[5, k].mean())
    top = np.ceil(max(x.mean() for x in worth.values()) * 2) / 2
    chart = bars([(k, max(worth[5, k].mean(), 0), "--s1", [(plus(worth[5, k].mean()), "真打多过几个"), (plus(guess[5, k]), "价值头估")]) for k in order], 1.0, lambda v: f"{v:.1f}", "第 5 底注白送 3 张", left=90, step=28, tick=[0, 0.5, 1.0])
    data = table(["白送 3 张", *(f"{'开局' if a == 1 else '第 5 底注'}，{w}" for a in each.STAGES for w in ("真打", "价值头估"))], [[k, *(y for a in each.STAGES for y in (r.gap(worth[a, k]), plus(guess[a, k])))] for k in order])
    pick = [pickle.loads((headstart.OUT / f"levels-{s}.pkl").read_bytes()) for s in runs]
    swap = lambda a, n: np.array([far(x[a, n, "Flush"]) - far(x[a, n, "Straight"]) for x in pick])
    said = lambda a, n: np.mean(thought["levels"][f"{a}|{n}|Flush"]) - np.mean(thought["levels"][f"{a}|{n}|Straight"])
    suit = [[f"第 {a} 底注，两种都 {levels.STAGES[a][0]} 级，{w}", *((r.gap(swap(a, n)) if w == "真打" else plus(said(a, n))) for n in levels.SHARES)] for a in levels.STAGES for w in ("真打", "价值头估")]
    shop = [pickle.loads((headstart.OUT / f"lastshop-{s}.pkl").read_bytes()) for s in runs]
    end, root = np.concatenate([x["stage"] for x in shop]) == 24, np.concatenate([x["root"] for x in shop])
    left = [[w, f"{end[:, i].mean():.1%}", "" if i == 0 else "{:+.1f} ±{:.1f} 个百分点".format(*spread((end[:, i].mean(1) - end[:, 0].mean(1)) * 100, root)).replace("-", "−")] for i, w in enumerate(lastshop.WAYS)]
    assert corr > 0.95 and top
    return f"""
<h2>训练之前先量了什么</h2>
<p>你问的几件事，先拿起点那三个策略各测了一遍，都没有训练。</p>
<h3>各种塔罗牌值多少，价值头知不知道</h3>
{figure("第 5 底注白送 3 张同一种，平均多过几个底注", "用在最合适的牌上：强化打出去的贴在 6 到 10 上，钢铁、黄金贴在两端，删掉、盖掉的也是两端的牌。小于 0 的画成 0。", chart, data)}
<p>到了中期，值钱的主要是死神（抄玻璃）、正义（玻璃）、倒吊人。{len(worth)} 个数里，价值头估的和真打的相关 {corr:.2f}，大小也对得上。改一张牌以后值多少，训练时当场就能记到那一步上，所以没有另外给“牌力涨了”的分。</p>
<h3>删两端、留中间</h3>
{t.tight(table(["做法", "多过几个底注", "通关"], rows))}
<p>原样开局的通关率：前三行那批是 {plain[0]:.1%}，后三行那批是 {plain[1]:.1%}。白送时从两端删最值钱。真实牌局里一局平均只见到 2.2 张倒吊人，尽量去拿也没有走得更远：缺的是机会，不是不知道它值钱。</p>
<h3>等级一样时，花色占几成才该升同花</h3>
{t.tight(table(["3 张星球牌给同花，比给顺子多过几个底注", *(f"最多的花色占 {n / 52:.0%}" for n in levels.SHARES)], suit))}
<p>要看牌组，分界在一半左右。升哪种是学出来的，代码里没有“跟着最高的升”。</p>
<h3>最后一家店该不该把钱花光</h3>
{table([f"从第 8 底注第一家店接着打，{len(end):,} 个局面各打 {end.shape[2]} 次", "通关", "比它自己打"], left)}
<p>存钱大体是对的，只差最后一家店没收手。</p>
"""


# ---------------------------------------------------------------- 做法


def setup(d):
    n = d.cfg["updates"]
    seen = {k: int(np.mean([sum(x[k]["rows"] for x in run) for run in d.rows[PLAIN]])) for k in ("play", "shop")}
    give = {name: 100 * worths(c, 8) for name, c in CURVE.items()}
    return f"""
<h2>实验怎么做的</h2>
<h3>两组训练，只差奖励</h3>
<p>三次独立训练各从上一阶段的一个最终策略出发，互不影响。每次训练有两个版本，只差打过每个底注的 Boss 给多少分，全过都是 100 分：</p>
{table(["", *(f"第 {a} 底注" for a in ANTES)], [[name, *(f"{v:.1f}" for v in x)] for name, x in give.items()])}
<h3>采样和样本量</h3>
<ul>
<li><b>不固定局面。</b>每次更新打完 480 局新的对局：400 局普通开局，80 局开局送改过的牌组，后一种让价值头见过各种牌组。上一阶段是约 130 局普通开局照常打，其余的指定了改造打法，或者送了牌组。</li>
<li><b>每次训练</b> {n} 次更新，约 {n * 480 / 1e4:.1f} 万局，{seen["play"] / 1e4:.0f} 万个出牌决定，{seen["shop"] / 1e4:.0f} 万个商店决定。</li>
<li><b>成绩</b>用训练里没出现过的开局量：每次训练 {d.games:,} 个，三个策略打同一批，一共 {d.games * 9:,} 局。评估规则写在训练结束之前。</li>
</ul>
<h3>动作</h3>
{table(["谁来定", "能做什么"], [
    ["出牌网络（17.6 万个参数）", "出牌、弃牌（手牌 8 张时有 218 种选法，12 张时 1,585 种）、战斗中用掉一张塔罗牌"],
    ["商店网络（12.6 万个参数）", "买单张、开包、从包里挑或都不要、刷新、买优惠券、卖塔罗牌、星球牌用掉还是卖掉、跳过盲注、重抽 Boss、离店"],
    ["往后看一步", "强化贴在哪张、改哪几张的花色、抄哪张、删哪两张：每种用法都先换成用完以后的样子，让出牌网络的价值头估一遍，挑涨得最多的"]], text=True)}
<p>两个网络一起练，都不冻结。这一阶段只多了一样输入：商店里看得到这个底注两次跳盲的奖励。它从 0 权重接进去，起点的打法一点不变。</p>
"""


def lessons(d):
    rows = [
        ["奖励曲线", "只改每个底注给多少分，别的都不变", f"后期给分更重，和现在的曲线比，通关率{sure(d.win(STEEP) - d.win(PLAIN))}"],
        ["样本给谁", "普通开局从每次更新约 130 局加到 400 局", f"和起点比，通关率{sure(d.win(PLAIN) - d.win(START))}"],
        ["几个策略合起来用（集成）", "三次独立训练的策略逐项平均，做平均分最高的", "多出来的部分，大致就是单个策略还没学准的部分" + "".join(f"。{zh}这组通关率多 {100 * (x[1] - x[0])[:, 7].mean():.1f} 个百分点" for zh, x in voted().items() if zh != START)],
        ["接着练时的学习率", "每个阶段都从全速 0.003 重新开始，再降到 0", "练稳的打法先被晃散，大半更新在补回来。下次从三分之一开始"],
        ["价值函数就是现成的打分尺", "想加中间奖励之前，先白送一样东西，看价值头的估价涨多少", "它已经知道的，再给分只是重复。半分钟就能查完"],
        ["机会和价值要分开量", "白送值多少，一局里又见得到几次", "从两端删 6 张值 0.85 个底注，可是一局只见到 2.2 张倒吊人"],
        ["成对比较", "两种曲线用同样的起点、同样的训练编号，评估打同一批开局", "差值里只剩下曲线的影响和牌局的运气"],
    ]
    return f"<h2>这次能学到什么</h2>{table(['概念', '这里怎么用', '看到了什么'], rows, text=True)}"


def ahead():
    """下一步的打算。都还没做，写明白要花多久、怎么算成。"""
    rows = [
        ["一、把投票教给一个网络", "每次训练的两个版本先合成一个，得到三个老师。学生自己打，老师在同样的局面投票，给出每种做法的把握和估价，学生往那边靠", "学生追不追得上投票，而且每步只算一遍网络"],
        ["同时回答参数够不够", "同样的老师、同样的做法，一个学生 30 万参数，一个加宽到 108 万", "两个学得一样好，就是够用；大的明显更好，才值得加大"],
        ["二、从学会的网络接着练", "三次独立训练，学习率降到三分之一，免得开头又把学会的冲掉。每次两条曲线各练一份，最后取平均合成一个", "通关率能不能超过投票"],
        ["三、四条单独练，再并进来", "先练一个只走四条的策略，再用第一步的办法，只在它估得更高的局面教", "通用策略在适合四条的局面会不会改走四条"],
    ]
    return f"""
<h2>下一步</h2>
<p>都还没开始，等你决定。教投票的程序写好了，按正式规模试跑过 4 次更新，两种大小都能跑，一次约 1 分钟。</p>
{table(["做什么", "怎么做", "看什么"], rows, text=True)}
<p>第一步约 40 分钟，第二步约 3 个半小时，都含评估。</p>"""


def commands():
    return f"""
<h2>自己动手</h2>
<p>在 <code>~/balatro-rl-worktrees/exp-ante-one</code> 里用 <code>.venv/bin/python</code> 跑。</p>
<pre><code># 正式训练，两个一起跑时约 52 分钟。另一组把 --tag plain --curve line2 换成 --tag steep --curve exp1.5
python -m training.joint --start T8-T891-s101-plans --seed 111 --tag plain --curve line2 \\
  --updates 66 --check 1000 --save 11 --brief 1 --dev pilot --games 400 --gift 80 --recipe 3 --practice 0 \\
  --tarot 1 --standard 1 --spectral 1 --voucher 1 --skip 1 --plans 1 --bonus 0 \\
  --goal 8 --lam 0.9 --warm 4 --ramp 5 --flow 1024 --crew 6

# 没用过的开局上的成绩，和这份报告
python -m training.studies.confirm_curve 111 112 113
python -m training.reporting.report_curve

# 三个策略一起投票，两个网络合成一个。不写参数就只看结果
python -m training.vote play plain 111 112 113 --games 2048
python -m training.vote play mix 111 112 113
python -m training.vote

# 不训练的小测试，先看结果用 tell，重打用 walk 101 102 103（一次训练 2 到 6 分钟）
python -m training.studies.each tell        # 每种塔罗牌值几个底注，价值头估得准不准
python -m training.studies.ends tell        # 从两端删牌
python -m training.studies.levels tell      # 花色占几成时该升同花
python -m training.studies.lastshop tell    # 最后一家店该不该花光</code></pre>
{table(["参数", "是什么", "改了能看到什么"], [
    ["--curve exp1.5", "每个底注的分是前一个的几倍", "写 exp2 更偏后期，写 last 只有通关才给分；看通关率涨不涨、前几个底注掉不掉"],
    ["--games 400 --gift 80", "每次更新的普通开局、送牌组的开局各几局", "--gift 0，看价值头对改过的牌组还估不估得准（python -m training.studies.each guess）"],
    ["--updates 66", "练几次更新，两个一起跑时一次约 47 秒", "先用 20 看趋势，约 16 分钟"],
    ["--lr 0.003 --shop_lr 0.003", "出牌、商店网络的学习率", "各减一半，看开头掉得少不少，最后更高还是更低"]], text=True)}
"""


def body(d):
    text = "".join((scores(d), votes(), learning(d), t.fights(d, d.names), t.finals(d, d.names), t.bosses(d, d.names), losses(d), homes(d), shops(d), before(), setup(d), lessons(d), ahead(), commands()))
    names = re.findall(r"<h2>(.*?)</h2>", text)
    for i, name in enumerate(names):
        text = text.replace(f"<h2>{name}</h2>", f'<h2 id="s{i}">{name}</h2>', 1)
    contents = "".join(f'<li><a href="#s{i}">{name}</a></li>' for i, name in enumerate(names))
    return f"""<h1>{TITLE}</h1>
<p class="sub">2026-12-27。目标是第八底注，没有小丑牌。“过第几底注”指打过那个底注的 Boss，比例的分母是全部开局。“平均过几个底注”是把过各底注的比例加起来。括号里和横线都是 95% 区间。</p>
{summary(d)}
<h3>目录</h3>
<ol class="toc">{contents}</ol>
{text}"""


def think():
    """价值头对白送的牌、升哪种牌型怎么估：{"each": {"底注|送什么": [每次训练]}, "levels": {"底注|几张|升哪种": [每次训练]}}。"""
    got = {name: {"|".join(map(str, c)): x.tolist() for c, x in m.guess().items()} for name, m in (("each", each), ("levels", levels))}
    test.OUT.mkdir(exist_ok=True)
    (test.OUT / "thought.json").write_text(json.dumps(got, ensure_ascii=False))


def main():
    if sys.argv[1:] == ["think"]:
        return think()
    text = page(TITLE, body(Data()))
    print(f"写好 {reports.save('curve', text)}（{len(text) / 1e3:.0f} KB）")


if __name__ == "__main__":
    main()
