"""第 14 份报告：第一版总结，通关率从哪来。一个网页文件：python -m training.reporting.report_version

只读存好的结果，几秒写完。数怎么来的见 studies/attribution.py（归因）和 rounds.py（一轮一轮的考试成绩）。
"""

from .. import rounds
from ..studies import attribution as got
from ..studies.study import boss_name
from . import reports
from .charts import bars, columns, dots, figure, fold, legend, page, stack, table
from .report_schools import minus, pct

TITLE = "第一版总结，通关率从哪来"
NOW = "mean0"  # 归因量的是哪个版本
COLOR = {"牌型等级": "--s1", "玻璃牌": "--s2", "钢铁牌": "--s3", "别的强化": "--s4", "闪箔、镭射、多彩": "--s5", "红封": "--s7"}
ORDER = [*COLOR]
LEVEL_COLOR = {"天体包": "--s1", "货架上的星球牌": "--s2", "蓝封": "--s3", "女祭司、愚者": "--s4", "跳过盲注的标签": "--s5"}
say = lambda v, k=1: f"{minus(f'{v[0]:+.{k}f}')} ±{v[1]:.{k}f}"
fan = lambda v: f"{v:.1f} 番"
pieces = lambda names: [(n, f"var({c})", "var(--ink)" if c in ("--s4", "--s5") else "#fff") for n, c in names.items()]


def hand_part():
    """一手牌的分是怎么乘出来的。"""
    cases = [("第 2 底注，过了", 2, True), ("第 5 底注，过了", 5, True), ("第 8 底注，过了", 8, True), ("第 8 底注，没过", 8, False)]
    some = [(zh, got.factors(NOW, a, w)) for zh, a, w in cases]
    top = max(x["all"] for _, x in some)
    rows = [(zh, [max(x["times"][k], 0) for k in ORDER], [(f"{x['n']:,} 场", ""), (f"{x['low']:,.0f} → {x['high']:,.0f}", "分"), (f"{x['level']:.1f}", "级")]) for zh, x in some]
    data = [[zh, f"{x['n']:,}", f"{x['level']:.1f}", f"{x['low']:,.0f}", f"{x['high']:,.0f}", *(f"{x['times'][k]:.2f}" for k in ORDER)] for zh, x in some]
    x = some[2][1]
    kinds = "，".join(f"{dict(Straight='顺子', Flush='同花').get(k, k)} {v:.0%}" for k, v in [*x["kinds"].items()][:2])
    source = [(zh, [max(v["from"][k], 0) for k in LEVEL_COLOR], []) for zh, v in some]
    most = max(sum(r[1]) for r in source)
    deck = x["cards"]
    made = "".join(f"<li><b>{zh} {deck[m][0]:.1f} 张。</b>" + "，".join(f"{k} {v:.1f}" for k, v in deck[m][1].items() if v >= 0.05) + "。</li>" for m, zh in (("m_glass", "玻璃牌"), ("m_steel", "钢铁牌"), ("Blue", "带蓝封的牌")))
    return f"""
<h2 id="hand">一手牌的分，是怎么乘出来的</h2>
<p>我把 {len(rounds.stage(NOW)):,} 局逐步重放，找出每个 Boss 得分最高的那一手，一样一样拿掉，看分少多少。翻一番就是乘 2，番数可以相加，所以能分出各占多少。第 8 底注过关的那一手，{kinds}。</p>
{figure("最高一手比裸牌翻几番", "裸牌是同样几张牌、1 级、没有任何强化。条越长，分越高。", stack(rows, pieces(COLOR), "Boss 最高一手的分由哪几样东西乘出来", left=150, top=top, fmt=lambda v: f"{v:.1f}", total=fan), table(["Boss", "几场", "等级", "裸牌几分", "最后几分", *ORDER], data), legend([(n, c) for n, c in COLOR.items()]))}
<ul>
<li><b>等级占 {x['times']['牌型等级'] / x['all']:.0%}。</b>升一级同时加筹码和倍率，两样相乘，所以分大约按等级的平方涨。它在每个底注都占七成以上。</li>
<li><b>玻璃牌占 {x['times']['玻璃牌'] / x['all']:.0%}，到后期才起作用。</b>打出一张就翻一番；第 2 底注只占 {some[0][1]['times']['玻璃牌'] / some[0][1]['all']:.0%}。</li>
<li><b>钢铁牌占 {x['times']['钢铁牌'] / x['all']:.0%}。</b>每张留在手里乘 1.5，但没过的那些局里它一样多，不是输赢的分界。</li>
</ul>
{figure("主力牌型的等级是从哪来的", "同样这几堆局，升的级数各来自哪里。", stack(source, pieces(LEVEL_COLOR), "主力牌型的等级从哪几处升上来", left=150, top=most, fmt=lambda v: f"{v:.1f}", total=lambda v: f"{v:.1f} 级"), table(["Boss", *LEVEL_COLOR], [[zh, *(f"{v:.2f}" for v in r)] for zh, r, _ in source]), legend([(n, c) for n, c in LEVEL_COLOR.items()]))}
<p>过关的牌组平均 {x['size']:.0f} 张，几种关键牌的来源（平均每局做过几张，玻璃会碎，所以加起来比剩下的多）：</p>
<ul>{made}</ul>
"""


def door_part():
    """赢的和输的差在哪。"""
    piles, apart = got.doors(NOW), got.gaps(NOW)
    rows, data = [], []
    for (what, some), color in zip(piles.items(), ("--s1", "--s2", "--s3")):
        for zh, n, (p, e) in some:
            name = f"{dict(zip(piles, ('等级', '玻璃牌', '钢铁牌')))[what]}：{zh}"
            rows.append((name, [(100 * p, color, False)], (100 * (p - e), 100 * min(p + e, 1), color), [(f"{p:.0%} ±{100 * e:.0f}", "过了"), (f"{n:,}", "局")]))
            data.append([name, f"{n:,}", f"{p:.0%} ±{100 * e:.0f}"])
    ends = apart[-1]
    part = lambda d, k: d[k] / sum(d.values())
    table_rows = [[f"第 {a} 底注", f"{w:,}", f"{l:,}", f"{x:.1f}", f"{y:.1f}", f"{sum(d.values()):.1f}", f"{d['牌型等级']:.1f}", f"{d['玻璃牌']:.1f}", f"{d['钢铁牌']:.1f}".replace("-0.0", "0.0")] for a, w, l, x, y, d in apart]
    low, high = min(part(d, "牌型等级") for *_, d in apart), max(part(d, "牌型等级") for *_, d in apart)
    first, last = piles["主力牌型的等级"][0], piles["主力牌型的等级"][-1]
    glass = [got.factors(NOW, 8, w)["cards"]["m_glass"][0] for w in (True, False)]
    return f"""
<h2 id="door">赢的和输的，差在哪</h2>
{figure("走到第 8 底注 Boss 面前的局，过了几成", "按到这时为止的等级和牌组分堆。横线是 95% 误差。", dots(rows, 0, 100, (0, 25, 50, 75, 100), lambda v: f"{v:.0f}%", "第八底注 Boss 的通过率，按等级、玻璃牌、钢铁牌分", left=210, step=30), table(["", "几局", "过了"], data))}
<ul>
<li><b>等级是分界。</b>{first[0]}只过 {first[2][0]:.0%}，{last[0]}过 {last[2][0]:.0%}。</li>
<li><b>从第 2 到第 8 底注都一样。</b>过了的和没过的，最高一手的差距有 {low:.0%} 到 {high:.0%} 来自等级。第 8 底注是 {ends[3]:.0f} 级对 {ends[4]:.0f} 级。</li>
<li><b>玻璃牌越多越好，钢铁牌多少都一样。</b>第 8 底注赢的局，牌组里平均 {glass[0]:.1f} 张玻璃牌，输的 {glass[1]:.1f} 张，只差半张；可是在最高的那一手里，赢的多翻 {ends[5]['玻璃牌']:.1f} 番。</li>
</ul>
{fold("每个底注的数", table(["", "过了", "没过", "过了的等级", "没过的等级", "最高一手差几番", "其中等级", "玻璃牌", "钢铁牌"], table_rows))}
"""


def miss_part():
    """没过的 Boss 战，两种输法。"""
    x = got.misses(NOW)
    lost, share = x["all"]
    straight, flush = x["mains"]["Straight"], x["mains"]["Flush"]
    chart = columns([f"第 {a} 底注" for a, _, _ in x["antes"]], [("没过的", [100 * l for _, l, _ in x["antes"]], "--s2"), ("过了的", [100 * w for _, _, w in x["antes"]], "--s0")], 60, (0, 20, 40, 60), lambda v: f"{v:.0f}", "没凑出主力牌型的 Boss 战占几成", unit="%", height=260)
    kinds = "，".join(f"{dict([('High Card', '高牌'), ('Pair', '对子'), ('Straight', '顺子'), ('Flush', '同花')]).get(k, k)} {v:.0%}" for k, v in x["kinds"].items())
    big = [b for b in x["bosses"] if b[1] >= 60]
    hard = sorted(big, key=lambda b: -b[3])[:4]
    weak = [b for b in big if b[4] < 0.87]
    rows = [[boss_name(b), f"{l:,}", f"{n:,}", pct(m), pct(y), pct(z)] for b, l, n, m, y, z in big]
    return f"""
<h2 id="miss">输的 Boss 战，四成是没凑出主力牌型</h2>
<p>第 3 到第 8 底注一共输了 {lost:,} 场 Boss。其中 {share:.0%}，整场最高的一手都不是主力牌型（升级最多的那种），打出来最多的是{kinds}。<b>凑出主力牌型时过 {x['met'][0]:.0%}，没凑出时只过 {x['met'][1]:.0%}。</b></p>
{figure("最高一手不是主力牌型的，占几成", "同一个底注，没过的 Boss 战和过了的比。", chart, table(["", "没过的", "过了的"], [[f"第 {a} 底注", pct(l), pct(w)] for a, l, w in x["antes"]]), legend([("没过的", "--s2"), ("过了的", "--s0")]))}
<ul>
<li><b>{"、".join(boss_name(b[0]) for b in hard)}：</b>输的多半是这种，占 {min(b[3] for b in hard):.0%} 到 {max(b[3] for b in hard):.0%}。凑出来就能过 {min(b[4] for b in hard):.0%} 以上。</li>
<li><b>{"、".join(boss_name(b[0]) for b in weak)}：</b>凑出来了也只过 {min(b[4] for b in weak):.0%} 到 {max(b[4] for b in weak):.0%}，要的是更高的分，也就是更高的等级和玻璃牌。</li>
<li><b>同花比顺子难凑。</b>主力是同花的 {flush[0]:,} 场，{flush[1]:.0%} 没凑出来；顺子只有 {straight[1]:.0%}。凑出来以后两种差不多，过 {flush[2]:.0%} 和 {straight[2]:.0%}。同花要靠改花色：牌组里最多的一种花色不到三成时，{x['suits'][0][2]:.0%} 凑不出来，过半以后只有 {x['suits'][-1][2]:.0%}。可是走同花的局到了第 5 底注，平均还只占 {x['suit']:.0%}。</li>
<li><b>不是舍不得弃牌。</b>没凑出又输掉的，{x['spare']:.0%} 弃牌已经用完。弃的是不是该弃的，还没有量。</li>
<li><b>还能涨多少：</b>没凑出来的要是有一半能凑出来，按现在的通过率粗算，通关率是 {pct(x['half'][0])} → {pct(x['half'][1])}。</li>
</ul>
{fold("每种 Boss 的数（没过 60 场以上的）", table(["Boss", "没过几场", "一共几场", "没过的里，没凑出主力", "凑出时过了", "没凑出时过了"], rows))}
"""


def without_part():
    rows = got.taken(NOW)
    if not rows:
        return '<h2 id="without">拿走一样，通关率掉多少</h2><p>（还在跑）</p>'
    base = (rounds.stage(NOW)[: got.GAMES] == 24).mean()
    low = min(100 * -1 * 0 + r[2][0] - r[2][1] for r in rows)
    ticks = [*range(int(low // 5) * 5, 6, 5)]
    marks = [(k, [(a[0], "--s1" if a[0] + a[1] < 0 else "--s0", False)], (a[0] - a[1], a[0] + a[1], "--s1" if a[0] + a[1] < 0 else "--s0"), [(f"{p:.1%}", "通关"), (say(a), "个百分点"), (say(b, 2), "个底注")]) for k, p, a, b in rows]
    return f"""
<h2 id="without">拿走一样，通关率掉多少</h2>
<p>{WITHOUT_SAYS(rows, base)}</p>
{figure("少了这一样，通关变了几个百分点", f"同样 {got.GAMES:,} 个开局，照常打通关 {pct(base, 1)}。每次只在商店里拿走一样，别的不动，也不重新训练。横线是 95% 误差，灰的是误差里含零。", dots(marks, ticks[0], 5, ticks, lambda v: minus(f"{v:+d}") if v else "0", "每次拿走一样东西，通关率变化多少个百分点", left=250, step=32, mark=(0, "照常打")), table(["拿走什么", "通关", "通关变了，百分点", "多过几个底注"], [[k, pct(p, 1), say(a), say(b, 2)] for k, p, a, b in rows]))}
"""


def WITHOUT_SAYS(rows, base):
    return ""


def climb_part():
    rows = got.climbed(NOW)
    if len(rows) < 3:
        return '<h2 id="climb">一路上哪一步涨得最多</h2><p>（还在跑）</p>'
    chart = bars([(w, p, "--s1", [(f"{p:.1%}", "通关"), (f"{m:.2f}", "平均过几个底注")]) for w, _, p, m, _, _ in rows], 0.32, lambda v: f"{v:.0%}" if v in (0, 0.1, 0.2, 0.3) else f"{v:.1%}", "每个阶段练完的通关率", left=330, tick=(0, 0.1, 0.2, 0.3))
    data = [[w, str(k), pct(p, 1), f"{m:.2f}", d and say(d, 2) or "", q and say(q) or ""] for w, k, p, m, d, q in rows]
    return f"""
<h2 id="climb">一路上哪一步涨得最多</h2>
{figure("每个阶段练完，通关率到了多少", f"全部重打同样的 {got.GAMES:,} 个开局，所以能直接比。一个阶段练过几次的，几次平分这些开局。", chart, table(["阶段", "几次训练", "通关", "平均过几个底注", "比上一阶段多过", "通关多几个百分点"], data))}
{CLIMB_SAYS(rows)}
"""


def CLIMB_SAYS(rows):
    return ""


def swap_part():
    x = got.swapped(NOW)
    if not x:
        return ""
    return f"""
<h3>出牌和商店，各占多少</h3>
<p>{SWAP_SAYS(x)}</p>
{table(["通关（平均过几个底注）", "旧商店", "新商店"], [[f"{a}出牌", *(f"{pct(x[a, b][0], 1)}（{x[a, b][1]:.2f}）" for b in ("旧", "新"))] for a in ("旧", "新")])}
"""


def SWAP_SAYS(x):
    return ""


def body():
    return hand_part() + door_part() + miss_part() + without_part() + climb_part() + swap_part()


def main():
    print("写好", reports.save("version", page(TITLE, f"<h1>{TITLE}</h1>\n{body()}")))


if __name__ == "__main__":
    main()
