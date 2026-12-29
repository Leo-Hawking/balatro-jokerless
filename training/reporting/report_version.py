"""第 14 份报告：第一版总结，通关率从哪来。一个网页文件：python -m training.reporting.report_version

只读存好的结果，几秒写完。数怎么来的见 studies/attribution.py（归因）和 rounds.py（一轮一轮的考试成绩）。
"""

import re
from pathlib import Path

import numpy as np

from .. import rounds
from ..studies import attribution as got
from ..studies import habits, nextstep, odds
from ..studies.study import boss_name
from . import reports
from .charts import bars, columns, dots, figure, fold, legend, page, stack, table
from .report_schools import minus, pct

TITLE = "第一版总结，通关率从哪来"
NOW = "r1-new"  # 归因量的是哪个版本
COLOR = {"牌型等级": "--s1", "玻璃牌": "--s2", "钢铁牌": "--s3", "别的强化": "--s4", "闪箔、镭射、多彩": "--s5", "红封": "--s7"}
ORDER = [*COLOR]
CASH_COLOR = {"隐者": "--s2", "打过盲注": "--s1", "利息": "--s3", "剩下的出牌次数": "--s4", "标签": "--s5", "别的": "--s7"}
LEVEL_COLOR = {"天体包": "--s1", "货架上的星球牌": "--s2", "蓝封": "--s3", "女祭司、愚者": "--s4", "跳过盲注的标签": "--s5"}
say = lambda v, k=1: f"{minus(f'{v[0]:+.{k}f}')} ±{v[1]:.{k}f}"
more = lambda v, k=1: f"{v[0]:.{k}f} ±{v[1]:.{k}f}"  # 前面已经写了“多”，不再带加号
part = lambda v: f"{v:.0%}".replace("-0%", "0%")
go = lambda key, words="细看": f'<a href="#{key}">{words}</a>'
fan = lambda v: f"{v:.1f} 番"
wide = lambda won: 196 * (won.mean() * (1 - won.mean()) / len(won)) ** 0.5  # 一个通关率自己的误差，百分点
pieces = lambda names: [(n, f"var({c})", "var(--ink)" if c in ("--s4", "--s5") else "#fff") for n, c in names.items()]


def look_part():
    """开头：你问的，各用一两句回答。"""
    x, rows, wins = got.factors(NOW), got.lifted(NOW), [r[2] for r in got.climbed(NOW)]
    share, lost, gone = rows[0][2], got.misses(NOW), got.taken(NOW)
    best = sorted(share, key=lambda k: -share[k][0])
    final = rounds.stage(NOW, rounds.path(NOW, True).exists()) == 24
    return f"""
<p><b>第一版通关 {pct(final.mean(), 1)}</b>（{len(final):,} 个没用过的开局，误差 ±{wide(final):.1f}）。你问：胜率提到现在，贡献最大的逻辑是什么。</p>
<p><b>现在的打法是一条链：</b>隐者和利息挣钱，花在刷新货架和开包上；星球牌把一种牌型（{x["kinds"]["Straight"]:.0%} 是顺子）升到 {x["level"]:.0f} 级；最后一手再靠玻璃牌、钢铁牌翻上去。哪一环贡献最大，要看怎么问，三种问法答案不一样：</p>
<ul>
<li><b>现在靠什么赢：主力牌型的等级。</b>打过第 8 底注 Boss 的那一手，得分的 {x['times']['牌型等级'] / x['all']:.0%} 来自等级，{x['times']['玻璃牌'] / x['all']:.0%} 来自玻璃牌，{x['times']['钢铁牌'] / x['all']:.0%} 来自钢铁牌。{go("hand")}</li>
<li><b>一路上靠什么涨：玻璃牌和钢铁牌。</b>升级，第一个完整打八个底注的版本就会了，那时只通关 {pct(wins[1], 1)}。从那时到现在，Boss 过关率多出来的部分，{part(share[best[0]][0])} 来自玻璃牌和钢铁牌，{part(share['手牌、出牌、弃牌更多'][0])} 来自加手牌、出牌、弃牌的优惠券，{part(share[got.BETTER][0])} 是同样的牌打得更好，等级只占 {part(share['等级'][0])}。{go("lift")}</li>
{f"<li><b>拿走哪样最伤：</b>{WITHOUT_SHORT(gone)}{go('without')}</li>" if gone else ""}
</ul>
<p>训练是怎么练上来的，还剩哪里：</p>
<ul>
<li><b>最管用的两招：</b>放开更多能做的事、开头先示范给它看，{pct(wins[1], 1)} → {pct(wins[3], 1)}；把几次训练合成一个、再接着练，{pct(wins[4], 1)} → {pct(wins[7], 1)}。{go("climb")}</li>
{TRAIN_SHORT()}
<li><b>还输在哪：</b>第 3 底注以后没过的 Boss 战，{lost['all'][1]:.0%} 是整场都没凑出主力牌型。凑出来的过 {lost['met'][0]:.0%}，没凑出的只过 {lost['met'][1]:.0%}。{go("miss")}</li>
{EARLY_SHORT()}
</ul>
"""


def EARLY_SHORT():
    some, _ = got.early(NOW)
    if not some:
        return ""
    gift = "".join(f"同样的开局，只多给 {d} 元，通关 {pct((got.usual(NOW)[1] == 24).mean(), 1)} → {pct(q, 1)}。" for d, q, *_ in got.gifted(NOW)[:1])
    return f"<li><b>最早的分水岭是钱：</b>{gift}打过第 2 底注时最穷的五分之一，后来通关 {pct(some[0][4])}，最富的五分之一 {pct(some[-1][4])}。{"省着花也不行，几种省法都更差。" if got.thrifty(NOW) else ""}{go('early')}</li>"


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
    deck, seen = x["cards"], got.offers(NOW)
    made = "".join(f"<li><b>{zh} {deck[m][0]:.1f} 张。</b>" + "，".join(f"{k} {v:.1f}" for k, v in deck[m][1].items() if v >= 0.05) + "。</li>" for m, zh in (("m_glass", "玻璃牌"), ("m_steel", "钢铁牌"), ("Blue", "带蓝封的牌")))
    return f"""
<h2 id="hand">一手牌的分，是怎么乘出来的</h2>
<p>我把 {len(rounds.stage(NOW)):,} 局逐步重放，找出每个 Boss 得分最高的那一手，一样一样拿掉，看分少多少。翻一番就是乘 2，番数可以相加，所以能分出各占多少。第 8 底注过关的那一手，{kinds}。</p>
{figure("最高一手比裸牌翻几番", "裸牌是同样几张牌、1 级、没有任何强化。条越长，分越高。", stack(rows, pieces(COLOR), "Boss 最高一手的分由哪几样东西乘出来", left=150, top=top, fmt=lambda v: f"{v:.1f}", total=fan), table(["Boss", "几场", "等级", "裸牌几分", "最后几分", *ORDER], data), legend([(n, c) for n, c in COLOR.items()]))}
<ul>
<li><b>等级占 {x['times']['牌型等级'] / x['all']:.0%}。</b>升一级同时加筹码和倍率，两样相乘，所以分大约按等级的平方涨。第 2、5、8 底注都是它占得最多，{min(v['times']['牌型等级'] / v['all'] for _, v in some[:3]):.0%} 到 {max(v['times']['牌型等级'] / v['all'] for _, v in some[:3]):.0%}。</li>
<li><b>玻璃牌占 {x['times']['玻璃牌'] / x['all']:.0%}，到后期才起作用。</b>打出一张就翻一番；第 2 底注只占 {some[0][1]['times']['玻璃牌'] / some[0][1]['all']:.0%}。</li>
<li><b>钢铁牌占 {x['times']['钢铁牌'] / x['all']:.0%}。</b>每张留在手里乘 1.5。</li>
</ul>
{figure("主力牌型的等级是从哪来的", "同样这几堆局，升的级数各来自哪里。", stack(source, pieces(LEVEL_COLOR), "主力牌型的等级从哪几处升上来", left=150, top=most, fmt=lambda v: f"{v:.1f}", total=lambda v: f"{v:.1f} 级"), table(["Boss", *LEVEL_COLOR], [[zh, *(f"{v:.2f}" for v in r)] for zh, r, _ in source]), legend([(n, c) for n, c in LEVEL_COLOR.items()]))}
<p>除了主力牌型，别的牌型也升了 {sum(x['others'].values()):.0f} 级，占全部的 {sum(x['others'].values()) / (sum(x['others'].values()) + sum(x['from'].values())):.0%}，用不上。其中 {x['others']['天体包']:.1f} 级来自天体包：主力升到 5 级以后，拆开的包里只有 {seen['包里有主力']:.0%} 有主力的星球牌，有的时候它 {seen['拿了主力']:.0%} 会拿，没有就只好拿别的。</p>
<p>过关的牌组平均 {x['size']:.0f} 张，几种关键牌的来源（平均每局做过几张，玻璃会碎，所以加起来比剩下的多）：</p>
<ul>{made}</ul>
"""


def lift_part():
    """一路上过关率涨的部分来自哪里。"""
    rows = got.lifted(NOW)
    if not rows:
        return ""
    (_, _, share, passed), steps = rows[0], rows[1:]
    old, gift, mean, new = (got.homes(f, 5) for f in ("ladder-1", "ladder-2", "mean0", NOW))
    first, last, seen = got.homes("ladder-1", 8), got.homes(NOW, 8), got.offers(NOW)["优惠券"]
    buys = [seen[v][1][1] for v in ("v_paint_brush", "v_grabber", "v_wasteful")]
    wins = [x[2] for x in got.climbed(NOW)]
    level = got.alike(NOW)
    order = sorted(share, key=lambda k: -share[k][0])
    chart = bars([(k, share[k][0], "--s1", [(f"{part(share[k][0])} ±{100 * share[k][1]:.0f}", "占涨幅")]) for k in order], 0.5, part, "过关率涨的部分来自哪里", left=210, tick=(0, 0.1, 0.2, 0.3, 0.4))
    heads = ["", f"整条路：{pct(wins[1], 1)} → {pct(wins[-1], 1)}", f"送牌组、示范、开包：{pct(wins[1], 1)} → {pct(wins[2], 1)}", f"优惠券、跳过盲注：{pct(wins[2], 1)} → {pct(wins[3], 1)}", f"几次训练合起来：{pct(wins[4], 1)} → {pct(wins[7], 1)}"]
    data = [[k, *(minus(f"{part(x[2][k][0])} ±{100 * x[2][k][1]:.0f}") for x in rows)] for k in order]
    return f"""
<h2 id="lift">从 {pct(wins[1], 1)} 到 {pct(wins[-1], 1)}，涨的是什么</h2>
<p>第一个完整打八个底注的版本，在同样这批开局上只通关 {pct(wins[1], 1)}。从那时到现在，第 8 底注的 Boss 过关率从 {passed[-1][0]:.0%} 涨到 {passed[-1][1]:.0%}，第 5 底注从 {passed[2][0]:.0%} 涨到 {passed[2][1]:.0%}。我把各阶段的 Boss 战放在一起，算出每样家底对过关有多大用处，再看每样多了多少。</p>
{figure("Boss 过关率涨的部分，各来自哪里", "第 3 到第 8 底注平均。每一列、每一根条都是占几成，加起来是十成。", chart, table(heads, data))}
<ul>
<li><b>玻璃牌和钢铁牌占 {share['玻璃牌、钢铁牌'][0]:.0%}，最多。</b>走到第 5 底注的 Boss 面前，原来有 {old['n_m_glass']:.1f} 张玻璃牌、{old['n_m_steel']:.1f} 张钢铁牌。开局送改过的牌组、示范死神抄牌、开放标准包和幻灵包，这一步涨到 {gift['n_m_glass']:.1f} 和 {gift['n_m_steel']:.1f} 张。{f"这次加上拆包时用手里的牌，玻璃牌又从 {mean['n_m_glass']:.1f} 张涨到 {new['n_m_glass']:.1f} 张。" if new['n_m_glass'] - mean['n_m_glass'] > 0.2 else ""}</li>
<li><b>优惠券占 {share['手牌、出牌、弃牌更多'][0]:.0%}。</b>走到第 8 底注时，手牌上限平均 {last['room']:.1f} 张，出牌 {last['tries']:.1f} 次，弃牌 {last['tosses']:.1f} 次；没有优惠券的时候固定是 {first['room']:.0f}、{first['tries']:.0f}、{first['tosses']:.0f}。这条路快走满了：第 3 底注以后，加手牌、出牌、弃牌的券，买得起就有 {min(buys):.0%} 到 {max(buys):.0%} 会买。</li>
<li><b>家底一样、打得更好，占 {share[got.BETTER][0]:.0%}。</b>主要来自把几次训练合起来：投票教给一个网络、接着练、取平均。</li>
<li><b>等级只占 {share['等级'][0]:.0%}。</b>得分的大头是它（见下一节），但第一个完整的版本就会升级了：第 5 底注 {old['most']:.1f} 级，现在 {new['most']:.1f} 级。等级一样时也更能过关：同样 18 到 21 级，第 8 底注的 Boss 以前过 {level[0][2]:.0%}，现在过 {level[-1][2]:.0%}。</li>
</ul>
"""


def door_part():
    """赢的和输的差在哪。"""
    piles, apart, more = got.doors(NOW), got.gaps(NOW), got.one_more(NOW)
    rows, data = [], []
    for (what, some), color in zip([*piles.items()][:2], ("--s1", "--s2")):
        for zh, n, (p, e) in some:
            name = f"{dict(zip(piles, ('等级', '玻璃牌')))[what]}：{zh}"
            rows.append((name, [(100 * p, color, False)], (100 * (p - e), 100 * min(p + e, 1), color), [(f"{p:.0%} ±{100 * e:.0f}", "过了"), (f"{n:,}", "局")]))
            data.append([name, f"{n:,}", f"{p:.0%} ±{100 * e:.0f}"])
    ends = apart[-1]
    part = lambda d, k: d[k] / sum(d.values())
    table_rows = [[f"第 {a} 底注", f"{w:,}", f"{l:,}", f"{x:.1f}", f"{y:.1f}", f"{sum(d.values()):.1f}", f"{d['牌型等级']:.1f}", f"{d['玻璃牌']:.1f}", f"{d['钢铁牌']:.1f}".replace("-0.0", "0.0")] for a, w, l, x, y, d in apart]
    low, high = min(part(d, "牌型等级") for *_, d in apart), max(part(d, "牌型等级") for *_, d in apart)
    first, last = piles["主力牌型的等级"][0], piles["主力牌型的等级"][-1]
    order = sorted(more, key=lambda k: -more[k][0])
    top = max(v + e for v, e in more.values())
    marks = [(k, [(more[k][0], "--s1", False)], (more[k][0] - more[k][1], more[k][0] + more[k][1], "--s1"), [(say(more[k]), "个百分点")]) for k in order]
    levels = lambda k: more[k][0] / more["升 1 级"][0]
    passed = got.lifted(NOW)[0][3][-1][1] if got.lifted(NOW) else 0
    return f"""
<h2 id="door">赢的和输的，差在哪</h2>
{figure("走到第 8 底注 Boss 面前的局，过了几成", "按到这时为止的等级和牌组里的玻璃牌分堆。横线是 95% 误差。", dots(rows, 0, 100, (0, 25, 50, 75, 100), lambda v: f"{v:.0f}%", "第八底注 Boss 的通过率，按等级、玻璃牌分", left=210, step=30), table(["", "几局", "过了"], data))}
<ul>
<li><b>等级是分界。</b>{first[0]}只过 {first[2][0]:.0%}，{last[0]}过 {last[2][0]:.0%}。</li>
<li><b>从第 2 到第 8 底注都一样。</b>过了的和没过的，最高一手的差距有 {low:.0%} 到 {high:.0%} 来自等级。第 8 底注是 {ends[3]:.0f} 级对 {ends[4]:.0f} 级。</li>
</ul>
{figure("别的都一样，再多一样东西，第 8 底注的 Boss 多过几个百分点", f"现在平均过 {passed:.0%}。横线是 95% 误差。", dots(marks, 0, -(-top // 2) * 2, range(0, int(-(-top // 2) * 2) + 1, 2), lambda v: f"{v:.0f}", "多一样东西，第八底注 Boss 过关率多几个百分点", left=210, step=32), table(["再多一样", "过关率多几个百分点", "相当于升几级"], [[k, say(more[k]), f"{levels(k):.1f}"] for k in order]))}
<p>手牌上限多一张，抵 {levels('手牌上限多 1 张'):.1f} 级；槽里备一张塔罗牌抵 {levels('槽里多备 1 张塔罗牌'):.1f} 级；一张玻璃牌抵 {levels('多 1 张玻璃牌'):.1f} 级；一张钢铁牌抵 {levels('多 1 张钢铁牌'):.1f} 级。这是拿它自己打的局互相比，不是换一样东西重打，所以只当线索。</p>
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
</ul>
{ODDS_SAYS(x)}
{fold("每种 Boss 的数（没过 60 场以上的）", table(["Boss", "没过几场", "一共几场", "没过的里，没凑出主力", "凑出时过了", "没凑出时过了"], rows))}
"""


def ODDS_SAYS(x):
    """没凑出主力的，是手气差还是弃错了。"""
    z = odds.told(NOW)
    if not z:
        return f"<p>没凑出又输掉的，{x['spare']:.0%} 弃牌已经用完，不是舍不得弃。弃的是不是该弃的，还没有量。</p>"
    (bad, rest), (gap, _) = (z[g, "全部"] for g in odds.GROUPS), odds.overall(NOW)
    rows = [[f"{zh}{'' if m == '全部' else '，主力' + dict(Straight='顺子', Flush='同花')[m]}", f"{v['n']:,}", *(f"{v[k][arm][0]:.0f}%" for k in ("formed", "passed") for arm in range(2)), f"{v['own'][0]:.0f}%", f"{v['best'][0]:.0f}%"] for (zh, m), v in z.items()]
    return f"""
<h3>没凑出来，是手气差还是弃错了牌</h3>
<p><b>不是弃错了。</b>我从这些没凑出、又输掉的 Boss 门口重新洗牌，每场再打 {odds.REPEATS} 遍，有 {bad['passed'][0][0]:.0f}% 能过，所以一多半是手气。其余的 Boss 战这样重打，过 {rest['passed'][0][0]:.0f}%，剩下的差距来自牌组和 Boss 的限制。</p>
<p>再把它的弃法换掉：每次算好概率，留下最容易凑成主力牌型的那几张。全部 Boss 战合起来，凑出来的多了 {gap['formed'][0]:.1f} ±{gap['formed'][1]:.1f} 个百分点，过关的却{'多' if gap['passed'][0] > 0 else '少'}了 {abs(gap['passed'][0]):.1f} ±{gap['passed'][1]:.1f} 个。所以它弃牌时考虑的不只是凑主力，而且考虑得对。要少输这一种，得让牌组更好凑、手牌和弃牌更多，不是弃得更准。</p>
{fold("重新洗牌再打的数", table(["从门口重打的 Boss 战", "几场", "它自己弃，凑出主力", "算概率弃，凑出主力", "它自己弃，过了", "算概率弃，过了", "第一次弃牌：它那样弃，凑成的机会", "最好的弃法"], rows))}
"""


def without_part():
    rows = got.taken(NOW)
    if not rows:
        return '<h2 id="without">拿走一样，通关率掉多少</h2><p>（还在跑）</p>'
    base = (got.usual(NOW)[1] == 24).mean()
    low = min(a[0] - a[1] for _, _, a, _ in rows)
    few = f"同样 {got.GAMES:,} 个开局，照常打通关 {pct(base, 1)}。每次只在商店里拿走一样。横线是 95% 误差，灰的是误差里含零。"
    ticks = [*range(int(low // 5) * 5, 6, 5)]
    marks = [(k, [(a[0], "--s1" if a[0] + a[1] < 0 else "--s0", False)], (a[0] - a[1], a[0] + a[1], "--s1" if a[0] + a[1] < 0 else "--s0"), [(f"{p:.1%}", "通关"), (say(a), "个百分点"), (say(b, 2), "个底注")]) for k, p, a, b in rows]
    return f"""
<h2 id="without">拿走一样，通关率掉多少</h2>
{WITHOUT_SAYS(rows, base)}
{figure("少了这一样，通关变了几个百分点", few, dots(marks, ticks[0], 5, ticks, lambda v: minus(f"{v:+d}") if v else "0", "每次拿走一样东西，通关率变化多少个百分点", left=250, step=32, mark=(0, "照常打")), table(["拿走什么", "通关", "通关变了，百分点", "多过几个底注"], [[k, pct(p, 1), say(a), say(b, 2)] for k, p, a, b in rows]))}
{MONEY_SAYS(rows)}
"""


def WITHOUT_SAYS(rows, base):
    left, gone = {k: pct(p, 1) for k, p, _, _ in rows}, {k: more((-a[0], a[1])) for k, _, a, _ in rows}
    return f"""
<p>同样的开局再打一遍，每次只拿走一样，别的不动，也不重新训练。掉得越多，说明现在的打法越离不开它。重新练过的话会用别的补回来一些，所以这是最多掉多少。这些都是关着“拆包时用手里的牌”打的，照常打通关 {pct(base, 1)}。</p>
<ul>
<li><b>星球牌和塔罗牌，少了哪种都赢不了。</b>没有店里的星球牌和天体包，通关只剩 {left["店里的星球牌和天体包"]}；只是没有天体包，剩 {left["天体包"]}。没有塔罗牌和塔罗包，剩 {left["塔罗牌和塔罗包"]}。</li>
<li><b>再往下，掉得最多的是挣钱和花钱的办法。</b>不能刷新货架，剩 {left["刷新货架"]}；没有优惠券，剩 {left["优惠券"]}；没有隐者，剩 {left["给钱的隐者"]}。隐者一种牌就值 {gone["给钱的隐者"]} 个百分点，比玻璃牌还多。</li>
<li><b>强化里，玻璃牌最要紧。</b>没有玻璃牌掉 {gone["玻璃牌（正义）"]}，没有蓝封掉 {gone["蓝封（标准包里的蓝封牌、通灵）"]}，没有钢铁牌掉 {gone["钢铁牌（战车）"]}，不能抄牌掉 {gone["抄牌（死神、神秘生物）"]}。</li>
<li><b>拿走也不疼的：</b>倒吊人掉 {gone["倒吊人"]}，四张改花色的牌掉 {gone["四张改花色的牌"]}。它现在很少成套地删牌、改花色，所以少了也没什么；这不等于这两样没用。</li>
</ul>"""


def MONEY_SAYS(rows):
    """隐者为什么值这么多：钱从哪来，花到哪去。"""
    x, old = got.money(NOW), got.money("ladder-1")
    if not x or not old:
        return ""
    total = lambda d, side=got.EARN: sum(d[k] for k in side)
    span, both = range(2, 8), range(3, 8)  # 第 1 底注刚起步，第 8 底注打过 Boss 就结束，没有奖金，都不算进平均
    share = lambda k: sum(x[a][k] for a in span) / sum(total(x[a]) for a in span)
    spent = lambda k: sum(x[a][k] for a in span) / sum(total(x[a], got.SPEND) for a in span)
    was, now = (np.mean([total(d[a]) for a in both]) for d in (old, x))
    up = {k: np.mean([x[a][k] - old[a][k] for a in both]) for k in got.EARN}
    top = sorted((k for k in up if k != "别的"), key=lambda k: -up[k])[:3]
    per = [x[a]["隐者"] for a in span]
    chart = stack([(f"第 {a} 底注", [max(x[a][k], 0) for k in CASH_COLOR], []) for a in x], pieces(CASH_COLOR), "每个底注平均进账几元，来自哪里", left=90, top=max(total(d) for d in x.values()), fmt=lambda v: f"{v:.0f}", total=lambda v: f"{v:.0f} 元")
    flows = [[k, *(minus(f"{x[a][k]:.1f}") for a in x)] for k in (*got.EARN, *got.SPEND)]
    return f"""
<h3>隐者为什么值这么多</h3>
<p><b>它是最大的一笔进账。</b>隐者让手里的钱翻倍，最多加 20 元。从第 2 底注起，每个底注靠它进账 {min(per):.0f} 到 {max(per):.0f} 元，占全部进账的 {share("隐者"):.0%}；利息占 {share("利息"):.0%}。</p>
{figure("每个底注平均进账几元，来自哪里", "只算打过这个底注的局。从上一个 Boss 打完的商店算起，到这个 Boss 的奖金为止。", chart, table(["元", *(f"第 {a} 底注" for a in x)], flows), legend([(k, c) for k, c in CASH_COLOR.items()]))}
<ul>
<li><b>钱花在哪：</b>刷新货架 {spent("刷新货架"):.0%}，天体包 {spent("天体包"):.0%}，塔罗包 {spent("塔罗包"):.0%}，货架上的塔罗牌 {spent("货架上的塔罗牌"):.0%}，优惠券 {spent("优惠券"):.0%}。越往后花在刷新上的越多，第 3 底注 {x[3]["刷新货架"]:.0f} 元，第 7 底注 {x[7]["刷新货架"]:.0f} 元。</li>
<li><b>比第一个完整打八个底注的版本会挣钱。</b>第 3 到第 7 底注，平均每个底注进账 {was:.0f} 元 → {now:.0f} 元，多出来的主要是{"、".join(f"{k}（+{up[k]:.1f}）" for k in top)}。</li>
</ul>
{EARLY_SAYS()}"""


def EARLY_SAYS():
    """前两个底注攒下多少钱，后来差多少。"""
    some, same = got.early(NOW)
    if not some:
        return ""
    poor, rich, gift = some[0], some[-1], got.gifted(NOW)
    v = 3 if 3 in same else [*same][0]
    chart = bars([(f"平均 {c:.0f} 元", w, "--s1", [(f"{w:.1%}", "通关"), (f"{p:.1%}", "过第 5 底注"), (f"{up:.1f}", "级，主力牌型"), (f"{h:.0%}", "用过隐者"), (f"{n:,}", "局")]) for n, c, up, p, w, h in some], 0.6, lambda x: f"{x:.0%}", "按打过第 2 底注时手里的钱分五堆，各通关几成", left=130, tick=(0, 0.2, 0.4, 0.6))
    base = (got.usual(NOW)[1] == 24).mean()
    told, save = "；".join(f"多给 {d} 元，通关 {pct(q, 1)}（{say(a)}）" for d, q, a, _ in gift), got.thrifty(NOW)
    assert all(a[0] > a[1] for _, _, a, _ in gift) and all(a[0] < -a[1] for _, _, a, _ in save), "数变了，下面两条的结论要重写"
    return f"""
<h3 id="early">前两个底注攒下多少钱，后来差很多</h3>
{figure("打过第 2 底注时手里的钱，和后来的通关率", f"过了第 2 底注的 {sum(r[0] for r in some):,} 局，按那时手里的钱从少到多平分成五堆。", chart, table(["手里的钱", "几局", "主力几级", "这时用过隐者的", "后来过第 5 底注", "通关"], [[f"平均 {c:.0f} 元", f"{n:,}", f"{up:.1f}", pct(h), pct(p), pct(w)] for n, c, up, p, w, h in some]))}
<ul>
<li><b>最穷的一堆通关 {pct(poor[4])}，最富的 {pct(rich[4])}。</b>不是因为钱多的等级也高：主力同样是 {v} 级，钱多的一半有 {pct(same[v][2])} 过第 5 底注，钱少的一半只有 {pct(same[v][1])}。</li>
<li><b>差别多半来自隐者，有不少是手气。</b>前两个底注用上过隐者的，最穷的一堆只有 {pct(poor[5])}，最富的有 {pct(rich[5])}。</li>
{f"<li><b>钱本身就是原因，不只是开局顺。</b>拿同样的 {got.GAMES:,} 个开局，只在一开始多给几元，别的不变。照常打 {pct(base, 1)}；{told}。开局多 1 元，通关多 {gift[0][2][0] / gift[0][0]:.0f} 个百分点上下。</li>" if gift else ""}
{f"<li><b>前期没有花多。</b>让它省着花再打一遍，几种省法都更差：" + "；".join(f"{k}，通关 {pct(q, 1)}（{say(a)}）" for k, q, a, _ in save) + "。“不动利息”是花完以后，每个盲注的利息不能变少。前期买的东西，值得上花掉的钱。</li>" if save else ""}
</ul>"""


WHY = (  # 每个阶段卡在哪、靠什么解决，次序同 attribution.ways。出处是训练更新记录的一览和第 31 到 44 条
    ("从头练一局都赢不了；出牌练满以后缺的是牌力", "先只练第一个小盲；商店也交给网络学；加塔罗牌，贴哪张往后看一步来挑"),
    ("第 8 底注一次都到不了，赢了才给分就没有信号", "每过一个底注都给分，直接练完整的八个底注"),
    ("自己不会改牌组，也不会用蓝封和死神", "一部分练习局开局就送改过的牌组；蓝封、死神的用法在开头示范，再慢慢撤掉"),
    ("有些动作一直用规则定死", "放开优惠券、跳过盲注、卖星球牌，让它自己决定"),
    ("走到后几个底注的局太少，后期学得不准", "多打普通开局；后面的底注给分更重，每个是前一个的 1.5 倍"),
    ("同样的练法，三次训练能差 4.6 个百分点", "三次训练投票，再把投票的打法教给一个网络"),
    ("还剩哪里能涨", "接着练，加上 Boss 门口的专项练习"),
    ("单次训练学到的，被它自己的运气盖住", "同一个起点练三次，参数取平均"),
    ("蓝封给的星球放不下就丢了；包里有死神时想不到先贴再抄；最后一家店留着钱没花", "开头示范这三样，再慢慢撤掉；估价改成往后看两步，开练前先校准"),
)
FAILED = (  # 试过、没有带来提高的
    ("换成 Transformer，226 万个参数", "少过 0.23 ±0.17 个底注。网络看得更细，但每批牌局里可靠的信号没有变多"),
    ("指定它一路改花色、改点数、删牌，还给奖励", "少过 0.19、0.28、0.08 个底注。撤掉奖励它就慢慢放弃"),
    ("同花、同点数和主力分开练，再合起来", "普通开局没有差别，只在已经有超强牌的局面里多通关 7 个百分点"),
    ("专练难的 Boss", "巨蟒多过 4.6 个百分点，其余看不出来，全部合起来 +0.5"),
    ("每一步往后多试打几遍再选", "眼睛、燧石、巨蟒有用；全部决定平均下来是 0"),
)


def climb_part():
    rows = got.climbed(NOW)
    if len(rows) < 3:
        return '<h2 id="climb">一路上哪一步涨得最多</h2><p>（还在跑）</p>'
    chart = bars([(w, p, "--s1", [(f"{p:.1%}", "通关"), (f"{m:.2f}", "平均过几个底注")]) for w, _, p, m, _, _ in rows], 0.32, lambda v: f"{v:.0%}" if v in (0, 0.1, 0.2, 0.3) else f"{v:.1%}", "每个阶段练完的通关率", left=330, tick=(0, 0.1, 0.2, 0.3))
    data = [[w, str(k), pct(p, 1), f"{m:.2f}", d and say(d, 2) or "", q and say(q) or ""] for w, k, p, m, d, q in rows]
    names, entries = [w for w, *_ in got.ways("")], len(re.findall(r"^### \d+\.", (Path(__file__).parents[2] / "docs/TRAINING_LOG.md").read_text(), re.M))
    told = [[w, *WHY[names.index(w)], pct(p, 1), q and say(q) or ""] for w, _, p, _, _, q in rows]
    return f"""
<h2 id="climb">一路上哪一步涨得最多</h2>
{figure("每个阶段练完，通关率到了多少", f"全部重打同样的 {got.GAMES:,} 个开局，所以能直接比。一个阶段练过几次的，几次平分这些开局。最后一条在没用过的开局上是 {pct((rounds.stage(NOW, rounds.path(NOW, True).exists()) == 24).mean(), 1)}。", chart, table(["阶段", "几次训练", "通关", "平均过几个底注", "比上一阶段多过", "通关多几个百分点"], data))}
{CLIMB_SAYS(rows)}
<h3>每个阶段卡在哪，靠什么解决</h3>
{table(["阶段", "卡在哪", "靠什么解决", "通关", "多通关，百分点"], told, True)}
<h3>试过、没有带来提高的</h3>
{table(["试了什么", "结果"], [[*r] for r in FAILED], True)}
<p>全部经过在<b>训练更新记录</b>（docs/TRAINING_LOG.md）里，一条一个瓶颈，现在有 {entries} 条。</p>
"""


def CLIMB_SAYS(rows):
    if len(rows) < 8:
        return ""
    win, gain = [r[2] for r in rows], [r[5] for r in rows]
    second = [float((np.load(got.OUT / f"{f}.npz")["stage"] if f.startswith("ladder") else rounds.stage(f)[: got.GAMES]).__ge__(6).mean()) for *_, f in got.ways(NOW)]
    return f"""
<ul>
<li><b>前半段靠放开更多能做的事，再教它怎么用。</b>{pct(win[1], 1)} → {pct(win[3], 1)}。开放标准包、幻灵包，示范蓝封和死神，多 {more(gain[2])} 个百分点；开放优惠券和跳过盲注，多 {more(gain[3])}。</li>
<li><b>后半段靠把几次训练合成一个，再接着练。</b>{pct(win[4], 1)} → {pct(win[7], 1)}，能做的事没有变多。把三次训练的投票教给一个网络，多 {more(gain[5])}；从它接着练，多 {more(gain[6])}；同样的再练三次取平均，多 {more(gain[7])}。单次训练学到的有一部分是它自己的运气，合起来才去得掉。</li>
<li><b>涨的全在第 3 底注以后。</b>过第 2 底注的，各阶段在 {min(second):.0%} 到 {max(second):.0%} 之间，没有越来越高。</li>
</ul>
"""


def swap_part():
    both = {what: x for what in got.BEFORE if (x := got.swapped(NOW, what))}
    if not both:
        return ""
    show = lambda x, what: table([f"旧的是“{what}”，通关（平均过几个底注）", "旧商店", "新商店"], [[f"{a}出牌", *(f"{pct(x[a, b][0], 1)}（{x[a, b][1]:.2f}）" for b in ("旧", "新"))] for a in ("旧", "新")])
    return f"""
<h2 id="swap">出牌和商店，各占多少</h2>
{SWAP_SAYS(both)}
{"".join(show(x, what) for what, x in both.items())}
"""


def SWAP_SAYS(both):
    out = []
    for what, x in both.items():
        new, play, shop, old = (x[k][0] for k in (("新", "新"), ("新", "旧"), ("旧", "新"), ("旧", "旧")))  # 都是新的；只有出牌是新的；只有商店是新的；都是旧的
        z = np.load(got.OUT / f"swap-{NOW}-{[*got.STAGES].index(what)}.npz")
        gap = rounds.versus(z["旧出牌，新商店"] == 24, z["新出牌，旧商店"] == 24)
        who = "商店是大头" if gap[0] > gap[1] else "出牌是大头" if gap[0] < -gap[1] else "两边差不多"
        added = (new - old) / (shop + play - 2 * old)
        end = "比各自涨的加起来多得多：好牌组要配上会打的，会打也要有好牌组" if added > 1.5 else "差不多就是两边各自涨的加起来"
        out.append(f"<li><b>和“{what}”比，{who}。</b>旧的两个网络通关 {pct(old, 1)}。只换上新的商店，{pct(shop, 1)}；只换上新的出牌，{pct(play, 1)}（两者相差 {more(gap)}）。两个都换，{pct(new, 1)}，{end}。</li>")
    return f"<p>出牌和商店是两个网络，可以各换回以前的，看涨的那些是谁的功劳。它们是一起练出来的，拆开配会吃点亏，所以只看大概。</p><ul>{''.join(out)}</ul>"


ROUNDS = {  # 考试的名目 → (图里叫什么, 怎么来的)
    "mean0": ("这次开练之前", "上一份报告里的那个，三次训练取平均"),
    "r1-same": ("甲：照旧练", "从它接着练，什么都不改。三次训练取平均"),
    "r1-new": ("乙：加三样示范", "多教三样：先腾槽再过关，拆包时用手里的牌，最后一家店接着买。三次训练取平均"),
    "r1-all": ("甲乙六份一起平均", "上面六次训练取平均"),
    "r2": ("第二轮：从乙接着练", "和乙一样的设置，再来一遍。三次训练取平均"),
}
HABITS = {  # 统计里的名目 → 表里怎么说
    "槽不够时先腾槽": "蓝封比空槽多，过关前先用掉一张塔罗牌", "槽不够时没腾": "同样的局面，没有先用", "星球白丢": "蓝封给的星球放不下，丢了几张",
    "拆包时用手里的牌": "拆包时用掉手里的牌", "包里有死神、手里有正义或战车": "包里有死神，手里有正义或战车", "其中先贴": "　其中先贴再抄", "最后一家店剩几元": "最后一家店，离店时剩几元", "最后一家店卖几张": "最后一家店里卖掉几张",
}  # fmt: skip


def train_part():
    """这一轮练得怎么样：每个版本考同样的 8,192 个开局。"""
    names = [k for k in ROUNDS if rounds.path(k).exists()]
    if len(names) < 2:
        return '<h2 id="train">接着又练了几轮</h2><p>（还在跑）</p>'
    ends = {k: rounds.stage(k) for k in names}
    base = ends["mean0"] == 24
    gain = {k: (rounds.versus(e == 24, base), rounds.versus(e // 3, ends["mean0"] // 3, 1)) for k, e in ends.items() if k != "mean0"}
    marks = [(ROUNDS[k][0], [(v[0], "--s1" if v[0] - v[1] > 0 else "--s0", False)], (v[0] - v[1], v[0] + v[1], "--s1" if v[0] - v[1] > 0 else "--s0"), [(f"{(ends[k] == 24).mean():.1%}", "通关"), (say(v), "个百分点"), (say(far, 2), "个底注")]) for k, (v, far) in gain.items()]
    low, high = min(0, *(m[2][0] for m in marks)), max(m[2][1] for m in marks)
    ticks = [*range(int(low // 1), int(-(-high // 1)) + 1)]
    counts = habits.tell(names)
    rows = [[HABITS[k], f"{m:.2f}", *(f"{x:.2f}（{say(d, 2)}）" for x, d in rest)] for k, m, rest in counts if k in HABITS]
    return f"""
<h2 id="train">接着又练了几轮</h2>
{TRAIN_SAYS(ends, gain, counts)}
{figure("比开练之前多通关几个百分点", f"每个版本考同样的 {len(base):,} 个开局。开练之前通关 {pct(base.mean(), 1)} ±{wide(base):.1f}。横线是 95% 误差，灰的是误差里含零。", dots(marks, ticks[0], ticks[-1], ticks, lambda v: minus(f"{v:+d}") if v else "0", "每个版本比开练之前多通关几个百分点", left=250, step=36, mark=(0, "开练之前")), table(["版本", "怎么来的", "通关", "多通关，百分点", "多过几个底注"], [[ROUNDS[k][0], ROUNDS[k][1], pct((e == 24).mean(), 1), *((say(gain[k][0]), say(gain[k][1], 2)) if k in gain else ("", ""))] for k, e in ends.items()], True))}
{fold("教的几样学会了没有：一局平均几次", table(["", *(ROUNDS[k][0] for k in names)], rows, True))}
{FRESH()}
"""


def FRESH():
    """换没用过的开局，再考一次。"""
    names = [(k, zh) for k, zh in (("mean0", "这次开练之前"), (NOW, "第一版：乙的三次训练取平均"), (f"{NOW}-vote", "乙的三次训练，三个网络投票")) if rounds.path(k, True).exists()]
    if len(names) < 2:
        return ""
    ends = {k: rounds.stage(k, True) for k, _ in names}
    base, new = ends["mean0"], ends[NOW]
    (win, off), used = rounds.versus(new == 24, base == 24), (rounds.stage(NOW) == 24).mean()
    vote = ends.get(f"{NOW}-vote")
    plus = rounds.versus(vote == 24, new == 24) if vote is not None else None
    rows = [[zh, pct((ends[k] == 24).mean(), 1), f"{(ends[k] // 3).mean():.2f}", *((say(rounds.versus(ends[k] == 24, base == 24)), say(rounds.versus(ends[k] // 3, base // 3, 1), 2)) if k != "mean0" else ("", ""))] for k, zh in names]
    return f"""
<h3>换没用过的开局，再考一次</h3>
<p>乙是从几个版本里挑出来的，挑中的成绩容易偏高。所以换 {len(new):,} 个从没用过的开局再考一次，以这次为准：通关 {pct((new == 24).mean(), 1)}，比开练之前多 {more((win, off))} 个百分点，{"误差不含零，涨是真的" if win > off else "误差含零，还不能说涨了"}。挑的时候量到的是 {pct(used, 1)}。{f"乙的三次训练不取平均、留着三个网络投票，通关 {pct((vote == 24).mean(), 1)}，比取平均多 {more(plus)} 个百分点{'，看不出差别' if abs(plus[0]) < plus[1] else ''}；每一步还要多算两遍，所以第一版用取平均的那一个。" if vote is not None else ""}</p>
{table(["版本", "通关", "平均过几个底注", "比开练之前多通关，百分点", "多过几个底注"], rows)}
"""


def TRAIN_SHORT():
    """接着练的结果，一句话。换没用过的开局考过的话，以那次为准。"""
    if NOW == "mean0":
        return ""
    fresh = all(rounds.path(k, True).exists() for k in ("mean0", NOW))
    old, new = (rounds.stage(k, fresh) == 24 for k in ("mean0", NOW))
    return f"<li><b>接着练，通关 {pct(old.mean(), 1)} → {pct(new.mean(), 1)}</b>，多 {more(rounds.versus(new, old))} 个百分点。{f'两个版本都打 {len(new):,} 个没用过的开局，这是最可信的一次。' if fresh else ''}{go('train')}</li>"


def WITHOUT_SHORT(rows):
    """拿走一样，一句话。"""
    left = {k: pct(p, 1) for k, p, _, _ in rows}
    return f"没有星球牌，或者没有塔罗牌，通关都只剩 {left['店里的星球牌和天体包']}。再往下是挣钱和花钱的办法：不能刷新货架剩 {left['刷新货架']}，没有优惠券剩 {left['优惠券']}，没有隐者剩 {left['给钱的隐者']}，都比没有玻璃牌（{left['玻璃牌（正义）']}）更伤。"


def TRAIN_SAYS(ends, gain, counts):
    if "r1-new" not in ends or not rounds.path("r1-new-shut").exists():
        return ""
    same, new, shut = (rounds.stage(k) == 24 for k in ("r1-same", "r1-new", "r1-new-shut"))
    first, some = nextstep.handy_used(), {k: (base, dict(zip([*ends][1:], rest))) for k, base, rest in counts}
    ask = first["手里有强化、包里有死神"]
    now = lambda k, run="r1-new": some[k][1][run][0]
    asked = "包里有死神、手里有正义或战车"
    return f"""
<p>照上一份报告的计划，从 {pct((ends['mean0'] == 24).mean(), 1)} 的那个网络出发接着练。每一轮练三次、参数取平均，考同样的 {len(same):,} 个开局。</p>
<ul>
<li><b>教比不教强一点。</b>甲组什么都不改，多通关 {more(gain['r1-same'][0])} 个百分点。乙组多示范三样，多 {more(gain['r1-new'][0])}。两组相差 {more(rounds.versus(new, same))}，刚好在误差边上。</li>
<li><b>拆包时用手里的牌，学会了，有用。</b>这是你让加的动作。没练过的时候打开它，通关变化 {say([100 * v for v in first['通关'][2:]])}；练过以后，同一个网络、同样的开局，准用比不准用多通关 {more(rounds.versus(new, shut))}。一局平均用 {now('拆包时用手里的牌'):.1f} 次。</li>
<li><b>先贴再抄，会了一半。</b>手里有正义或战车、包里开出死神，先贴的从 {(ask['先贴再拿死神'] + ask['只贴']) / sum(ask.values()):.0%} 涨到 {now('其中先贴') / now(asked):.0%}。</li>
<li><b>另外两样也学到了。</b>蓝封给的星球没有槽放、白白丢掉的，一局 {some['星球白丢'][0]:.2f} 张 → {now('星球白丢'):.2f} 张。最后一家店离店时剩的钱，{some['最后一家店剩几元'][0]:.0f} 元 → {now('最后一家店剩几元'):.0f} 元。</li>
<li><b>六份一起平均，不比三份好。</b>甲乙六份合起来，乙学到的冲淡了：星球一局白丢 {now('星球白丢', 'r1-all'):.2f} 张，最后一家店剩 {now('最后一家店剩几元', 'r1-all'):.0f} 元。所以下一轮只从乙接着练。</li>
{MORE_ROUNDS(ends, gain, some)}
</ul>
"""


def MORE_ROUNDS(ends, gain, some):
    if "r2" not in ends:
        return ""
    new, two = ends["r1-new"], ends["r2"]
    now = lambda k, run: some[k][1][run][0]
    return f"""<li><b>第二轮没有再涨，所以停在乙。</b>从乙接着练，设置一样，通关 {pct((two == 24).mean(), 1)}，比乙少 {more([-v if i == 0 else v for i, v in enumerate(rounds.versus(two == 24, new == 24))])} 个百分点。习惯学得更牢了：星球一局白丢 {now('星球白丢', 'r1-new'):.2f} 张 → {now('星球白丢', 'r2'):.2f} 张，最后一家店剩 {now('最后一家店剩几元', 'r1-new'):.0f} 元 → {now('最后一家店剩几元', 'r2'):.0f} 元。可是这三样能多赢的就那么多，第一轮已经拿走大半。</li>
<li><b>涨的都在后期。</b>过第 3 底注的，{_past(ends['mean0'], 3)} → {_past(new, 3)} → {_past(two, 3)}；过了第 5 底注的局里，最后通关的占 {_past(ends['mean0'], 8, 5)} → {_past(new, 8, 5)} → {_past(two, 8, 5)}。输得最多的是中期，见{go('next', '下一版从哪里找')}。</li>"""


def _past(stage, a, since=0):
    """过了第 since 底注的局里，过第 a 底注的占几成。"""
    return pct((stage // 3 >= a).sum() / (stage // 3 >= since).sum(), 1)


def MIDDLE():
    """输得最多的是中期。"""
    s, z = rounds.stage(NOW), np.load(got.OUT / f"score-{NOW}.npz")
    past = [(s // 3 >= a).mean() for a in range(9)]
    gap = [z["most"][(z["ante"] == a) & z["won"]].mean() - z["most"][(z["ante"] == a) & ~z["won"]].mean() for a in (3, 4, 5)]
    each = [past[a] / past[a - 1] for a in (3, 4, 5)]
    return f"""<li><b>中期输得最多，先从这里找。</b>全部开局里，{past[2] - past[5]:.0%} 输在第 3 到第 5 底注，第 6 到第 8 底注只有 {past[5] - past[8]:.0%}。后期剩的空间不大：第 8 底注就算全过，通关也只到 {pct(past[7], 1)}。中期每个底注现在过 {min(each):.0%} 到 {max(each):.0%}，要是都到 90%，别的不变，通关能到 {past[8] * 0.9 ** 3 / np.prod(each):.0%} 左右。没过的局，进 Boss 门时主力就比过了的低 {min(gap):.0f} 到 {max(gap):.0f} 级。</li>
{EARLY_NEXT()}"""


def EARLY_NEXT():
    """往前追：前两个底注的钱。"""
    some, _ = got.early(NOW)
    if not some:
        return ""
    gift = "".join(f"开局多 {d} 元，通关就多 {a[0]:.0f} 个百分点，别的缺口都没有这么大。" for d, _, a, _ in got.gifted(NOW)[:1])
    tried = {k: say((100 * m, 100 * e)) for k, m, e, *_ in nextstep.sifted(until=2)}
    moves = "，".join(f"{zh} {tried[k]}" for k, zh in ((("open_pack", "塔罗包"), "多开一个塔罗包"), (("reroll", ""), "多刷新一次"), (("leave_shop", ""), "马上离店")))
    return f"""<li><b>再往前追，最大的一块是前两个底注的钱，但还没找到多挣的办法。</b>{gift}可是省着花更差，见{go('early', '上面')}；单独换一步，上次都量过，{moves}，都不赚；第 1 底注见到投资标签，它已经次次都跳。剩下的办法是几步连着换、从头打到底，看有没有更好的开局打法。也可能它已经打得差不多了，差别主要是手气。</li>"""


def next_part():
    x, seen = got.misses(NOW), got.offers(NOW)
    flush, straight, sky = x["mains"]["Flush"], x["mains"]["Straight"], seen["优惠券"]["v_observatory"]
    early = next(r for r in nextstep.sifted() if r[0] == ("buy_voucher", "v_telescope"))
    return f"""
<h2 id="next">下一版从哪里找</h2>
<p>都是这次量出来的缺口，还没有动手。</p>
<ul>
{MIDDLE()}
<li><b>让同花更好凑。</b>走同花的局，{flush[1]:.0%} 的 Boss 战凑不出来，顺子只有 {straight[1]:.0%}。改花色改得不够：到第 5 底注，最多的一种花色平均只占 {x['suit']:.0%}，要过半才好凑。以前用简单打法量过，走同花的局，先改花色比先做玻璃、钢铁多过 0.3 到 0.7 个底注。不过从头规定每一局都改花色，反而更差，所以只管主力已经是同花的局。</li>
<li><b>放开天文台。</b>留在槽里的主力星球牌，每张让倍率乘 1.5。现在规则不许留着星球牌，所以买得起的 {sky[0][0] + sky[1][0]} 次都没买。碰得到的局不多，收益也不会大。</li>
<li><b>让程序自己找几步连着的打法。</b>这次管用的三样都是人想到、量过、再教的。下一步是让程序从牌局里自己翻，和上一份报告说的一样。</li>
</ul>
<p>有一条看着该做、其实量过不值：早点买望远镜。它能让天体包里一定有主力的星球，可是它没买的时候硬买一张，通关少 {more((-100 * early[1], 100 * early[2]))} 个百分点，太早花这 10 元不划算。</p>
"""


def where_part():
    return f"""
<h2 id="where">第一版在哪</h2>
<p>都在 exp/ante-one 这个分支的工作目录里：balatro-rl-worktrees/exp-ante-one。</p>
{table(["", "在哪", "说明"], [
    ["练好的网络", "data/training/T8-r1-mean-new/policy_66.pt", "一个 4 MB 的文件，出牌和商店两个网络都在里面"],
    ["怎么玩、怎么练、怎么看结果", "docs/TRAINING.md", "从零看懂整个训练，附每一步的命令"],
    ["每个瓶颈怎么解决的", "docs/TRAINING_LOG.md", "一条一个瓶颈，按时间排，最后复盘看它"],
    ["程序", "training/", "最外面是训练本身，studies 是各种测量，reporting 是写报告"],
    ["所有报告", "data/training/reports/", "从 00-目录.html 看起"],
], True)}
"""


def body():
    return look_part() + climb_part() + lift_part() + hand_part() + door_part() + miss_part() + without_part() + swap_part() + train_part() + next_part() + where_part()


def main():
    print("写好", reports.save("version", page(TITLE, f"<h1>{TITLE}</h1>\n{body()}")))


if __name__ == "__main__":
    main()
