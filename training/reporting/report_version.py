"""第 14 份报告：第一版总结，通关率从哪来。一个网页文件：python -m training.reporting.report_version

只读存好的结果，几秒写完。数怎么来的见 studies/attribution.py（归因）和 rounds.py（一轮一轮的考试成绩）。
"""

import re
from pathlib import Path

from .. import rounds
from ..studies import attribution as got
from ..studies import habits, odds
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
<li><b>钢铁牌占 {x['times']['钢铁牌'] / x['all']:.0%}。</b>每张留在手里乘 1.5。</li>
</ul>
{figure("主力牌型的等级是从哪来的", "同样这几堆局，升的级数各来自哪里。", stack(source, pieces(LEVEL_COLOR), "主力牌型的等级从哪几处升上来", left=150, top=most, fmt=lambda v: f"{v:.1f}", total=lambda v: f"{v:.1f} 级"), table(["Boss", *LEVEL_COLOR], [[zh, *(f"{v:.2f}" for v in r)] for zh, r, _ in source]), legend([(n, c) for n, c in LEVEL_COLOR.items()]))}
<p>除了主力牌型，别的牌型也升了 {sum(x['others'].values()):.0f} 级，占全部的 {sum(x['others'].values()) / (sum(x['others'].values()) + sum(x['from'].values())):.0%}，用不上。其中 {x['others']['天体包']:.1f} 级来自天体包：包里没有主力的星球牌，只好拿一张别的。</p>
<p>过关的牌组平均 {x['size']:.0f} 张，几种关键牌的来源（平均每局做过几张，玻璃会碎，所以加起来比剩下的多）：</p>
<ul>{made}</ul>
"""


def lift_part():
    """一路上过关率涨的部分来自哪里。"""
    rows = got.lifted(NOW)
    if not rows:
        return ""
    (_, _, share, passed), steps = rows[0], rows[1:]
    old, new = (got.homes(f, 5) for f in ("ladder-1", NOW))
    first, last = (got.homes(f, 8) for f in ("ladder-1", NOW))
    wins = [x[2] for x in got.climbed(NOW)]
    level = got.alike(NOW)
    order = sorted(share, key=lambda k: -share[k][0])
    chart = bars([(k, share[k][0], "--s1", [(f"{share[k][0]:.0%} ±{100 * share[k][1]:.0f}", "占涨幅")]) for k in order], 0.5, lambda v: f"{v:.0%}", "过关率涨的部分来自哪里", left=210, tick=(0, 0.1, 0.2, 0.3, 0.4))
    heads = ["", f"整条路：{pct(wins[1], 1)} → {pct(wins[-1], 1)}", f"送牌组、示范、开包：{pct(wins[1], 1)} → {pct(wins[2], 1)}", f"优惠券、跳过盲注：{pct(wins[2], 1)} → {pct(wins[3], 1)}", f"几次训练合起来：{pct(wins[4], 1)} → {pct(wins[-1], 1)}"]
    data = [[k, *(minus(f"{x[2][k][0]:.0%} ±{100 * x[2][k][1]:.0f}") for x in rows)] for k in order]
    return f"""
<h2 id="lift">从 {pct(wins[1], 1)} 到 {pct(wins[-1], 1)}，涨的是什么</h2>
<p>第一个完整打八个底注的版本，在同样这批开局上只通关 {pct(wins[1], 1)}。从那时到现在，第 8 底注的 Boss 过关率从 {passed[-1][0]:.0%} 涨到 {passed[-1][1]:.0%}，第 5 底注从 {passed[2][0]:.0%} 涨到 {passed[2][1]:.0%}。我把各阶段的 Boss 战放在一起，算出每样家底对过关有多大用处，再看每样多了多少。</p>
{figure("Boss 过关率涨的部分，各来自哪里", "第 3 到第 8 底注平均。每一列、每一根条都是占几成，加起来是十成。", chart, table(heads, data))}
<ul>
<li><b>玻璃牌和钢铁牌占 {share['玻璃牌、钢铁牌'][0]:.0%}，最多。</b>走到第 5 底注的 Boss 面前，玻璃牌从 {old['n_m_glass']:.1f} 张到 {new['n_m_glass']:.1f} 张，钢铁牌从 {old['n_m_steel']:.1f} 张到 {new['n_m_steel']:.1f} 张。几乎都是一步涨上来的：开局送改过的牌组、示范死神抄牌、开放标准包和幻灵包。</li>
<li><b>优惠券占 {share['手牌、出牌、弃牌更多'][0]:.0%}。</b>走到第 8 底注时，手牌上限平均 {last['room']:.1f} 张，出牌 {last['tries']:.1f} 次，弃牌 {last['tosses']:.1f} 次；没有优惠券的时候固定是 {first['room']:.0f}、{first['tries']:.0f}、{first['tosses']:.0f}。</li>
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
<p>再把它的弃法换掉：每次算好概率，留下最容易凑成主力牌型的那几张。凑出来的多了 {gap['formed'][0]:.1f} ±{gap['formed'][1]:.1f} 个百分点，过关的却{'多' if gap['passed'][0] > 0 else '少'}了 {abs(gap['passed'][0]):.1f} ±{gap['passed'][1]:.1f} 个。所以它弃牌时考虑的不只是凑主力，而且考虑得对。要少输这一种，得让牌组更好凑、手牌和弃牌更多，不是弃得更准。</p>
{fold("重新洗牌再打的数", table(["从门口重打的 Boss 战", "几场", "它自己弃，凑出主力", "算概率弃，凑出主力", "它自己弃，过了", "算概率弃，过了", "第一次弃牌：它那样弃，凑成的机会", "最好的弃法"], rows))}
"""


def without_part():
    rows = got.taken(NOW)
    if not rows:
        return '<h2 id="without">拿走一样，通关率掉多少</h2><p>（还在跑）</p>'
    base = (rounds.stage(NOW)[: got.GAMES] == 24).mean()
    low = min(a[0] - a[1] for _, _, a, _ in rows)
    ticks = [*range(int(low // 5) * 5, 6, 5)]
    marks = [(k, [(a[0], "--s1" if a[0] + a[1] < 0 else "--s0", False)], (a[0] - a[1], a[0] + a[1], "--s1" if a[0] + a[1] < 0 else "--s0"), [(f"{p:.1%}", "通关"), (say(a), "个百分点"), (say(b, 2), "个底注")]) for k, p, a, b in rows]
    return f"""
<h2 id="without">拿走一样，通关率掉多少</h2>
<p>{WITHOUT_SAYS(rows, base)}</p>
{figure("少了这一样，通关变了几个百分点", f"同样 {got.GAMES:,} 个开局，照常打通关 {pct(base, 1)}。每次只在商店里拿走一样，别的不动，也不重新训练。横线是 95% 误差，灰的是误差里含零。", dots(marks, ticks[0], 5, ticks, lambda v: minus(f"{v:+d}") if v else "0", "每次拿走一样东西，通关率变化多少个百分点", left=250, step=32, mark=(0, "照常打")), table(["拿走什么", "通关", "通关变了，百分点", "多过几个底注"], [[k, pct(p, 1), say(a), say(b, 2)] for k, p, a, b in rows]))}
"""


def WITHOUT_SAYS(rows, base):
    return ""


WHY = (  # 每个阶段卡在哪、靠什么解决，次序同 attribution.STAGES，最后一行是现在。出处是训练更新记录的一览和第 31 到 44 条
    ("从头练一局都赢不了；出牌练满以后缺的是牌力", "先只练第一个小盲；商店也交给网络学；加塔罗牌，贴哪张往后看一步来挑"),
    ("第 8 底注一次都到不了，赢了才给分就没有信号", "每过一个底注都给分，直接练完整的八个底注"),
    ("自己不会改牌组，也不会用蓝封和死神", "一部分练习局开局就送改过的牌组；蓝封、死神的用法在开头示范，再慢慢撤掉"),
    ("有些动作一直用规则定死", "放开优惠券、跳过盲注、卖星球牌，让它自己决定"),
    ("走到后几个底注的局太少，后期学得不准", "多打普通开局；后面的底注给分更重，每个是前一个的 1.5 倍"),
    ("同样的练法，三次训练能差 4.6 个百分点", "三次训练投票，再把投票的打法教给一个网络"),
    ("还剩哪里能涨", "接着练，加上 Boss 门口的专项练习"),
    ("单次训练学到的，被它自己的运气盖住", "同一个起点练三次，参数取平均"),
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
    names, entries = [*got.STAGES, "三次训练取平均"], len(re.findall(r"^### \d+\.", (Path(__file__).parents[2] / "docs/TRAINING_LOG.md").read_text(), re.M))
    told = [[w, *WHY[names.index(w)], pct(p, 1), q and say(q) or ""] for w, _, p, _, _, q in rows]
    return f"""
<h2 id="climb">一路上哪一步涨得最多</h2>
{figure("每个阶段练完，通关率到了多少", f"全部重打同样的 {got.GAMES:,} 个开局，所以能直接比。一个阶段练过几次的，几次平分这些开局。", chart, table(["阶段", "几次训练", "通关", "平均过几个底注", "比上一阶段多过", "通关多几个百分点"], data))}
{CLIMB_SAYS(rows)}
<h3>每个阶段卡在哪，靠什么解决</h3>
{table(["阶段", "卡在哪", "靠什么解决", "通关", "多通关，百分点"], told, True)}
<h3>试过、没有带来提高的</h3>
{table(["试了什么", "结果"], [[*r] for r in FAILED], True)}
<p>全部经过在<b>训练更新记录</b>（docs/TRAINING_LOG.md）里，一条一个瓶颈，现在有 {entries} 条。</p>
"""


def CLIMB_SAYS(rows):
    return ""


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


def SWAP_SAYS(x):
    return ""


ROUNDS = {  # 考试的名目 → (图里叫什么, 怎么来的)
    "mean0": ("这次开练之前", "上一份报告里的那个，三次训练取平均"),
    "r1-same": ("甲：照旧练", "从它接着练，什么都不改。三次训练取平均"),
    "r1-new": ("乙：加三样示范", "多教三样：先腾槽再过关，拆包时用手里的牌，最后一家店接着买。三次训练取平均"),
    "r1-all": ("甲乙六份一起平均", "上面六次训练取平均"),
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
    base, wide = ends["mean0"] == 24, lambda x: 196 * (x.mean() * (1 - x.mean()) / len(x)) ** 0.5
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
"""


def TRAIN_SAYS(ends, gain, counts):
    return ""


def body():
    return climb_part() + lift_part() + hand_part() + door_part() + miss_part() + without_part() + swap_part() + train_part()


def main():
    print("写好", reports.save("version", page(TITLE, f"<h1>{TITLE}</h1>\n{body()}")))


if __name__ == "__main__":
    main()
