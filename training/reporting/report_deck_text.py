"""改造牌组这一阶段报告的正文。数字全部从结果里算；带判断的句子用 claim 写，和结果不符就报错，不会写出错话。

只有“试过什么”一节引用训练更新记录（docs/TRAINING_LOG.md）里的旧实验，数字照抄那里，并注明是第几条。
"""

import re

import numpy as np
from balatro_rl import HANDS

from ..encoding import SLOTS, TAROTS
from ..replay import GHOST_NAME, HAND, boss_name
from ..rewards import worths
from ..studies import anatomy, gifts, special
from ..studies.confirm_deck import NO_CARDS, NO_GHOST
from ..studies.confirm_full import FULL, GAMES, REPLAYED, START
from ..studies.forks import TICKETS
from ..studies.journey import ANTES, FORGED, INCOME, LEVELS, RAISED, added, bosses, copies, fate, fights, fortunes, ghosts, homes, journey, layers, ledger, overview, raised, reached, supply, tale, tarots
from ..studies.study import full_name
from . import reports
from .charts import columns, figure, fold, legend, lines, table, tiles
from .report_deck import LOST, STACKS, TWO, WAYS, above, antes_chart, cards_chart, deck_chart, ends, factor_chart, fork_table, gap, half, hazard_chart, interval, lost_kinds, place_table, power_chart, rank_table, route_chart, special_chart, stack_chart, structure_chart, ticket_table, why_chart, won
from .report_full import ANTE, boss_rates, by_ante, count, plus
from .report_joint import html, one, pct
from .report_text import claim

more = lambda x: "{:.2f} 个底注（95% 区间 {:.2f} 到 {:.2f}）".format(*interval(x)).replace("-", "−")
about = lambda x: f"{round(x, -2):,.0f}"
BLUE = ("1 张 2 带蓝封", "2 张 2 带蓝封", "4 张 2 带蓝封", "26 张黑桃，2 张方片 2 和 3 带蓝封")
RULE = "，还会拿出牌去找"
NAME = {"Small": "小盲", "Big": "大盲", "Boss": "Boss "}
MARKS = {"stacked": "叠了两种以上强化的牌", ("deck", "Blue"): "蓝封", ("deck", "Red"): "红封", ("deck", "Gold"): "金封", ("deck", "Purple"): "紫封",
         ("deck", "foil"): "闪箔", ("deck", "holo"): "镭射", ("deck", "polychrome"): "多彩", ("deck", "m_glass"): "玻璃牌", ("deck", "m_steel"): "钢铁牌", ("deck", "m_mult"): "加倍率的牌"}  # fmt: skip


def verdict(x):
    """每次训练一个差值，说成一句话：明显多过、明显少过，还是看不出差别。"""
    m, low, high = interval(x)
    size = f"{abs(m):.2f} 个底注"
    return f"多过 {size}（{gap(x)}）" if low > 0 else f"少过 {size}（{gap(x)}）" if high < 0 else f"看不出差别（{gap(x)}）"


def far(d, name=FULL, least=200):
    """走到的局够多的最后一个底注，正文拿它当“后期”。"""
    return max(reached(d.trip[name], least))


def star(d, name=FULL):
    """死神、神秘生物抄的牌里，叠了两种以上强化的占多少。"""
    total = lambda *k: sum(d.whole(name, "copy", c, *k) for c in ("c_death", "c_cryptid"))
    return total("star") / max(total(), 1)


def held(d, name=FULL, antes=ANTES):
    """牌组里有蓝封时，每个打过的盲注留住了几成。"""
    n = d.trip[name]
    return sum(n[a, s, "blue made"] for a in antes for s in SLOTS) / max(sum(n[a, s, "blue there"] for a in antes for s in SLOTS), 1)


def together(d, built=False):
    """五点合起来的新配方减旧配方：四个起点各一对。built：开局送随机改过的牌组。"""
    return d.built["five"].mean(1) - d.built["mlp"].mean(1) if built else d.trial["five"] - d.trial["mlp"]


def summary(d):
    gain, mean = d.p[FULL] - d.p[START], {n: x.mean(0) for n, x in d.p.items()}
    top, moves = int(np.argmax(gain.mean(0)[:8])), sum(d.acts[k] for k in ("play", "discard", "use 战斗中", "use 商店里", "buy_and_use", "buy_card", "open_pack", "pick", "skip_pack", "reroll", "leave_shop", "sell"))
    lost, level = np.mean([lost_kinds(t[t["won"] == 0]) for t in d.fights[FULL]], 0), 100 * np.array([anatomy.factors(t, 5)[0] for t in d.fights[FULL]])
    risk, hard = hardest(d)
    four, stars = "4 张 2 带蓝封", {w: d.worth(f"{STACKS[0]}：{w}")[0].mean() for w in WAYS}
    rule = {w: d.sent(four + RULE, w).mean() - d.sent(four, w).mean() for w in ("starts", "runs")}
    was, grew, rest = (np.mean([f(k) for k in gifts.DEATHS]) for f in (lambda k: d.sent(k, "starts").mean(), lambda k: (d.sent(k) - d.sent(k, "starts")).mean(), lambda k: (d.sent(k + gifts.COPY) - d.sent(k)).mean()))
    three = [a for a in (4, 5, 6, 7) if gain.mean(0)[a - 1] > 0][-3:]
    power, way = np.mean([anatomy.by_power(t) for t in d.fights[FULL]], 0), sum(anatomy.routes(t, 5) for t in d.fights[FULL])
    main = {h: np.mean([(t["main"][(t["ante"] == 5) & (t["slot"] == 0)] == HANDS.index(h)).mean() for t in d.fights[FULL]]) for h in ("Straight", "Flush")}
    return tiles([
        ("平均每局过几个底注", f"{mean[START][8]:.2f} → {mean[FULL][8]:.2f}", f"{len(d.seeds)} 次独立训练的平均，每次打 {GAMES:,} 个没用过的开局"),
        (f"过第 {top + 1} 底注", f"{one(mean[START][top])} → {one(mean[FULL][top])}", "提高最多的一个底注"),
        ("过第 8 底注，也就是通关", f"{mean[START][7]:.2%} → {mean[FULL][7]:.2%}", "最终目标，占全部开局"),
    ]) + f"""
<h2>结论</h2>
<ol>
<li><b>成绩提高了。</b>平均每局多过 {claim(above(gain[:, 8]), more(gain[:, 8]))}，{(gain[:, 8] > 0).sum()}/{len(d.seeds)} 次训练都提高。{"，".join(f"过第 {a} 底注 {pct(mean[START][a - 1])} → {pct(mean[FULL][a - 1])}" for a in three)}。</li>
<li><b>你说的持续改花色、改点数、删牌，都没有学到。</b>{building_words(d)}这是下一步最该解决的。</li>
<li><b>策略是两个小网络，加一步试算。</b>出牌、弃牌、战斗中用塔罗牌由出牌网络定；买、开包、刷新、存钱由商店网络定；强化贴在哪张牌上，每种用法试一步再挑。平均每局做约 {moves:.0f} 次决定。跳过盲注和优惠券没有开放。</li>
<li><b>输掉的盲注里，{pct(lost[0])} 只差一手大牌</b>（顺子、同花或更大的牌型），{pct(lost[1])} 从头到尾一手大牌都没凑出来。最难的是第 {hard // 3 + 1} 底注的 {("小盲", "大盲", "Boss")[hard % 3]}，打到那里的局有 {pct(risk[hard])} 在那里输掉。</li>
<li><b>走得远靠等级。</b>一手没有强化的大牌够目标分的一半到全部时，Boss 通过率是 {pct(power[3])}；不到 15% 时只有 {claim(power[0] < power[3] - 0.2, pct(power[0]))}。第 5 底注开打时，别的都一样，牌型每多 1 级，过这个底注的机会多 {claim(interval(level)[1] > 0, f"{level.mean():.1f}")} 个百分点。</li>
<li><b>它{claim(main["Straight"] > main["Flush"], "主要打顺子")}，同花要配蓝封才划算。</b>第 5 底注开打时，{pct(main["Straight"])} 的局等级最高的是顺子，{pct(main["Flush"])} 是同花。没有蓝封的同花局，通关只有 {one(way[0, 1, 2] / way[0, 1, 0])}；有 2 张以上蓝封、花色又集中的，通关 {pct(way[2, 2, 2] / way[2, 2, 0])}。</li>
<li><b>你说的五点合起来{"有用" if above(together(d)) else "，拿到好牌时有用，普通开局还不能确定" if above(together(d, True)) else "，这次还看不出明显差别"}。</b>从四个起点各练一对，同样练 100 次更新，用上五点的和旧配方比：普通开局{verdict(together(d))}；开局就送随机改过的牌组时{verdict(together(d, True))}。</li>
<li><b>蓝封会用了，复制学会了{"" if rest < 0.1 else "一大半" if rest < 0.5 * grew else "一部分"}。</b>开局送 4 张蓝封，上一阶段的策略多过 {d.sent(four, "starts").mean():.2f} 个底注，练完多过 {claim(above(d.sent(four) - d.sent(four, "starts")), f"{d.sent(four).mean():.2f}")} 个；再套上手写规则{"几乎不加分" if abs(rule["runs"]) < 0.1 else f"能再加 {rule['runs']:.2f} 个"}，上一阶段能加 {rule["starts"]:.2f} 个。开局送死神和一张好牌，平均多过的底注从 {was:.2f} 个到 {was + grew:.2f} 个，照规则抄还能再加 {rest:.2f} 个。同样三种强化（{STACKS[0]}），分给三张牌值 {stars[WAYS[0]]:.2f} 个底注，叠在一张上再复制成 4 张值 {claim(stars[WAYS[3]] > 2 * stars[WAYS[0]], f"{stars[WAYS[3]]:.2f}")} 个。</li>
<li><b>参数量不是主要瓶颈。</b>你建议的 Transformer 比较了两轮：猜结局时确实更准，真的去练时三个起点平均没有差别。多给样本的好处是换网络的 7 倍，所以这次先补样本。</li>
</ol>
"""


def spread(x):
    """很多次重打的平均值，95% 区间的一半。"""
    return 1.96 * x.std() / len(x) ** 0.5


def learned(d, mark):
    """价值头分不分得清贴在 8 上和贴在 2 上，说成半句话。"""
    x = d.worth(f"{mark}：4 张 8")[1] - d.worth(f"{mark}：4 张 2")[1]
    return f"多过 {x:.2f} 个底注" if x > 0.05 else f"少过 {-x:.2f} 个底注" if x < -0.05 else f"几乎一样（{plus(x)}），还没学会"


def structure(d):
    return f"""
<h2>策略的结构</h2>
<p>策略是两个网络，合起来约 {sum(d.size):.0f} 万个参数。战斗中由<b>出牌网络</b>决定，商店里由<b>商店网络</b>决定。它们一起训练，目标是同一个：过的底注越多越好。</p>
{figure("一步决定是怎么做出来的", "蓝色是出牌网络，绿色是商店网络，橙色是价值头和靠它试算的决定。", structure_chart(d))}
<ul>
<li><b>先定类别，再定细节。</b>出牌网络先在“出牌、弃牌、用哪张塔罗牌”里选一类，再在 218 种选牌里挑一种。训练时按概率抽，好多试几种打法；正式打的时候每一层都取分量最大的。</li>
<li><b>价值头。</b>两个网络各带一个，估计这局过第 1 到第 8 底注各有多大机会。训练靠它判断一步走得好不好。</li>
<li><b>试一步。</b>强化贴在哪张牌上、死神照哪张抄，不由网络直接输出。每种用法都先换成用完以后的样子，让出牌网络的价值头重新估一遍，挑机会涨得最多的。</li>
<li><b>没有记忆，也没有写下来的计划。</b>每一步只看当时的局面。“先攒玻璃牌、后面再用”这类打算，全藏在价值头的估计里。</li>
<li><b>用的是多层感知机，不是 Transformer。</b>每张牌先各自过同一个小网络，再按手牌、没抽到的牌、弃牌堆分别加起来。牌和牌之间的配合，靠每种选法附带的数字告诉它：能得几分、打完还差多少、补牌后凑成同花、顺子、三条、四条、葫芦的机会。</li>
</ul>
{table(["", "出牌网络", "商店网络"], [
    ["看得到", "手牌、没抽到的牌、弃牌堆里每张牌的花色、点数、强化、版本、蜡封；牌型等级、目标分、剩余次数、Boss 的限制、钱；每种选法的得分和补牌机会；这样过关能留住几张蓝封", "货架、卡包和价格，买完剩几元；牌型等级、各种牌型打过几次；整副牌的花色、点数和各种强化的张数；下一个盲注和 Boss；拆包时，包里每张牌用掉或加进牌组以后，出牌网络的价值头会涨多少（火祭、咒语这类结果随机的除外）"],
    ["没有告诉它", "哪张牌该留着，强化该贴在哪", "该攒什么牌，哪张值得抄，该留多少钱"],
    ["看不到", "没抽到的牌会按什么顺序来，暗牌是什么", "刷新后会出什么，没拆的包里有什么，以后底注的 Boss"],
], text=True)}"""


def decisions(d):
    x = d.acts
    show = lambda *keys: f"{sum(x[k] for k in keys):.1f}"
    fix = lambda rows: [[r[0], *(f'<span style="white-space:nowrap">{c}</span>' if i != 1 else c for i, c in enumerate(r[1:]))] for r in rows]  # 谁来定、几次这两列不折行
    return f"""
<h2>考虑了哪些决策</h2>
<p>最后一列是 {GAMES * len(d.seeds):,} 局确认局的平均，走得越远的局次数越多。</p>
{table(["决策", "谁来定", "有哪些选择", "平均每局几次"], fix([
    ["<b>战斗中</b>", "", "", ""],
    ["出牌、弃牌，还是先用塔罗牌", "出牌网络", "最多 4 类：出牌、弃牌、用手里两张中的哪一张", show("play", "discard", "use 战斗中")],
    ["选哪几张", "出牌网络", "8 张里选 1 到 5 张，218 种", f"出牌 {show('play')}，弃牌 {show('discard')}"],
    ["<b>商店里</b>", "", "", ""],
    ["买单张：马上用，还是留着", "商店网络", "货架上的星球牌、塔罗牌", show("buy_and_use", "buy_card")],
    ["开哪个卡包", "商店网络", "天体包、塔罗包、标准包、幻灵包", show("open_pack")],
    ["包里拿哪张，还是都不要", "商店网络", "最多 5 张里挑，或者跳过", f"拿 {show('pick')}，跳过 {show('skip_pack')}"],
    ["刷不刷新，留多少钱走", "商店网络", "刷新货架，或者离店", f"刷新 {show('reroll')}，离店 {show('leave_shop')}"],
    ["手里的塔罗牌", "商店网络", "在店里用掉、卖掉，或者留到战斗中", f"用掉 {show('use 商店里')}，卖掉 {show('sell')}"],
    ["<b>用价值头试一步</b>", "", "", ""],
    ["塔罗牌、幻灵牌用在哪几张牌上", "价值头", "最多 92 种选法；死神还要选照哪张抄，56 种", show("选目标")],
    ["<b>写死的规则</b>", "", "", ""],
    ["星球牌什么时候用", "规则", "到手就用", show("use 星球牌")],
    ["要不要跳过小盲、大盲拿标签", "规则", "从不跳过。量过，跳一次平均少过约 0.35 个底注，最好的几种标签刚好补回来", ""],
    ["出牌的先后顺序", "模拟器", "自动排成得分最高的顺序", ""],
    ["命运之轮、节制、审判", "规则", "不买不拿，它们要靠小丑牌才有用", ""],
    ["网络看不下的情况", "规则", "牌组到 68 张就不再加牌；打巨蟒时，不许选得太少让手牌超过 8 张", ""],
    ["<b>还没有开放</b>", "", "", ""],
    ["优惠券，和要靠优惠券才能做的重掷 Boss", "", "现在不能买", ""],
]), text=True)}"""


def hardest(d):
    """每个盲注开打的局里输掉多少（几次训练平均），和最难的一关是第几个。只比开打的局够多的盲注。"""
    risk = np.mean([anatomy.hazard(t) for t in d.fights[FULL]], 0)
    met = lambda k: min(((t["ante"] == k // 3 + 1) & (t["slot"] == k % 3)).sum() for t in d.fights[FULL])
    return risk, max((k for k in range(24) if met(k) >= 200), key=lambda k: risk[k])


def reasons(d):
    chart, data = hazard_chart(d)
    why, rows, share = why_chart(d)
    mean, _ = hardest(d)
    met = lambda k: min(((t["ante"] == k // 3 + 1) & (t["slot"] == k % 3)).sum() for t in d.fights[FULL])
    hard = sorted((k for k in range(24) if met(k) >= 200), key=lambda k: -mean[k])[:3]
    name = lambda k: f"第 {k // 3 + 1} 底注{' ' * (k % 3 == 2)}{('小盲', '大盲', 'Boss')[k % 3]}"
    every = np.array([lost_kinds(t[t["won"] == 0]) for t in d.fights[FULL]])
    total = np.array([anatomy.why(t[t["won"] == 0]) for t in d.fights[FULL]]).mean(0)
    early, late = min(share), max(share)
    lost = [t[t["won"] == 0] for t in d.fights[FULL]]
    rich = np.mean([(t["cash"] >= 25).mean() for t in lost])
    weak = [a for a in share if share[a].mean(0)[0] < 0.5]
    return f"""
<h2>输在哪，为什么输</h2>
{figure("每个盲注开打的局里，有多少在这里输掉", f"{GAMES * len(d.seeds):,} 局，每个底注只算走到那里的局。", chart, data, legend([("小盲", "--s1"), ("大盲", "--s2"), ("Boss", "--s3")]))}
<p>最难过的三关是{"、".join(f"{name(k)}（输掉 {pct(mean[k])}）" for k in hard)}。</p>
<h3>是没凑出牌，还是牌不够强</h3>
<p>“大牌”指顺子、同花和更大的牌型。对每个输掉的盲注问两个问题：再多一手大牌，分数够不够？四次出牌里，有没有凑出过大牌？</p>
{figure("输掉的盲注，差在哪", "占这个底注输掉的盲注的比例，两个问题分开算。“再多一手”按这场战斗里大牌的平均得分算。", why, rows, legend([(what, c) for what, c in LOST]))}
<p>合起来看，输掉的盲注里 {pct(every.mean(0)[0])} 再多一手大牌就能过，{pct(every.mean(0)[1])} 一手大牌都没凑出来。前期多半是差一手：第 {early} 底注 {pct(share[early].mean(0)[0])} 只差一手。越往后越是分数不够，第 {late} 底注只剩 {pct(share[late].mean(0)[0])}。{f"从第 {weak[0]} 底注起，多数输掉的盲注再多一手也不够。" if weak and weak[0] > early else ""}</p>
<p>输的那一关，总分中位数只有目标分的 {pct(total[4])}，{pct(total[5])} 打到了八成以上。开打时手里还剩 {total[6]:.0f} 元（中位数），{pct(rich)} 的局剩 25 元以上，这些钱没有变成牌力。</p>"""


PROFILE = {"最高的牌型等级": ("top",), "钱（元）": ("cash",), "玻璃牌": ("m_glass",), "钢铁牌": ("m_steel",), "闪箔、镭射、多彩": ("foil", "holo", "polychrome"), "蓝封": ("Blue",), "红封、金封、紫封": ("Red", "Gold", "Purple"),
           "叠了两种以上强化的牌": ("stacked",), "最多的花色占牌组": ("suit",), "牌组张数": ("size",), "一共开过几个卡包": ("packs",), "一共刷新过几次": ("rolls",)}  # fmt: skip


def winners(d, ante=5):
    power, strength, passed, each = power_chart(d)
    weak, slot = list(anatomy.POWER)[1], 1  # 拿“够 15% 到 25%”这一档比较两个阶段
    later = np.array([own for a, (_, own, *_) in each.items() if a > 1])
    apart = np.nanmax(np.nanmax(later, 0) - np.nanmin(later, 0))  # 同一档里，第 2 底注以后各个底注最多差多少
    last = max(each)
    middle = lambda a: np.median(np.concatenate([(t["one"] / t["target"])[(t["ante"] == a) & (t["slot"] == 2)] for t in d.fights[FULL]]))
    suited = {h: np.array([anatomy.by_suit(t, ante, h) for t in d.fights[FULL]]) for h in ("Flush", "Straight")}
    slope = {h: 100 * np.array([anatomy.factors(t, ante, h)[list(anatomy.FACTORS).index("最多的花色，多 5 个百分点")] for t in d.fights[FULL]]) for h in suited}
    span = lambda x: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*interval(x)).replace("-", "−")
    loose = np.mean([(lambda s: (s < 0.3).mean())(t["suit"][(t["ante"] == ante) & (t["slot"] == 0) & (t["main"] == HANDS.index("Flush"))]) for t in d.fights[FULL]])
    chart, data, found = factor_chart(d, ante)
    ways, wins, way = route_chart(d, ante)
    (n0, _, p0), (n1, _, p1) = way[2, 0], way[2, 2]  # 有 2 张以上蓝封：顺子局，花色集中的同花局
    better = p1 - p0 > 1.96 * (p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1) ** 0.5
    ten = {h: anatomy.bare(h, 10) for h in ("Straight", "Flush")}
    x = found[ante]
    at = {k: interval(x[:, i]) for i, k in enumerate(anatomy.FACTORS)}
    level = at["最高的牌型等级，多 1 级"][0]
    here = [t[(t["ante"] == ante) & (t["slot"] == 0)] for t in d.fights[FULL]]
    groups = {f"输在第 {ante} 底注": (0, 3 * ante - 1), f"输在第 {ante + 1} 到第 8 底注": (3 * ante, 23), "通关": (24, 24)}
    inside = {g: [t[(t.end() >= low) & (t.end() <= high)] for t in here] for g, (low, high) in groups.items()}
    show = lambda k, v: pct(v) if k == "最多的花色占牌组" else f"{v:.1f}" if v >= 10 else f"{v:.2f}"
    rows = [["几局", *(f"{sum(map(len, ts)):,}" for ts in inside.values())]] + [[k, *(show(k, np.mean([sum(t[c] for c in cols).mean() for t in ts])) for ts in inside.values())] for k, cols in PROFILE.items()]
    kinds = {"顺子": ("Straight",), "同花": ("Flush",), "别的": None}
    of = lambda t, hs: np.isin(t["main"], [HANDS.index(h) for h in hs]) if hs else ~np.isin(t["main"], [HANDS.index(h) for h in ("Straight", "Flush")])
    route = []
    for name, hs in kinds.items():
        mine = [t[of(t, hs)] for t in here]
        if min(map(len, mine)) < 30:  # 太少，算不出像样的区间
            route.append([name, one(sum(map(len, mine)) / sum(map(len, here))), "", "", ""])
            continue
        rate = lambda k: "{} [{}, {}]".format(*map(pct, interval([(t.end() >= k).mean() for t in mine])))
        route.append([name, pct(sum(map(len, mine)) / sum(map(len, here))), f"{np.mean([t['top'].mean() for t in mine]):.1f}", rate(3 * ante), rate(24)])
    r = np.corrcoef(d.same)[np.triu_indices(len(d.same), 1)].mean()
    bad, chance = (d.same < 3).all(0).mean(), np.prod((d.same < 3).mean(1))
    return f"""
<h2>什么样的局走得远</h2>
<h3>等级追不追得上目标分</h3>
<p>用一个数来量牌力：开打 Boss 时，一手没有强化的顺子或同花，按当时的等级够目标分的几成。</p>
{figure("这个比例越高，Boss 越容易过", f"上一阶段和练完各 {GAMES * len(d.seeds):,} 局里的全部 Boss 战。各个底注分开的通过率在数据表里。", power, strength, legend(TWO))}
<p>从第 2 底注起，同一档里各个底注的通过率最多差 {100 * apart:.0f} 个百分点。底注越往后越难，{claim(abs(each[last][3] - each[last][4]) < 0.1, "主要是等级追不上目标分")}：这个比例的中位数，第 1 底注是 {pct(middle(1))}，第 4 底注是 {pct(middle(4))}，第 {last} 底注只剩 {pct(middle(last))}。只看这个比例，就能猜出第 {last} 底注的 Boss 大约过 {pct(each[last][4])}，实际是 {pct(each[last][3])}。</p>
<p>同样的等级，练完以后也更容易过。比如够目标分 {weak} 时，上一阶段过 {pct(passed[START][slot])}，练完过 {claim(passed[FULL][slot] > passed[START][slot] + 0.05, pct(passed[FULL][slot]))}。多出来的来自玻璃、钢铁、版本这些强化，它们能把一手大牌放大几倍，见下一节的表。</p>
<h3>别的都一样时，多一样东西能多多少机会</h3>
{figure(f"过第 {ante} 底注的机会多几个百分点", f"按第 {ante} 底注开打时的家底做逻辑回归，横线是 95% 区间。同时考虑了图里的全部因素。", chart, data)}
<p>牌型等级每多 1 级，过第 {ante} 底注的机会多 {level:.1f} 个百分点。蓝封的好处主要是升级，已经算在等级里了，所以单独那一行很小。这是从打完的局里比出来的，图里没有列的差别仍然可能混在里面；白送实验里的数字才是单独的效果，见“每样东西值多少”。</p>
<h3>通关的局，在第 {ante} 底注开打时长什么样</h3>
{table(["平均", *groups], rows)}
<h3>主打顺子还是同花</h3>
<p>按第 {ante} 底注开打时等级最高的牌型来分：</p>
{table(["主牌型", "占多少局", "平均几级", f"过第 {ante} 底注", "通关"], route)}
<p>同样的等级，顺子的分高得多：10 级时一手没有强化的顺子约 {about(ten["Straight"])} 分，同花约 {about(ten["Flush"])} 分，因为土星每级加的筹码和倍率比木星多。所以它多数时候选顺子。但是手里有蓝封以后，情况就不一样了：</p>
{figure(f"第 {ante} 底注开打时有几张蓝封、主打什么，最后通关多少", f"{GAMES * len(d.seeds):,} 局里走到第 {ante} 底注的局。花色集中是指最多的花色占牌组 34% 以上。", ways, wins, legend([(k, c) for k, c in zip(anatomy.ROUTES, ("--s1", "--s2", "--s3"))]))}
<p>没有蓝封时，主打同花的局通关只有 {one(way[0, 1, 2])}，主打顺子是 {one(way[0, 0, 2])}。有 2 张以上蓝封、花色又集中的同花局，通关 {pct(p1)}{f"，比顺子局的 {pct(p0)} 还高" if better else f"，和顺子局的 {pct(p0)} 看不出差别"}。这和你的打法一致：先有蓝封，再成套地改花色，同花才划算。拿得到蓝封的局往往也更有钱，所以差距不全是蓝封带来的。</p>
<p><b>{claim(above(slope["Flush"]) and not above(slope["Straight"]), "主打同花时，花色集中很要紧；主打顺子时看不出作用。")}</b>按最多的花色占牌组多少来分，过第 {ante} 底注的比例：</p>
{table(["最多的花色占牌组", *anatomy.SUITED, "别的都一样，每多 5 个百分点"], [[name, *("{} [{}, {}]".format(*map(pct, interval(c))) for c in suited[h].T), span(slope[h])] for name, h in (("主打同花", "Flush"), ("主打顺子", "Straight"))])}
<p>这条路它还没走完：主打同花的局里，有 {pct(loose)} 到第 {ante} 底注时最多的花色还不到三成。</p>
<h3>运气占多少</h3>
<p>{len(d.same)} 个练完的策略各打一遍同样的 {d.same.shape[1]:,} 个开局，过几个底注的相关系数是 {r:.2f}。也就是说，结果的差别里约 {pct(r)} 由开局决定（发什么牌、店里卖什么）；其余来自打法的差别，和一步不同以后牌局走向的变化。{len(d.same)} 个策略都没过第 3 底注的开局占 {pct(bad)}，如果开局不起作用，只会有 {one(chance)}。</p>"""


def views(d):
    stacked = {w: d.worth(f"{STACKS[0]}：{w}")[0].mean() for w in WAYS}
    n, kept = d.trip[FULL], lambda name: (d.kept(name, "starts"), d.kept(name))
    stick = lambda t: (lambda k: d.whole(FULL, "onto", t, "hit") / max(k, 1))(d.whole(FULL, "onto", t, "times"))
    chance = lambda t: d.whole(FULL, "onto", t, "luck") / max(d.whole(FULL, "onto", t, "times"), 1)
    opened = d.whole(FULL, "buy", "standard") / n[1, "start"]
    four = "4 张 2 带蓝封"
    return f"""
<h2>你的五点看法，逐条核对</h2>
{table(["你的看法", "我查到的", "改了什么", "练完以后"], [
    ["1. 标准包被低估，里面的闪箔、镭射、多彩和别的蜡封，价值还没学到",
     "大多数强化它估得差不多，黄金牌、金封、幸运牌低估最多。真正的漏洞是：会估价的是出牌网络，挑牌的是商店网络，看不到估价",
     "商店能看到包里每张牌加进牌组以后，价值头会涨多少；练习局里多送这些牌",
     f"平均每局开 {opened:.1f} 个标准包，加入 {d.whole(FULL, 'added') / n[1, 'start']:.1f} 张牌。标准包和幻灵包都不给开，会少过 {(d.p[FULL] - d.p[NO_CARDS])[:, -1].mean():.2f} 个底注"],
    ["2. 价值看局面：早期拿到一张强牌，可以反复强化，再复制",
     f"同样三种强化，分给三张牌值 {stacked[WAYS[0]]:.2f} 个底注，叠在一张上再复制成 4 张值 {stacked[WAYS[3]]:.2f} 个",
     "送“强牌”（一张叠两三种强化，有的已经复制了几张），并示范拿死神抄强牌",
     f"死神和神秘生物抄的牌里，{pct(star(d))} 叠了两种以上强化，上一阶段是 {pct(star(d, START))}"],
    ["3. 蓝封只为最后一击准备，而且最后一击要用主力牌型",
     "我的第一版规则留得太早，只有 1 张时反而少过 0.19 个底注。照你说的改过以后，1 张、2 张、4 张都不亏了",
     "开头 30 次更新照改过的规则示范，之后放手",
     f"开局送 4 张蓝封时，每个打过的盲注留住 {kept(four)[0]:.2f} → {kept(four)[1]:.2f} 张。普通开局从第 4 底注起，留着蓝封过关时，最后一击有 {pct(np.mean([h['main'] for h in d.strikes]))} 是主力牌型"],
    ["4. 出牌、弃牌已经成了固定习惯，要加随机性",
     "习惯确实很固定。但压平到成绩掉了 0.7 个底注，“拿多余的出牌找蓝封”这一招每 100 局也只多试出不到 1 次",
     "开头把打分压平到六成，和示范一起用",
     f"和第 1、2、3、5 点合在一起，比旧配方{verdict(together(d))}"],
    ["5. 强化放在哪种牌上，估计没学到规律",
     "你说得对。4 张玻璃牌贴在 8 上多过 0.91 个底注，贴在 2 上只有 0.33，紫封正好反过来；但是价值头给每种贴法估的数都一样，只能随便贴。叠加它倒是会一部分",
     "练习局把强化集中贴在一类牌上，好坏才分得开；网络能看到每张强化牌的点数能凑几种顺子、值多少筹码",
     f"价值头现在以为，4 张玻璃牌贴在 8 上比贴在 2 上{learned(d, '玻璃')}。手里有带蜡封或版本的牌时，{pct(stick('c_justice'))} 的正义贴在它身上，随便贴是 {pct(chance('c_justice'))}"],
], text=True)}
<p>每一条是怎么查的，都记在训练更新记录里（第 13 到 20 条）。</p>"""


def trained(d):
    legs = d.cfg[d.seeds[0]]
    first, last = legs[0], legs[-1]
    rows = {k: np.mean([r[k]["rows"] for run in d.logs for r in run]) for k in ("play", "shop")}
    free, updates = np.mean([r["shop"]["free"] for run in d.logs for r in run]), len(d.logs[0])
    w, games = worths(last["curve"], 8), last["games"] + last["gift"]
    clock = np.mean([sum(run[k]["seconds"] for k in (np.cumsum([c["updates"] for c in cfg]) - 1)) for run, cfg in zip(d.logs, d.cfg.values())]) / 60
    at, runs = [u for u, _ in d.curve[0]], np.array([[p for _, p in run] for run in d.curve])  # 训练 × 评估 × 底注
    mean = runs.mean(0)
    keep = [3, 4, 5]
    top = np.ceil(mean[:, keep].max() * 10) / 10
    chart = lines(at, [(f"过第 {k + 1} 底注", mean[:, k], c) for k, c in zip(keep, ("--s1", "--s2", "--s3"))], 0, top, np.arange(0, top + 0.001, 0.1), np.arange(0, at[-1] + 1, 100), lambda v, exact=False: one(v) if exact else pct(v), lambda v: f"{v:.0f}", "训练过程中过各底注的比例", note="更新次数")
    data = table(["更新次数", *ANTE, "平均过几个"], [[u, *map(one, r), f"{sum(r):.2f}"] for u, r in zip(at, mean)])
    total = runs.sum(2).mean(0)
    rising = total[-3:].mean() > total[-6:-3].mean() + 0.02
    lesson = ["照蓝封规则示范", "照“拿死神抄强牌”的规则示范"]
    return f"""
<h2>怎么训练的</h2>
<p>从上一阶段的 {len(d.seeds)} 个策略出发，各自独立地练一次，互不影响。两个网络一起更新，都不冻结，每局都从第 1 底注打到输或者通关。</p>
{table(["", "出牌网络", "商店网络"], [
    ["这一阶段新加的输入", "每张牌的版本和蜡封；这样过关能留住几张蓝封；每张强化牌的点数能凑几种顺子、值多少筹码", "各种版本和蜡封有几张；标准包里每张牌加进牌组后，价值头会涨多少"],
    ["这一阶段新开放的动作", "没有", "开标准包、幻灵包，挑里面的牌"],
    ["每次更新用多少样本", f"{games} 局，约 {about(rows['play'])} 次决策", f"同一批对局，约 {about(rows['shop'])} 次决策，其中 {about(free)} 次真的有得选"],
    ["一次训练合计", f"{updates} 次更新，约 {updates * games:,} 局，{rows['play'] * updates / 1e4:.0f} 万次决策，{clock:.0f} 分钟（两个训练并行）", f"{rows['shop'] * updates / 1e4:.0f} 万次决策"],
], text=True)}
<p><b>奖励没有变。</b>每过一个底注的 Boss 给一次分，越往后越多，过全部 8 个底注正好得 1 分。存蓝封、改牌组都不单独给分：</p>
{table(["过了", *ANTE], [["得分", *(f"{x:.3f}" for x in w)], ["是第 1 底注的几倍", *(f"{x / w[0]:.0f}" for x in w)]])}
<p><b>为什么没有给“改牌组”专门设奖励？</b>价值头随时在估计过每个底注的机会。改好一张牌的当场，这个估计变大了，就是给这一步的奖励。以前它估不准，是因为没见过改造好的牌组，所以要造出来给它看。现在多数强化估得差不多了，但有两样还估不准：有蓝封时集中花色，和强化贴在哪张牌上。这两样就等于没有奖励。</p>
<h3>怎么采样</h3>
<ul>
<li><b>{last["games"]} 局普通开局。</b>两个网络用当前版本一起打，动作按概率抽。</li>
<li><b>{last["gift"]} 局开局就送一副随机改过的牌组。</b>从轻微到极端都有：换花色、蓝封、别的蜡封、玻璃和钢铁、闪箔镭射多彩、强牌、少几张牌、多几元。只改开局，之后照常打，所以等级和钱都是自己长出来的，和牌组对得上。</li>
<li><b>一直保持 {last["flow"]:,} 局同时在打。</b>打完一局马上补一局，显卡不用等。</li>
</ul>
<h3>怎么教它从来不试的打法</h3>
<p>分两段练，每段开头 {first["teach"]} 次更新跟着手写规则学一招，力度逐步减到 0，之后留不留由输赢决定：</p>
{table(["", "更新次数", "开头教什么", "另外"], [[f"第 {i + 1} 段", c["updates"], lesson[c.get("topic") == "copy"] if c["teach"] else "不教", f"开头把打分压平到 {c['soft']:g} 倍，让练熟的动作让出一点机会" if c["soft"] < 1 else "多送强牌和死神" if c["recipe"] == 3 else ""] for i, c in enumerate(legs)], text=True)}
<p>教的时候还要告诉它什么时候<b>不</b>该用。第一次试的时候漏了这一点，没有蓝封的局面也学着先不过关，普通开局反而从 3.08 个底注掉到 2.81 个。</p>
{figure("训练过程中过各底注的比例", f"{len(d.seeds)} 次训练的平均，每个点打同一份 2,048 局普通开局。", chart, data, legend([(f"过第 {k + 1} 底注", c) for k, c in zip(keep, ("--s1", "--s2", "--s3"))], "bar"))}
<p>最后几次评估{"还在往上走，再多练可能还有提高" if rising else "基本走平，再多练的好处不大"}。</p>
{fold(f"{len(d.seeds)} 次训练分开看", table(["训练", "起点", *(f"过第 {a} 底注" for a in ANTES), "平均过几个"], [[f"{i + 1}（编号 {s}）", d.starts[s], *map(one, d.p[FULL][i, :8]), f"{d.p[START][i, 8]:.2f} → {d.p[FULL][i, 8]:.2f}"] for i, s in enumerate(d.seeds)]))}"""


def results(d):
    chart, data = antes_chart(d)
    out = {n: ends(d, n) for n in (START, FULL)}
    where = lambda n: [one(out[n][3 * (a - 1) : 3 * a].sum()) for a in ANTES] + [f"{out[n][24]:.2%}"]
    boss = sum(out[FULL][2:24:3]) / (1 - out[FULL][24])
    ghost, packs = (d.p[FULL][:, 8] - d.p[n][:, 8] for n in (NO_GHOST, NO_CARDS))
    left = (d.p[NO_CARDS] - d.p[START])[:, 8]
    return f"""
<h2>打到了哪里</h2>
{figure("过每个底注的局占全部开局的比例", f"{GAMES * len(d.seeds):,} 个没用过的开局，{len(d.seeds)} 次训练各打自己的 {GAMES:,} 个。", chart, data, legend(TWO))}
{table(["输在哪个底注（占全部开局）", *ANTE, "通关"], [[label, *where(n)] for n, (label, _) in zip((START, FULL), TWO)])}
<p>练完以后，输掉的局里有 {pct(boss)} 输在 Boss 盲注，其余输在小盲和大盲。</p>
<h3>提高来自新的牌源，还是打法？</h3>
<p>同一个练完的策略，只是商店里看不到这些包，再打一遍：</p>
{table(["商店", "平均过几个底注", "和都给开比"], [["标准包、幻灵包都给开", f"{d.p[FULL][:, 8].mean():.2f}", ""], ["不给开幻灵包", f"{d.p[NO_GHOST][:, 8].mean():.2f}", gap(-ghost)], ["两种都不给开", f"{d.p[NO_CARDS][:, 8].mean():.2f}", gap(-packs)]])}
<p>两种包合起来值 {gap(packs)} 个底注。都不给开时，练完的策略仍比上一阶段{verdict(left)}，这部分来自打法和怎么花钱。</p>"""


def decks(d):
    chart, rows, antes = deck_chart(d)
    n, late = d.trip[FULL], far(d)
    old = far(d, START, 100)
    points = [a for a in (3, 5, late) if a <= late]
    cell = lambda key, a: f"{d.per(START, a, key):.2f} → {d.per(FULL, a, key):.2f}" if a <= old else f"{d.per(FULL, a, key):.2f}"
    share = lambda name, a: d.per(name, a, "suit")
    blue = lambda a: d.per(FULL, a, ("raised", "blue"))
    up = sum(d.per(FULL, late, ("raised", k)) for k in RAISED)
    places, value = place_table(d)
    told, real = ([f(value[k, "4 张 8"]) - f(value[k, "4 张 2"]) for k in ("玻璃", "多彩")] for f in (lambda v: v[1], lambda v: v[0].mean()))
    have, clear = ([fate(n, 5, g)[0] * (fate(n, 5, g)[2] if won else 1) for g in ("没有蓝封", "1 张蓝封", "2 张以上蓝封")] for won in (False, True))
    owned = lambda x: 1 - x[0] / max(sum(x), 1)
    return f"""
<h2>牌组怎么变</h2>
{figure("开打每个底注时，牌组里平均有几张强牌", f"{REPLAYED * len(d.seeds):,} 局普通开局逐步重放。走到后面底注的局越来越少，最右边的点误差较大。", chart, table(["", *(f"第 {a} 底注" for a in antes)], [[name, *(f"{x:.2f}" for x in v)] for name, v, _ in rows]), legend([(name, c) for name, _, c in rows], "bar"))}
{table(["平均几张，上一阶段 → 练完", *(f"第 {a} 底注" for a in points)], [[name, *(cell(key, a) for a in points)] for key, name in MARKS.items()] + [["最多的花色占牌组", *(f"{pct(share(START, a))} → {pct(share(FULL, a))}" if a <= old else pct(share(FULL, a)) for a in points)], ["牌组张数", *(f"{d.per(START, a, 'size'):.1f} → {d.per(FULL, a, 'size'):.1f}" if a <= old else f"{d.per(FULL, a, 'size'):.1f}" for a in points)]])}
<ul>
<li><b>花色{"仍然没有集中" if share(FULL, late) < 0.33 else "只集中了一点"}。</b>到第 {late} 底注，最多的花色占牌组 {pct(share(FULL, late))}，开局是 25%。没有蓝封时，一张换花色的塔罗牌值不到它的价钱，单独试过“见到就拿”，反而少过 0.11 个底注；有蓝封时才划算，见“成套改牌组”。</li>
<li><b>蓝封给的升级{"还不多" if blue(late) < 0.25 * up else "不少"}。</b>第 {late} 底注平均升 {up:.1f} 级，蓝封给 {blue(late):.1f} 级，天体包给 {d.per(FULL, late, ("raised", "pack")):.1f} 级。第 3 底注，蓝封只给 {blue(3):.1f} 级。</li>
<li><b>复制。</b>平均每局用死神和神秘生物 {sum(d.whole(FULL, "copy", c) for c in ("c_death", "c_cryptid")) / n[1, "start"]:.1f} 次，抄的牌里 {pct(star(d))} 叠了两种以上强化，上一阶段是 {pct(star(d, START))}。</li>
</ul>
<h3>强化贴在哪张牌上</h3>
<p>先看贴在哪值钱。开局送 4 张同一种强化的牌，只换贴在哪几张上，每格 {512 * len(d.tested):,} 局：</p>
{places}
<p>打出时生效的强化，贴在 8 上比贴在 2 上值钱，因为 8 能凑进更多顺子；紫封要靠弃牌，贴在小牌上不吃亏。价值头{"已经看得出这种差别" if min(told) > 0.1 else "只看出一部分差别" if max(told) > 0.1 else "还看不出这种差别"}：同样 4 张贴在 8 上和贴在 2 上，它估的差是玻璃 {plus(told[0])}、多彩 {plus(told[1])}，实际是 {plus(real[0])}、{plus(real[1])}。</p>
<p>再看它自己贴在哪。普通开局里，开打每个底注时牌组里的玻璃牌和钢铁牌：</p>
{rank_table(d)}
<p>手里正好有带版本或蜡封、又还没强化过的牌时，有没有贴到它身上：</p>
{html(layers(n))}
<h3>拿到蓝封、强牌的局，走得更远吗</h3>
<p>全部是普通开局，按开打第 3、第 5 底注时牌组里有什么来分。强牌是叠了两种以上强化的牌：</p>
{html(fortunes(n))}
<p>走到第 5 底注的局里，{pct(owned(have))} 已经有蓝封；后来通关的局里，这个比例是 {pct(owned(clear))}。这只是把几类局放在一起比：拿得到这些牌的局往往也更有钱，差距不全是这些牌带来的。单独的效果要看后面白送牌组的实验。</p>
{fold("死神、神秘生物抄了什么牌", html(copies(n)))}
{fold("升级从哪来", html(raised(n)))}"""


def thin(d):
    """删牌值多少，它用不用倒吊人。"""
    fewer, glass = (d.price["runs"][k] for k in ("牌组少 2 张牌", "1 张玻璃牌"))
    used, got, seen = sum(d.whole(FULL, "used", "c_hanged_man", w) for w in ("hand", "shop", "pack")), d.whole(FULL, "got", "c_hanged_man"), d.whole(FULL, "seen", "c_hanged_man")
    return f"少 2 张没用的牌值 {fewer[0]:.2f} 个底注，一张玻璃牌值 {glass[0]:.2f} 个。能删 2 张牌的倒吊人，它见到时有 {pct(got / max(seen, 1))} 会拿，平均每局用 {used / d.trip[FULL][1, 'start']:.2f} 张。"


def values(d):
    chart, data, value = cards_chart(d)
    stack, table2, _ = stack_chart(d)
    miss = sorted(value, key=lambda k: value[k][1] - value[k][0].mean())
    order = sorted(value, key=lambda k: -value[k][0].mean())
    clear = [k for k in miss if value[k][0].mean() - value[k][1] > 0.2][:3]
    dear = [f"{k}（以为 {plus(value[k][1])}，实际 {plus(value[k][0].mean())}）" for k in reversed(miss) if value[k][1] - value[k][0].mean() > 0.25][:3]
    was, now = d.price["starts"], d.price["runs"]
    cost = lambda x: "{}&nbsp;±{:.2f}".format(plus(x[0]), x[1])
    blue, cash = now["1 张蓝封"][0], now["开局多 4 元"][0]
    blued, plain = (d.steps["实际"][f"{w}，换花色头 6 张"] for w in ("有蓝封", "没有蓝封"))
    return f"""
<h2>每样东西值多少</h2>
<h3>价目表</h3>
<p>开局送一副随机改过的牌组，{len(d.tested)} 个策略各打同样的 {special.GAMES:,} 局，再估每样东西平均值几个底注。它默认多一张和多两张一样值钱，所以只是平均单价：</p>
{table(["牌组里有什么", "上一阶段，多过几个底注", "练完"], [[k, cost(was[k]), cost(now[k])] for k in now])}
<p>1 张蓝封大约相当于开局多 {4 * blue / cash:.0f} 元。{claim(blued[0] - blued[1] > plain[0] + plain[1], "改花色和蓝封互相加成")}，头几张最明显：有蓝封时，头 6 张里每换 3 张值 {blued[0]:.2f} 个底注，没有蓝封时只值 {plain[0]:.2f}。这和你的打法一致。{thin(d)}</p>
<h3>随机挑 4 张换成同一种</h3>
<p>开局随机挑 4 张牌换成同一种，其他都不变，看平均能多过几个底注。橙色小点是价值头自己估的，离得远就是还没学准。</p>
{figure("送随机 4 张强化牌值多少", f"每种 {512 * len(d.tested):,} 局，横线是 95% 区间。", chart, data, legend([("实际多过几个底注", "--s1"), ("价值头以为", "--s2")], "dot"))}
<p>最值钱的是{"、".join(order[:3])}。{f"现在低估最多的是{'、'.join(clear)}。" if clear else ""}{f"高估最多的是{'、'.join(dear)}，挑牌时会偏向它们。" if dear else ""}{"" if clear or dear else "现在各种强化它都估得差不多了。"}</p>
<h3>叠起来，再复制</h3>
{figure("同样三种强化，叠起来再复制值多少", f"平均多过几个底注，每根柱子 {512 * len(d.tested):,} 局。牌组总是 52 张。", stack, table2, legend([(k, c) for k, c in zip(STACKS, ("--s1", "--s2", "--s3"))]))}
<p>几种强化是互相乘的，所以叠在一张牌上再复制，远比分给几张牌值钱。这就是你说的“一张牌被强化了很多次，复制的时候价值更大”。</p>"""


def sealed(d):
    rows = []
    for name in BLUE:
        old, new = d.sent(name, "starts"), d.sent(name)
        rule = lambda w: d.sent(name + RULE, w) - d.sent(name, w)
        rows.append([name.replace(" 2 带蓝封", "蓝封").replace("2 张方片 2 和 3 带蓝封", "2 张蓝封"), plus(old.mean()), plus(new.mean()), gap(new - old), f"{d.kept(name, 'starts'):.2f} → {d.kept(name):.2f}", f"{plus(rule('starts').mean())} → {plus(rule('runs').mean())}"])
    chart, data, _ = special_chart(d)
    top = lambda name, which: np.mean([(np.array(d.blue[r][name]["stage"]) == 24).mean() for r in d.of[which]])
    copy = [[name.replace("，", "加 "), *(f"{plus(d.sent(k, w).mean())}（{one(top(k, w))}）" for k, w in ((name, "starts"), (name, "runs"), (name + gifts.COPY, "runs"))), gap(d.sent(name) - d.sent(name, "starts"))] for name in gifts.DEATHS]
    rest = np.mean([d.sent(name + gifts.COPY).mean() - d.sent(name).mean() for name in gifts.DEATHS])
    return f"""
<h2>蓝封、死神和别的特殊牌组</h2>
<p>普通开局很少能拿到蓝封，所以单独看拿到以后会不会用。开局就送，然后照常打，看比不送平均多过几个底注：</p>
{table(["开局送", "上一阶段多过", "练完多过", "变化", "每盲留住几张", "套手写规则还能加"], rows)}
<p>最后一列是还没学会的部分：手写规则就是你说的办法，等主力牌型的最后一击准备好，再弃牌、拿多余的出牌去找蓝封。{"现在套上规则几乎不加分，说明这一招已经学会了。" if max(d.sent(name + RULE).mean() - d.sent(name).mean() for name in BLUE) < 0.15 else ""}</p>
<p>普通开局里有蓝封时，每个打过的盲注平均留住其中的 {pct(held(d))}。</p>
{seeking(d)}
<h3>会不会拿死神去复制</h3>
<p>死神把一张牌变成另一张牌的复制品。开局送一张好牌和几张死神，看比什么都不送平均多过几个底注，括号里是通关的比例。强牌是一张叠了钢铁、多彩、红封的黑桃 8：</p>
{table(["开局送", "上一阶段", "练完", "练完再套手写规则", "练完比上一阶段"], copy)}
<p>手写规则是死神留着，好牌一进手就抄。{f"套上以后平均还能多过 {rest:.2f} 个底注，这部分还没学完。" if rest > 0.1 else "套上以后几乎不加分，说明已经学会了。"}</p>
<h3>各种特殊牌组</h3>
{figure("拿到特殊牌组时，平均过几个底注", "同一批训练时没见过的随机牌组，灰点是上一阶段，蓝点是练完。", chart, data, legend(TWO, "dot"))}"""


def seeking(d):
    """手里有了必过的牌以后，它怎么找蓝封，找得值不值。"""
    x = {k: np.array([h[k] for h in d.strikes]) for k in d.strikes[0]}
    row = lambda name, k, show: [name, *map(show, x[k]), show(x[k].mean())]
    two = "{:.2f}".format
    return f"""
<h3>准备好最后一击以后，它怎么打</h3>
<p>你说过，蓝封要等最后一击准备好了再找。这里把“手里第一次有了一定能过关的牌”当作准备好，数了确认局里 {x["cases"].sum():,.0f} 个还有蓝封可找的盲注：</p>
{table(["平均每个盲注", *(f"第 {i} 次训练" for i in range(1, len(d.seeds) + 1)), "平均"], [
    row("当场打完，最多能留住几张蓝封", "now", two), row("它继续找，最后留住几张", "kept", two), row("换到几张星球牌", "got", two), row("为此多弃几次牌", "discards", two),
    row("为此多打几手小牌", "plays", two), row("找坏了，留住的比当场还少", "less", one), row("最后没过关", "lost", one),
    row("第 4 底注起，留着蓝封过关时，最后一击是主力牌型", "main", pct)])}
<p>{claim((x["kept"] > x["now"]).all(), "继续找是划算的")}：留住的蓝封比当场打完多 {pct(x["kept"].mean() / x["now"].mean() - 1)}，找坏了的只占 {one(x["less"].mean())}。星球牌比留住的蓝封少一点，因为消耗牌只有两个空位，占满了就拿不到。几次训练学到的程度不一样：愿意拿多余的出牌去找的，占 {pct(x["tries"].min())} 到 {pct(x["tries"].max())}。</p>
<p>{claim(x["main"].min() > 0.75, "最后一击大多是主力牌型")}（第 4 底注起 {pct(x["main"].mean())}），蓝封升的就是它。前 3 个底注主力还没定下来，这里不算。</p>
<p>也有副作用。牌组里已经没有蓝封、黄金牌和金封可找，它有时还是先打一手小牌，平均每局 {two(x["idle"].min())} 到 {two(x["idle"].max())} 次，每次少赚 1 元。代价很小，回放第 6 局第 189 步就是一例。</p>"""


def early(d):
    """什么时候多开一个标准包划算：按量出来的结果说成一段话。"""
    say = lambda x: ("开比不开好" if above(x) else "开了会亏" if above(-x) else "开和不开看不出差别") + f"（{gap(x)}）"
    later, rich, poor = (say(d.fork(k)) for k in ("第 3 底注以后", "前两个底注，开完还剩 5 元以上", "前两个底注，开完剩不到 5 元"))
    own = d.p[NO_GHOST][:, -1] - d.p[NO_CARDS][:, -1]
    cash = d.price["runs"]["开局多 4 元"][0]
    return f"""<p>第 3 底注以后，{later}。前两个底注，开完还剩 5 元以上，{rich}；剩不到 5 元，{poor}。</p>
<p>这里量的是<b>在它自己开的之外，再多开一个</b>。它自己挑时机开的那些{"是赚的" if above(own) else "，也看不出赚"}：两种包都不给开，比只不给开幻灵包少过 {own.mean():.2f} 个底注（±{half(own)[1]:.2f}）。多开不划算，主要因为钱也值钱：开局多 4 元平均值 {cash:.2f} 个底注，4 元标准包里最好的那张牌约值 0.18 个。</p>"""


def packs(d):
    n = d.trip[FULL]
    share = lambda k: d.whole(FULL, "take", k) / max(d.whole(FULL, "offer", k), 1)
    each = lambda *k: d.whole(FULL, *k) / n[1, "start"]
    fire, burnt = (sum(v for k, v in d.acts.items() if k.startswith("火祭 后期") and k.endswith(e)) for e in ("后期", "烧掉强化"))
    tell, many = lambda k: (d.fire[k].mean(), spread(d.fire[k])), "手里有 2 张以上"
    want = sorted((k for k in GHOST_NAME if d.whole(FULL, "ghost", "seen", k) > 50), key=lambda k: -d.whole(FULL, "ghost", "got", k) / d.whole(FULL, "ghost", "seen", k))
    return f"""
<h2>标准包和幻灵包</h2>
<p>平均每局见到 {each("offer", "standard"):.1f} 个标准包，开 {each("take", "standard"):.1f} 个（{pct(share("standard"))}）；见到 {each("offer", "spectral"):.2f} 个幻灵包，开 {each("take", "spectral"):.2f} 个（{pct(share("spectral"))}）。</p>
{html(added(n))}
<h3>什么时候开标准包划算</h3>
<p>在同一家店里，东西买完、正要离开的时候，开一个和不开各走一次，后面都由同一个策略自己打：</p>
{fork_table(d)}
{early(d)}
{fold("每种幻灵牌见到几次、拿下多少", html(ghosts(n)))}
<p>幻灵包里它最愿意拿的是{"、".join(GHOST_NAME[k].split("（")[0] for k in want[:3])}，最不愿意拿的是{"、".join(GHOST_NAME[k].split("（")[0] for k in want[:-3:-1])}。</p>
<p>火祭随机毁掉 5 张手牌，换 20 元。商店网络挑它时看不到哪些牌会被毁，第 5 底注以后拿的，{pct(burnt / max(fire, 1e-9))} 至少毁掉一张带强化、版本或蜡封的牌。我怀疑这是失误，就让一个策略在要拿火祭的 {len(d.fire["全部"]):,} 个局面，分别拿它和改拿第二选择再往后打：{claim(tell("全部")[0] > tell("全部")[1], f"拿火祭多过 {tell('全部')[0]:.2f} ±{tell('全部')[1]:.2f} 个底注")}，手里已经有 2 张以上这种牌时也{claim(tell(many)[0] > tell(many)[1], f"多过 {tell(many)[0]:.2f} ±{tell(many)[1]:.2f} 个")}。所以平均来说，见到就拿是对的。</p>"""


BUILD = {"换花色：星星、月亮、太阳、世界": ("c_star", "c_moon", "c_sun", "c_world"), "改点数：力量": ("c_strength",), "删牌：倒吊人": ("c_hanged_man",), "复制：死神": ("c_death",)}
SEALED_SUIT = "有蓝封，一种花色 18 张以上"


def building_words(d):
    """结论里的那一条。"""
    real, told = (d.steps[w]["有蓝封，换花色头 6 张"][0] for w in ("实际", "它以为"))
    best = d.late[FULL][d.late[FULL][:, 0] > 0][:, 4]
    return f"通关的局 {pct((best == HANDS.index('Straight')).mean())} 靠顺子，没有四条。花色集中的牌组送给它会用，自己不会造；点数集中的送给它也不会用。最具体的漏洞是有了蓝封不去集中花色：这时一张换花色的塔罗牌值 {real:.2f} 个底注，价值头只估了 {told:.2f}。"


def building(d):
    """有没有成套地改牌组：通关靠什么牌型，换花色、改点数、删牌的塔罗牌拿不拿，后期牌组什么样，送改好的牌组会不会用。"""
    old, new = ({c: x[:, i] for i, c in enumerate(anatomy.LATE)} for x in (d.late[START], d.late[FULL]))
    top = {h: (new["best"][new["won"] > 0] == HANDS.index(h)).mean() for h in ("Straight", "Flush", "Four of a Kind")}
    seen, got = (lambda n, ts, what=what: sum(d.whole(n, what, t) for t in ts) for what in ("seen", "got"))
    rate = lambda n, ts: got(n, ts) / max(seen(n, ts), 1)
    long = lambda what, ts: sum(d.trip[FULL][a, what, t] / max(d.trip[FULL][a, "start"], 1) for a in ANTES for t in ts)  # 一路打到第 8 底注，会见到、拿到几张
    suits, thin_ = BUILD["换花色：星星、月亮、太阳、世界"], BUILD["删牌：倒吊人"]
    each, cut = long("seen", suits) / 4, long("seen", thin_)
    rows = [("最多的花色占牌组", "suit", pct, lambda v: v), ("最多的花色超过一半的局", "suit", one, lambda v: v > 0.5), ("最多的点数有几张", "rank", "{:.1f}".format, lambda v: v), ("一种点数 8 张以上的局", "rank", one, lambda v: v >= 8), ("牌组几张", "size", "{:.1f}".format, lambda v: v), ("牌组不到 45 张的局", "size", one, lambda v: v < 45)]
    groups = d.alone | {SEALED_SUIT + "（可能还有别的强化）": d.kinds[SEALED_SUIT]}
    antes = lambda on, which: np.mean([won(np.asarray(d.special[r]["stage"])[on]) for r in d.of[which]], 0)  # 每局平均过几个底注
    clear = lambda on, which: np.mean([(np.asarray(d.special[r]["stage"])[on] == 24).mean() for r in d.of[which]])
    share = lambda on, which, h: (lambda n: n[HANDS.index(h)] / n.sum())(sum(np.asarray(d.special[r]["hands"])[on].sum(0) for r in d.of[which]))
    usual = {w: [share(on, w, h) for on, h in zip(groups.values(), ("Flush", "Flush", "Four of a Kind", "Flush"))] for w in d.of}
    real, told = d.steps["实际"], d.steps["它以为"]
    three = d.price["runs"]["开局多 4 元"][0] * 3 / 4
    bare, blue = d.pushed[:, 2].sum() / d.pushed[:, 1].sum(), d.pushed[:, 4].sum() / d.pushed[:, 3].sum()  # 没有蓝封、有蓝封时，换花色的塔罗牌拿几成
    key, late_key = "有蓝封，换花色头 6 张", "没有蓝封，换花色 6 张以后"
    same = [d.seeds.index(s) for s in d.tested]  # 送牌组的实验只有这几次训练，普通开局也只取它们
    before, whole = (d.p[n][same].mean(0) for n in (START, FULL))
    suit, thin, rank, both = groups.values()
    lines = [(k, k + ("，每 3 张" if "花色" in k else "，每 2 张" if "删牌" in k else "，每多 2 张")) for k in list(real)[:7]]
    return f"""
<h2>成套改牌组：花色会用不会造，点数还不会用</h2>
<p>你判断它没有学到持续改花色、改点数、删牌的好处，高分几乎全靠顺子。{claim(top["Straight"] > 0.75 and top["Four of a Kind"] < 0.02, "数据支持这个判断")}。</p>
<p><b>通关靠顺子。</b>通关的 {int(new["won"].sum()):,} 局里，第 8 底注最大的一手 {pct(top["Straight"])} 是顺子，{pct(top["Flush"])} 是同花，四条{" 1 局都没有" if top["Four of a Kind"] == 0 else f"占 {one(top['Four of a Kind'])}"}。</p>
<p><b>改牌组的塔罗牌，大多不拿。</b>{claim(rate(FULL, suits) < 0.2, f"换花色的只拿 {pct(rate(FULL, suits))}")}，几乎没有学会；删牌的多拿了一些；复制学到得最多，因为专门示范过。</p>
{table(["货架上和塔罗包里", "平均每局见到几次", "上一阶段拿下", "练完拿下"], [[k, f"{seen(FULL, ts) / d.trip[FULL][1, 'start']:.1f}", pct(rate(START, ts)), pct(rate(FULL, ts))] for k, ts in BUILD.items()])}
<p><b>所以后期的牌组，和开局差别不大。</b>开局每种花色占 25%，每种点数 4 张，一共 52 张：</p>
{table(["开打第 8 底注时", f"上一阶段（{len(old['won']):,} 局）", f"练完（{len(new['won']):,} 局）", "其中通关的"], [[name, *(show(f(x).mean()) for x in (old[k], new[k], new[k][new["won"] > 0]))] for name, k, show, f in rows])}
<h3>直接送它改好的牌组，它会不会用</h3>
<p>前三种只有这一种改动，别的什么都没送：</p>
{table(["开局送的牌组", "几局", "上一阶段平均过几个底注", "练完", "练完通关", "对应的牌型占出牌"], [["普通牌组", f"{d.games * len(same):,}", f"{before[8]:.2f}", f"{whole[8]:.2f}", one(whole[7]), ""]] + [[k, f"{int(on.sum()) * len(d.tested):,}", f"{antes(on, 'starts').mean():.2f}", gap(antes(on, "runs")[None]).lstrip("+"), one(clear(on, "runs")), f"{h} {pct(a)} → {pct(b)}"] for (k, on), h, a, b in zip(groups.items(), ("同花", "同花", "四条", "同花"), usual["starts"], usual["runs"])])}
<ul>
<li><b>花色：会用。</b>花色集中以后，{claim(usual["runs"][0] - usual["starts"][0] > 0.1, f"同花从 {pct(usual['starts'][0])} 涨到 {pct(usual['runs'][0])}")}，成绩{claim(antes(suit, "runs").mean() - whole[8] > 0.3, "比普通牌组好")}。再有蓝封，通关能到 {pct(clear(both, "runs"))}。</li>
<li><b>点数：还不会用。</b>一种点数有 8 张以上，{claim(abs(usual["runs"][2] - usual["starts"][2]) < 0.03, f"四条还是只占 {pct(usual['runs'][2])}")}，成绩{claim(abs(antes(rank, "runs").mean() - whole[8]) < 0.3, "和普通牌组差不多")}。这只说明它现在不会打四条，不说明四条这条路不行。</li>
<li><b>删牌：可能会用。</b>只有 {int(thin.sum()) * len(d.tested)} 局，区间很宽。看下面的单价，删到第 5 张以后才看得出好处。</li>
</ul>
<h3>为什么学不会</h3>
<p>拿送的 {len(suit):,} 副随机牌组算单价，再和价值头自己的估计比。1 张换花色的塔罗牌改 3 张牌，要花 3 元，约等于 {three:.2f} 个底注：</p>
{table(["改什么", "实际多过几个底注", "价值头以为"], [[name, f"{real[k][0]:+.2f} ±{real[k][1]:.2f}", f"{told[k][0]:+.2f}".replace("-0.00", "0.00")] for k, name in lines])}
<ul>
<li><b>最具体的漏洞：有了蓝封，不去集中花色。</b>有蓝封时，头两张换花色的塔罗牌每张值 {claim(real[key][0] - real[key][1] > three and real[key][0] > 3 * told[key][0], f"{real[key][0]:.2f} 个底注，是它价钱的 {real[key][0] / three:.0f} 倍，价值头却只估了 {told[key][0]:.2f}")}。所以有蓝封时它也只拿 {pct(blue)}，没有蓝封时拿 {pct(bare)}。</li>
<li><b>没有蓝封时，不拿不算错。</b>一张只值 {real["没有蓝封，换花色头 6 张"][0]:.2f} 到 {real[late_key][0]:.2f} 个底注，{claim(real[late_key][0] < three, "还不到它的价钱")}。这也解释了为什么“见到就拿”的规则反而更差（第 16 条瓶颈）。</li>
<li><b>整条路它几乎从来没走过。</b>{len(d.pushed):,} 局里，同一种花色的塔罗牌用到 4 张以上的只有 {int((d.pushed[:, 0] >= 4).sum())} 局（{one((d.pushed[:, 0] >= 4).mean())}）。训练时每一步单独抽，很少能连着抽中同一条路；走不完，就看不到后面的回报。</li>
<li><b>牌源是够的。</b>一路打到第 8 底注，每种花色的塔罗牌平均见到 {each:.1f} 次，认准一种全拿，最多能改 {3 * each:.0f} 张；倒吊人见到 {cut:.1f} 次，能删 {2 * cut:.0f} 张。它一共只拿了 {long("got", suits):.1f} 张换花色的、{long("got", thin_):.1f} 张倒吊人。</li>
<li><b>奖励也没有提示。</b>这一阶段仍然是常规的八底注训练，奖励只看过了几个底注，没有告诉它牌组改到了哪一步。</li>
</ul>"""


def small(d):
    """后期那么多小牌，打来干什么。"""
    late = d.small[(5, 6, 7, 8), "High Card"]
    x = dict(zip(("过关", *anatomy.WHY), late.T))
    span = lambda k: f"{pct(x[k].min())} 到 {pct(x[k].max())}"
    name = {(1, 2): "第 1、2 底注", (3, 4): "第 3、4 底注", (5, 6, 7, 8): "第 5 到第 8 底注"}
    return f"""
<p><b>后期高牌多，{claim(x["过关"].max() < 0.05, "不是用来得分的")}。</b>第 5 到第 8 底注打出的高牌里，{pct(x["弃牌用完了"].mean())} 是弃牌用完了，拿出牌当弃牌来换牌；{pct(x["找蓝封或黄金牌"].mean())} 是手里已经有必过的牌，继续找蓝封或黄金牌；{pct(x["最后一手"].mean())} 是最后一次出牌了还没凑成。几次训练差别很大：用来找蓝封和黄金牌的占 {span("找蓝封或黄金牌")}。</p>
{fold("小牌打来干什么", table(["占这种牌型的几成", "正好过关", *anatomy.WHY], [[f"{name[a]}，{HAND[h]}", *map(pct, v.mean(0))] for (a, h), v in d.small.items()]) + "<p>“白打”是手里已经有必过的牌，也没有蓝封、黄金牌和金封可找。</p>")}"""


def stages(d):
    n = d.trip[FULL]
    chart, rows, antes = by_ante(d, FULL, [(HAND[h], lambda a, h=h: d.hands(FULL, a).get(h, 0), c) for h, c in (("Straight", "--s1"), ("Flush", "--s2"), ("High Card", "--s3"))], None, 0.1, lambda v, exact=False: pct(v), "各种牌型占出牌的比例")
    kinds = sorted({h for a in antes for h, x in d.hands(FULL, a).items() if x > 0.01}, key=lambda h: list(HAND).index(h))
    fight = lambda a, slot, kind: n[a, slot, kind] / max(n[a, slot, "games"], 1)
    five = lambda name: sum(d.whole(name, "hand", h) for h in ("Five of a Kind", "Flush Five")) / sum(d.whole(name, "hand", h) for h in HAND)
    ups = lambda a: sum(d.per(FULL, a, ("level", h)) - 1 for h in HAND)
    power = lambda a: np.mean([np.median((t["one"] / t["target"])[(t["ante"] == a) & (t["slot"] == 2)]) for t in d.fights[FULL]])
    times = lambda k, a: np.mean([anatomy.boost(t, a) for t in d.fights[k]])
    end = max(antes)
    return f"""
<h2>每个盲注怎么打</h2>
{figure("打出的牌型怎么随底注变", f"{REPLAYED * len(d.seeds):,} 局逐步重放。只画了三种，其余在数据表里。", chart, table(["牌型", *(f"第 {a} 底注" for a in antes)], [[HAND[h], *(pct(d.hands(FULL, a).get(h, 0)) for a in antes)] for h in kinds]), legend([(name, c) for name, _, c in rows], "bar"))}
{table(["", *(f"第 {a} 底注" for a in antes)], [
    ["进来几局", *(f"{n[a, 'start']:,}" for a in antes)],
    *([f"{NAME[s]}通过率", *(pct(d.rate(FULL, a, s)) for a in antes)] for s in SLOTS),
    *([f"{NAME[s]}出牌几次", *(f"{fight(a, s, 'play'):.1f}" for a in antes)] for s in SLOTS),
    *([f"{NAME[s]}弃牌几次", *(f"{fight(a, s, 'discard'):.1f}" for a in antes)] for s in SLOTS),
    ["开打时最高的牌型等级", *(count(d.per(FULL, a, "top level")) for a in antes)],
    ["到这时一共升级几次", *(count(ups(a)) for a in antes)],
    ["不算强化，占 Boss 目标分", *(pct(power(a)) for a in antes)],
    ["强化放大几倍，上一阶段", *("" if np.isnan(times(START, a)) else f"{times(START, a):.1f}" for a in antes)],
    ["强化放大几倍，练完", *(f"{times(FULL, a):.1f}" for a in antes)],
])}
<p>最后三行看一手顺子或同花有多强。“不算强化”是只靠等级能打出 Boss 目标分的几成（中位数），低于 25% 的时候，四次出牌全是大牌也不够，要靠玻璃、钢铁、版本这些强化来补。“强化放大几倍”就是补了多少：第 {end} 底注，实际打出的大牌是没有强化时的 {times(FULL, end):.1f} 倍{"" if np.isnan(times(START, end)) else f"，上一阶段是 {times(START, end):.1f} 倍"}。</p>
{small(d)}
<p>五条和同花五条只占出牌的 {five(FULL):.2%}（上一阶段 {five(START):.2%}）。和你的经验一样，它没有把五条当主力。</p>
{fold("小盲、大盲、Boss 分别打什么牌", html(fights(n)))}
{fold("每个底注的完整统计", html(overview(n, REPLAYED * len(d.seeds))))}"""


def shops(d):
    n, shown = d.trip[FULL], {k: reached(d.trip[k], 100) for k in (START, FULL)}
    antes = shown[FULL]
    names = [f"第 {a} 底注" for a in antes]
    each = lambda k, key: [d.per(k, a, key, "visits") if a in shown[k] else None for a in antes]
    left, interest, hermit, rolls = ({k: each(k, key) for k in shown} for key in ("leave", ("income", "interest"), ("income", "hermit"), ("buy", "reroll")))
    earned = {k: [sum(d.per(k, a, ("income", x), "visits") for x in INCOME) if a in shown[k] else None for a in antes] for k in shown}
    top = np.ceil(max(left[FULL]) / 5) * 5
    chart = columns(names, [(label, left[k], c) for k, (label, c) in zip(shown, TWO)], top, np.arange(0, top + 1, 5), lambda x, *_: count(x), "每家店离店时留下的钱", unit="元")
    show = lambda v: ["" if x is None else count(x) for x in v]
    paid = lambda k, what: d.whole(k, "paid", what) / max(d.whole(k, "spent"), 1)
    mid = antes.index(5) if 5 in antes and left[START][antes.index(5)] is not None else 0
    a, b = antes[mid], lambda x: (x[START][mid], x[FULL][mid])
    keep, gets, bank = b(left), b(earned), b(interest)
    pack = sum(paid(FULL, x) for x in ("celestial", "arcana", "standard", "spectral"))
    return f"""
<h2>商店和钱</h2>
{figure("每家店离店时留下多少钱", "同一个底注里三家店的平均。打过 Boss 以后的那家店算下一个底注。", chart, "", legend(TWO))}
{table(["每家店平均", *names], [[f"{what}，{label}", *show(x[k])] for what, x in (("利息（元）", interest), ("隐者翻倍（元）", hermit), ("总收入（元）", earned), ("刷新几次", rolls)) for k, (label, _) in zip(shown, TWO)])}
<p>练完以后{claim(keep[1] > keep[0], "更会存钱")}。拿第 {a} 底注来说，每家店离店时平均留 {keep[1]:.1f} 元，上一阶段是 {keep[0]:.1f} 元；利息从 {bank[0]:.1f} 元到 {bank[1]:.1f} 元，封顶是 5 元（存到 25 元）。加上隐者翻倍，总收入每家店多 {gets[1] - gets[0]:.1f} 元。第 7、8 底注留得少一些，这时再存钱，能拿到的利息已经不多。</p>
<p>钱花在哪：{pct(pack)} 花在卡包上，{pct(paid(FULL, "reroll"))} 花在刷新货架上（上一阶段 {pct(paid(START, "reroll"))}）。</p>
{table(["占全部花费", "星球牌", "天体包", "塔罗牌", "塔罗包", "标准包", "幻灵包", "刷新"], [[label, *(pct(paid(k, x)) for x in ("planet", "celestial", "tarot", "arcana", "standard", "spectral", "reroll"))] for k, (label, _) in zip(shown, TWO)])}
{fold("每个底注的账：收入、花费、留下的钱", html(ledger(n)))}
{fold("货架上有什么，买了什么", html(supply(n)))}
{fold("每种塔罗牌出现几次、拿下多少、每个底注用掉几张", html(tarots(n)))}"""


def restrictions(d):
    n, rates, before = d.trip[FULL], boss_rates(d), boss_rates(d, START)
    share = lambda b, a, of=rates: of[b][a][0] / of[b][a][1]
    both = lambda b, a: min(x[b].get(a, (0, 0))[1] if b in x else 0 for x in (rates, before)) >= 50
    hard = sorted((b for b in rates if both(b, 4)), key=lambda b: share(b, 4))[:6]
    at5 = sorted((b for b in rates if rates[b].get(5, (0, 0))[1] >= 50), key=lambda b: share(b, 5))
    return f"""
<h2>Boss 的限制</h2>
<p>第 5 底注最难的是{"、".join(f"{full_name(b)}过 {pct(share(b, 5))}" for b in at5[:4])}；最容易的是{"、".join(f"{boss_name(b)}过 {pct(share(b, 5))}" for b in at5[:-3:-1])}。</p>
{table(["第 4 底注最难的几个（限制）", "上一阶段", "练完"], [[full_name(b), pct(share(b, 4, before)), pct(share(b, 4))] for b in hard])}
{fold("每种 Boss 在各个底注的通过率（不到 50 场的格子空着）", html(bosses(n, 50, False)))}"""


SEEN = {  # 六局回放里每局值得看的地方，按开局种子
    1003381: "450 分只打到 150。三次弃牌都在等大牌，一次也没凑成，最好的一手只是对子",
    1002651: "运气不好：前两个天体包都没有木星和土星，三条升到 3 级，顺子只有 2 级，同花还是 1 级。最后一关只凑出一手顺子，763 分",
    1002090: "顺子 5 级，一手 3,104 分。目标 5,000 分，四次出牌只凑出这一手",
    1001197: "顺子 10 级，一手 11,900 分。目标 16,500 分，也只凑出一手。开打时还剩 25 元没花",
    1001177: "蓝封打法。第 53 步用死神抄了一张带闪箔和蓝封的 10♣，蓝封一共给了 17 张木星，同花升到 30 级，最后一关还是差 6%。第 56 步打错：打 10♣ 9♣ 8♣ 5♣ 2♣ 就能过关并留住 1 张蓝封，它把 5♣ 也打掉换牌，最后一张都没留住。第 246 步有 55 元还拿火祭，烧掉了 3 张带强化的牌，看上去像失误，量过以后不是",
    1000259: "第 171、187、193 步三次用死神抄玻璃牌 7♠，顺子升到 19 级，最后一手 201,552 分，一次就过了。第 189 步打错：手里有够过关的顺子，也没有蓝封可找，还单出一张玻璃 7♠，结果碎了",
}


def replays(d):
    w, burnt = d.watch, d.step["c_immolate"]
    seed = next(s for s, r in d.runs.items() if r == w["run"])
    rows = [[f"第 {i} 局：{g['layer']}", pct(g["share"]), f"{g['end'][0]}，{g['end'][1]:,.0f} / {g['end'][2]:,.0f}", SEEN[g["root"]]] for i, g in enumerate(w["games"], 1)]
    return f"""
<h2>六局回放，看什么</h2>
<p>一步步播放在 <a href="{reports.name("watch")}">六局回放</a> 里（和这份报告在同一个文件夹），也录成了六段视频，在 replays 文件夹。第 {d.seeds.index(seed) + 1} 次训练练完的策略打了 {w["total"]:,} 局（平均过 {w["mean"]:.2f} 个底注，通关 {one(w["won"])}），按输在哪里分成六层，每层随机抽一局，只抽了一次，没有换过。下面是我看完以后觉得值得留意的地方：</p>
{table(["", "占全部", "最后一关，打到 / 目标分", "看点"], rows, text=True)}
<p>第 246 步是这样量的：从那一步起，每种选法各往后打 {len(burnt):,} 次，没看到的牌重抽。拿火祭平均过 {burnt.mean():.2f} 个底注，给一张牌加蓝封是 {d.step["c_trance"].mean():.2f} 个，什么都不拿是 {d.step["skip_pack"].mean():.2f} 个，{claim(abs((burnt - d.step["skip_pack"]).mean()) < 2 * spread(burnt - d.step["skip_pack"]), "看不出差别")}。</p>
{farthest(d)}"""


def farthest(d):
    """确认局里走得最远的一局，折起来放在回放一节的后面。"""
    root, log, stage = d.best
    rows, n = tale(root, log), journey([root], [log])[0]
    used = lambda *ts: sum(v for k, v in n.items() if k[1:2] == ("used",) and k[2] in ts)
    wins = int((d.stage[FULL] == 24).sum())
    which = f"{GAMES * len(d.seeds):,} 局里通关了 {wins} 局，这是其中一局" if wins else f"{GAMES * len(d.seeds):,} 局里没有通关的，这一局打过的盲注最多，有 {stage} 个"
    note = f"{which}（开局种子 {root}）。从头到尾用掉 {used(*TAROTS)} 张塔罗牌，开了 {sum(v for k, v in n.items() if k[1:] == ('buy', 'standard'))} 个标准包。"
    return fold(f"再看一局{'通关' if wins else '走得最远'}的：每个盲注打了什么、买了什么", f"<p>{note}</p>" + table(["底注和盲注", "目标分", "打出的牌和得分", "弃牌", "总分", "开打前在商店里"], rows, text=True))


def tried(d):
    return f"""
<h2>试过但没有用上的</h2>
<p>数字来自训练更新记录，括号里是第几条。</p>
{table(["试了什么", "结果", "怎么办"], [
    ["Transformer，100 万个参数（10）", "只考“看局面猜结局”，误差低 0.01，是真的更准；但多给 4 倍样本低 0.07。真的去练，三个起点平均差 0.00 个底注，时间是 1.8 倍", "先补样本。打法变复杂以后再比一次"],
    ["跳过盲注拿标签", "跳一次要少过约 0.35 个底注，最好的 6 种标签刚好补回来", "不做"],
    ["每次出牌前往后试 16 种未来（12）", "普通开局 −0.07 ±0.29，送 4 张蓝封 +0.54 ±0.38", "说明普通牌组的出牌已经到位，缺的是牌"],
    ["见到换花色的塔罗牌就拿（16）", "少过 0.11 ±0.04 个底注", "让网络看着牌组自己决定"],
    ["照价值头的估价挑标准包里的牌（14）", "和它自己挑差 −0.01 ±0.04", "只把估价当成输入"],
    ["把几个存档的参数取平均（22）", "练到一半时多过 0.14 和 0.17 个底注；练完以后差 −0.04 到 +0.01，学习率降到 0 时策略已经不晃了", "最终策略用最后一版"],
    ["奖励曲线更陡或者拉平（上一阶段）", "看不出差别", "维持线性"],
], text=True)}"""


def ticket_words(d):
    """优惠券花钱买来值不值，说成一句话。"""
    every, good = d.ticket("全部"), [k for k in TICKETS.values() if d.ticket(k)[0] > d.ticket(k)[1]]
    first, late = d.ticket("第 1 底注"), d.ticket("第 3 底注以后")
    claim(every[0] + every[1] < 0 and first[0] + first[1] < 0, "见到就买平均是亏的，第 1 底注买最亏")
    return f"见到就买平均少过 {-every[0]:.2f} 个底注（±{every[1]:.2f}），第 1 底注买少过 {-first[0]:.2f} 个，第 3 底注以后{'打平' if abs(late[0]) < late[1] else f'是 {plus(late[0])} 个'}" + (f"；扣掉价钱还明显赚的只有{'和'.join(f'“{k}”（{plus(d.ticket(k)[0])}）' for k in good)}" if good else "")


def ahead(d):
    n = d.trip[FULL]
    rate = lambda groups: "，".join(f"{name}的过 {pct(won / games)}" for name, (won, games) in homes(n, 5, groups).items() if games >= 100)
    got, other = (sum(n[a, "drawn", k] for a in ANTES) for k in ("main", "other"))
    miss = np.mean([lost_kinds(t[t["won"] == 0])[0] for t in d.fights[FULL]])
    good = [k for k in TICKETS.values() if d.ticket(k)[0] > d.ticket(k)[1]]
    _, spot = place_table(d)
    told, real = ([f(spot[k, "4 张 8"]) - f(spot[k, "4 张 2"]) for k in ("玻璃", "多彩")] for f in (lambda v: v[1], lambda v: v[0].mean()))
    rest = np.mean([d.sent(name + gifts.COPY).mean() - d.sent(name).mean() for name in gifts.DEATHS])
    short = f"这和输的原因对得上：输掉的盲注有 {pct(miss)} 只差一手。" if good and all("出牌" in k or "弃牌" in k for k in good) else ""
    return f"""
<h2>如果以后接着练</h2>
<p>这一批练完就停下了，没有开始新的训练。从数据里看，最该做的是第一条，要不要做由你定：</p>
<ul>
<li><b>先教它：有了蓝封就集中花色，再教它把整条路走完。</b>这是量出来最大的漏洞，也是你手打的路子。可以做两件事。一是多送“有蓝封、花色只改了几张”的牌组，让价值头看到头几张值多少。二是给一部分练习局先定一条路线，比如集中一种花色、集中一种点数打四条，或者一直删牌，整局照着走，让它看到走完以后的回报；路线也告诉两个网络，熟了以后由它自己挑。买牌和出牌要一起换：只加一条“见到换花色的塔罗牌就拿”试过，反而差（第 16 条瓶颈）。这两件事都还没有试过。</li>
<li><b>两招还没学完。</b>一是强化贴在哪：4 张牌贴在 8 上比贴在 2 上，玻璃实际多过 {real[0]:.2f} 个底注，价值头只看出 {told[0]:.2f}；多彩实际多过 {real[1]:.2f} 个，只看出 {told[1]:.2f}。二是死神：开局送了死神时，好牌一进手就抄，比它自己挑时机平均多过 {rest:.2f} 个底注。</li>
<li><b>等级仍然最缺。</b>按第 5 底注开打时最高的牌型等级来分，{rate(LEVELS)}。玻璃牌和钢铁牌的张数影响小得多：{rate(FORGED)}。等级大半来自天体包，开出来的包只有 {pct(got / max(got + other, 1))} 拿到主牌型的星球。</li>
<li><b>优惠券要挑着买。</b>我以前说先加优惠券，说最好的值 0.8 个底注，那是白送的价值。在店里花 10 元买，{ticket_words(d)}。{short}只拿一个策略量过，它也没有学过怎么用优惠券，所以偏保守。</li>
<li><b>Transformer 可以再比一次。</b>现在的打法还用不上它。等蓝封、复制这类要看整副牌的打法变成主流以后，差别才可能显出来。</li>
</ul>
{fold("每种优惠券值多少", ticket_table(d))}"""


STOPPED = "<li><b>第 4 次训练没有练完，没有用。</b>原计划练四次。第 4 次的第二段先因为显卡驱动报错停在第 115 次更新，从头重跑到第 215 次更新时，按你的要求停下了。所以这里只有三次。</li>\n"


def closing(d):
    best = d.runs[d.seeds[int(np.argmax(d.p[FULL][:, 8]))]]
    root = d.starts[d.seeds[0]]
    spent = d.logs[0][19]["seconds"] / 60
    return f"""
<h2>这份结果有多可靠</h2>
<ul>
<li><b>开局都没用过。</b>成绩来自 {GAMES * len(d.seeds):,} 个训练和调试都没碰过的开局，每次训练各打自己的 {GAMES:,} 个。主判据在正式训练结束之前就写好了。</li>
<li><b>成绩的区间包含两种运气。</b>95% 区间按 {len(d.seeds)} 次训练之间的差别算，开局又互不重复，所以重新训练的运气和牌局的运气都在里面。</li>
<li><b>小实验的区间只包含牌局的运气。</b>白送牌组、价目表、开包这些实验只在{"、".join(f"第 {d.seeds.index(s) + 1} 次" for s in d.tested)}训练上做了。这两个策略的结果很接近，但是换一次训练会差多少，这里量不出来。</li>
{STOPPED}<li><b>逐步重放核对。</b>每个组合的前 {REPLAYED:,} 局从开局种子一步步重放，结果全部一致，商店里的每一笔收支也都对得上。</li>
<li><b>白送的实验用的是另一批开局。</b>主要看差值。“成套改牌组”里拿它和普通开局比，两批都是随机抽的，只多一点运气。走到第 7、第 8 底注的局不多，那两列误差很大。</li>
</ul>

<h2>可以自己试的命令</h2>
<p>先进入工作目录：<code>cd ~/balatro-rl-worktrees/exp-ante-one &amp;&amp; source .venv/bin/activate</code>。训练命令重复跑时要换一个 <code>--tag</code>。</p>
{table(["想看什么", "命令"], [
    ["重新抽六局回放，换一个抽签种子（约 3 分钟），写到 data/training/ 下面", f"<code>python -m training.studies.watch {best} --seed 1 --out watch-1.html</code>"],
    ["每个底注的完整统计（约 1 分钟）", f"<code>python -m training.studies.journey {best}</code>"],
    ["输在哪、为什么输、什么样的局走得远（几秒，只读存好的明细）", "<code>python -m training.studies.anatomy</code>"],
    ["蓝封值多少，手写规则还能加多少（约 3 分钟）", f"<code>python -m training.studies.gifts {best} --only 蓝封 --games 1024</code>"],
    ["每种强化值多少（约 6 分钟）；叠加和复制加 --part 叠，放在哪种牌上加 --part 放", f"<code>python -m training.studies.cards {best}</code>"],
    ["什么时候开标准包划算；换成塔罗包加 --pack Arcana（约 3 分钟）", f"<code>python -m training.studies.forks {best}</code>"],
    ["两个策略谁更会用特殊牌组（约 2 分钟）", f"<code>python -m training.studies.special {root} {best}</code>"],
    ["网络大小和样本量，哪个更要紧（约 10 分钟）", f"<code>python -m training.studies.capacity compare {root}</code>"],
    [f"自己练一次，更新 20 次（约 {spent:.0f} 分钟）", f"<code>python -m training.joint --start {best} --tarot 1 --standard 1 --spectral 1 --goal 8 --curve line2 --lam 0.9 --warm 4 --ramp 5 --practice 0 --games 400 --gift 200 --flow 1024 --recipe 3 --updates 20 --seed 101 --dev pilot --tag mine</code>"],
], text=True)}
<p>最后一条可以改的地方：<code>--soft 0.6</code> 开头加随机性，<code>--teach 20 --topic blue</code> 教找蓝封，<code>--topic copy</code> 教拿死神抄强牌，<code>--gift 0</code> 不送改过的牌组。</p>"""


SECTIONS = (structure, decisions, results, building, replays, reasons, winners, stages, shops, packs, restrictions, decks, values, sealed, views, trained, tried, ahead, closing)


def body(d):
    text = "".join(f(d) for f in SECTIONS)
    names = re.findall(r"<h2>(.*?)</h2>", text)
    for i, name in enumerate(names):
        text = text.replace(f"<h2>{name}</h2>", f'<h2 id="s{i}">{name}</h2>', 1)
    contents = "".join(f'<li><a href="#s{i}">{name}</a></li>' for i, name in enumerate(names))
    return f"""<h1>目前的策略：结构、决策和牌局统计</h1>
<p class="sub">2026-12-27，改造牌组这一阶段的总结。目标是第八底注，没有小丑牌。“过第几底注”都是指打过那个底注的 Boss，比例的分母是全部开局。“上一阶段”是整局训练练完的策略，还不会用标准包、幻灵包和蓝封。方括号和 ± 都是 95% 区间。</p>
{summary(d)}
<h3>目录</h3>
<ol class="toc">{contents}</ol>
{text}"""
