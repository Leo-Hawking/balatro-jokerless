"""塔罗牌报告的正文。数字全部从结果里算；带判断的句子用 claim 写，和结果不符就报错，不会写出错话。"""

from html import escape

import numpy as np

from ..joint import BOSSES
from ..replay import HAND, SLOT, boss_name, describe, play, policy, show, store
from ..splits import CONFIRM4
from ..studies.confirm import interval
from ..studies.confirm_tarot import ANYWHERE, BAN, GAMES, PLAIN, REPLAYED, RULE, SOON, START, TAROT, cases
from ..studies.study import BOSS, full_name, habits, limits, money
from ..studies.tarot_evidence import FUTURES, LATER, NOW, OWN, WAIT
from ..studies.tarot_evidence import GAMES as GIFTED
from ..studies.tarot_study import NAME, SHORT, buying, targets, timing
from ..tarot import EFFECT
from .charts import figure, fold, legend, table, tiles
from .report_joint import html, one, pct, signed, span
from .report_tarot import PLACES, TWO, boss_chart, curve_chart, hands_chart, money_chart, next_chart, parts_chart, value_chart, when_chart
from .report_text import above, claim, points

short = lambda x: f"{abs(x) * 100:.1f}"
about = lambda x: f"{round(x, -2):,.0f}"


def two_ways(d):
    """塔罗牌的两种用法。返回 {凑牌或加强: (次数, 用之前、用之后一手最高分的中位数)}。"""
    out = {}
    for name, kinds in (("凑牌", ("suit", "strength", "death")), ("加强", ("enhance",))):
        some = [u for u in d.uses if EFFECT[u["key"]][0] in kinds]
        out[name] = len(some), *(float(np.median([u[k] for u in some])) for k in ("before", "after"))
    return out


def summary(d):
    n, main, more = d.ledger[TAROT], d.gap["加塔罗牌比不加（主判据）"], d.gap["只多练比起点"]
    late = d.used(place="Boss2") / d.used()
    parts = {name: d.gap[title] for name, title in (("挑时机", "会挑时机值多少"), ("挑目标", "会挑目标值多少"))}
    boss = boss_chart(d)[2]
    top = sorted(boss, key=lambda b: boss[b][0] - boss[b][1])[:3]
    lost = (d.fights[TAROT][..., 1] - d.fights[TAROT][..., 0]).sum(0)  # 每种 Boss 输了几局
    share, worst = np.sort(lost)[::-1] / lost.sum(), BOSSES[lost.argmax()]
    return tiles([
        ("过第二底注（P2）", f"{one(d.p2[START].mean())} → {one(d.p2[TAROT].mean())}", f"{len(d.seeds)} 次独立训练的平均，每次打 {GAMES:,} 个没用过的开局"),
        ("同样多练，但不加塔罗牌", one(d.p2[PLAIN].mean()), "对照组，其余设置完全相同"),
        ("每局在战斗中用掉", f"{d.used() / n['games']:.1f} 张", f"其中 {pct(late)} 用在第二底注的 Boss"),
    ]) + f"""
<h2>结论</h2>
<ol>
<li><b>塔罗牌让过第二底注的比例{claim(above(main), "提高")} {points(main, False)}。</b>对照组同样多练 {len(d.logs[TAROT][0])} 次更新，只是不能用塔罗牌，和起点{claim(interval(more)[1] < 0 < interval(more)[2], "看不出差别")}，差 {points(more)}。所以提高来自塔罗牌，不是练得更久的功劳。</li>
<li><b>学出来的用法远好于手写规则。</b>我写了一条规则：有余钱就买，留到第二底注的 Boss 再用。它只到 {one(d.p2[RULE].mean())}，比学出来的{claim(above(d.gap["加塔罗牌比手写的塔罗规则"]), "低")} {short(d.gap["加塔罗牌比手写的塔罗规则"].mean())} 个百分点。</li>
<li><b>时机和目标都要挑。</b>改成到手就用，P2 {claim(above(parts["挑时机"]), "少")} {short(parts["挑时机"].mean())} 个百分点；改成随便挑几张牌来用，{claim(above(parts["挑目标"]), "少")} {short(parts["挑目标"].mean())} 个百分点。</li>
<li><b>它自己分出了两种用法。</b>换花色、加点数、复制牌的，多在凑不成牌时用，直接凑成同花或顺子；加倍率、加筹码、变玻璃牌的，多等手里已有一手好牌才用，把分数再抬高。</li>
<li><b>最难的几种 Boss 好打多了。</b>提高最多的是{"、".join(f"{boss_name(b)}（{BOSS[b]}，{pct(boss[b][0])} → {pct(boss[b][1])}）" for b in top)}。上一份报告说这些 Boss 要靠更强的牌，现在得到了印证。</li>
<li><b>剩下的败局集中在少数 Boss。</b>输在第二底注 Boss 的局里，{pct(share[0])} 输给{boss_name(worst)}，前四种 Boss 合计占 {pct(share[:4].sum())}。</li>
</ol>"""


def trained(d):
    curve, data, mean = curve_chart(d)
    rows = {k: np.mean([r[k]["rows"] for run in d.logs[TAROT] for r in run]) for k in ("play", "shop")}
    free = np.mean([r["shop"]["free"] for run in d.logs[TAROT] for r in run])
    updates, games = len(d.logs[TAROT][0]), d.cfg[d.seeds[0]]["games"]
    clock = lambda n: np.mean([run[-1]["seconds"] for run in d.logs[n]]) / 60
    return f"""
<h2>怎么训练的</h2>
<p>从上一步的 {len(d.seeds)} 个联合训练策略出发，各练两次，每次更新 {updates} 次。一次能用塔罗牌，一次不能，其余设置完全相同。两个网络一起更新，都不冻结。</p>
{table(["", "出牌网络", "商店网络"], [
    ["什么时候做决定", "每次出牌、弃牌之前", "进店后的每一步，以及拆开卡包时"],
    ["能做什么", "出牌或弃牌，加上选哪几张（8 张手牌有 218 种选法）。<b>新加：</b>先用掉手里的一张塔罗牌（最多带 2 张）", "买明牌星球、开天体包、刷新货架、离店。<b>新加：</b>买塔罗牌留着；不用选牌的几张可以买下就用；开塔罗包，选一张或不要；把留着的用掉或卖掉"],
    ["能看到什么", "手牌、没见过的牌、牌型等级、目标分、剩余次数、Boss、每种打法的得分。<b>新加：</b>手里有哪些塔罗牌；用掉每一张之后，这手牌一次最多能打多少分", "牌型等级、钱、下一个盲注、本底注的 Boss、货架和价格。<b>新加：</b>手里的塔罗牌和空位；整副牌里各花色、点数、强化牌的张数；包里每张牌用掉后过关机会涨多少"],
    ["没有告诉它", "塔罗牌什么时候用、该不该留着", "哪张塔罗牌值钱"],
    ["奖励", "打过第二底注的 Boss 得 1，其余都是 0", "同左，用的是同一个结果"],
    ["每次更新用多少样本", f"{games} 局，约 {about(rows['play'])} 次决策", f"同一批 {games} 局，约 {about(rows['shop'])} 次决策，其中 {about(free)} 次真的有得选"],
    ["一次训练合计", f"{updates * games:,} 局，约 {rows['play'] * updates / 1e4:.0f} 万次决策，{clock(TAROT):.0f} 分钟（两个训练并行）", f"约 {rows['shop'] * updates / 1e4:.0f} 万次决策"],
], text=True)}
<p><b>怎么采样。</b>每次更新，两个网络用当前版本一起打 {games} 局，每局都从第一底注的小盲开始，不固定局面。动作按概率抽，所以相似的局面会试出不同的走法。打完后用输赢更新两个网络，丢掉这批样本，再打下一批。</p>
<p><b>用在哪几张牌上，是往后看一步挑出来的。</b>选 1 到 3 张牌有 92 种选法，死神另有 56 种，直接让策略去试太散。每次要用的时候，程序把每种选法用完之后的局面都交给出牌网络，估一遍过关机会，取最高的。训练时留一点随机，估计相差 1 个百分点以内的选法都常会试到。</p>
<p><b>从旧策略接着练，不从零开始。</b>新加的输入从 0 权重开始，旧动作之间的比例一点不变，只给每个新选项留了一点被试到的机会。所以它不用重新学打牌，只要学新东西。</p>
{figure("训练过程中的 P2", f"每条线是 {len(d.seeds)} 次训练的平均，每个点打同一份 2,048 局。", curve, data, legend(TWO, "bar"))}
<p>不加塔罗牌的线{claim(mean[PLAIN][1:].max() - mean[PLAIN][1:].min() < 0.03, "一直是平的")}：只会买星球的时候，再练也没有用，缺的是能做的事。加塔罗牌的线到最后{claim(mean[TAROT][-1] > mean[TAROT][-4], "还在慢慢往上走")}，再多练可能还有一点提高。</p>"""


def sources(d):
    drawn, data = parts_chart(d)
    lost = lambda title: d.gap[title]
    ban, soon, anywhere, packs = lost("买得到塔罗牌值多少"), lost("会挑时机值多少"), lost("会挑目标值多少"), lost("塔罗包值多少")
    return f"""
<h2>提高来自哪里</h2>
<p>练好的策略不变，每次只去掉它的一样本事，打同一批开局。</p>
{figure("去掉一样之后，P2 剩多少", f"小点是 {len(d.seeds)} 次训练，大点是平均，横线是 95% 区间。", drawn, data)}
<ul>
<li><b>不给买塔罗牌：</b>少 {points(ban, False)}。剩下的就是只会买星球的水平，说明好处都来自塔罗牌本身。</li>
<li><b>到手就用，不挑时机：</b>少 {points(soon, False)}。</li>
<li><b>目标随便挑：</b>少 {points(anywhere, False)}。</li>
<li><b>不许开塔罗包：</b>{claim(packs.mean() < 0.012, "几乎没有影响")}，少 {points(packs, False)}。包里的牌只能当场用在随机发的 8 张手牌上，不能留到 Boss 战，所以远不如货架上的。</li>
</ul>"""


def bought(d):
    drawn, data, rank = value_chart(d)
    n, value = d.ledger[TAROT], {t: x.mean() for t, x in d.gifts.items()}
    total = sum(v for k, v in n.items() if k[0] == "bought" and k[1] in NAME) / n["games"]
    by_rate = sorted(value, key=lambda t: -d.rate(t))
    names = lambda ts: "、".join(SHORT[t] for t in ts)
    return f"""
<h2>买哪些塔罗牌</h2>
<p>每局平均买 {total:.1f} 张塔罗牌，开 {n["bought", "pack"] / n["games"]:.1f} 个塔罗包，一共花 {n["spent"] / n["games"]:.1f} 元。最爱买的是{names(by_rate[:5])}，几乎不买的是{names(by_rate[-4:])}。</p>
<p>没有人告诉它哪张值钱。我另外量了每张牌的价值：开局白送一张，看 P2 提高多少，再和它自己的购买比例对照。两者{claim(rank > 0.6, "大体一致")}，等级相关是 {rank:.2f}（1 是完全一致，0 是没有关系）。</p>
{figure("一张塔罗牌值多少，它愿不愿意买", f"左栏：开局白送一张，怎么用由策略自己定，每种 {GIFTED * len(d.seeds):,} 局，横线是 95% 区间。右栏：货架上看见、钱够、有空位时买下的比例。", drawn, data, legend([("要选牌的", "--s1"), ("不用选牌的", "--s2")]))}
{fold("每种塔罗牌的去向", html(buying(n)))}"""


def right(r):
    """一次训练里，选择用掉的比先留着多过多少，选择留着的比现在就用掉多过多少。"""
    won, use = np.array(r["won"]), np.array(r["use"])
    return (won[use, OWN] - won[use, WAIT]).mean(), (won[~use, OWN] - won[~use, NOW]).mean()


def moments(d):
    pool = lambda k: np.concatenate([np.array(r[k]) for r in d.timing])
    won, use, late, hands = pool("won"), pool("use"), pool("place") == "Boss2", pool("hands")
    groups = [("选择用掉", use, WAIT), ("选择留着，还没到第二底注的 Boss", ~use & ~late, NOW), *((f"选择留着，第二底注 Boss 还剩 {k} 次出牌", ~use & late & (hands == k), NOW) for k in (4, 3, 2, 1))]
    gap = lambda at, other: won[at, OWN] - won[at, other]
    half = lambda at, other: 1.96 * gap(at, other).std() / at.sum() ** 0.5
    unclear = [name for name, at, other in groups if gap(at, other).mean() < half(at, other)]
    rows = [[name, f"{at.sum():,}", pct(won[at, OWN].mean()), f"{('先留着', '当场用掉')[other - 1]}：{pct(won[at, other].mean())}", f"{signed(gap(at, other).mean())} ±{100 * half(at, other):.1f}"] for name, at, other in groups]
    n, ways = d.ledger[TAROT], two_ways(d)
    played = lambda t: np.mean([u["played"] for u in d.uses if u["key"] == t and u["played"] is not None])
    (_, before, after), (_, low, high) = ways["凑牌"], ways["加强"]
    left, rescue = n["lost with", 2] / n["lost", 2], d.gap["最后一手先用掉，还能多过"]
    held, idle, wasted = sum(n["got", t] for t in NAME), sum(n["idle", t] for t in NAME), 2 * (n["lost with", 1] + n["lost with", 2])  # 输掉的局里最多剩这么多张：槽位只有 2 个
    return f"""
<h2>什么时候用、用在哪几张牌上</h2>
{figure("每个盲注用掉几张塔罗牌", f"{n['games']:,} 局的平均。", when_chart(d))}
<p>前面几个盲注不用塔罗牌也能过，所以它{claim(d.used(place="Boss2") > 0.6 * d.used(), "大多留到第二底注的 Boss")}。前面真有危险时它也会提前用。</p>
{html(timing(n, d.uses))}
<h3>两种用法</h3>
<ul>
<li><b>凑牌：换花色的四张、力量、死神。</b>它多在{claim(before < 200, "凑不成牌")}的时候用。用之前这手牌一次最多打 {before:.0f} 分，用之后变成 {after:.0f} 分（中位数），等于直接凑成同花或顺子。</li>
<li><b>加强：皇后、教皇、正义、战车等。</b>它多等{claim(low > 2 * before, "手里已有一手好牌")}才用，从 {low:.0f} 分抬到 {high:.0f} 分。</li>
</ul>
<p>它还分清了两种特殊的牌：玻璃牌打出去才翻倍，所以改完有 {pct(played("c_justice"))} 马上出掉；钢铁牌留在手里才起作用，{claim(played("c_chariot") < 0.3, f"只有 {pct(played('c_chariot'))} 马上出掉")}。</p>
{html(targets(d.uses))}
<h3>时机选得对不对</h3>
<p>我随机抽了 {len(won):,} 次“手里有塔罗牌能用”的决策来核对。同一个局面、同一批 {FUTURES} 种未来，照策略的选择打一遍，再换一种选择打一遍，都打到底，看过第二底注的比例差多少。</p>
{table(["策略的选择", "抽到几次", "照它的选择过关", "换一种选择过关", "差（百分点）"], rows)}
<p>两种选择平均都选对了，{claim(all(x > 0 for r in d.timing for x in right(r)), f"{len(d.seeds)} 次训练分开看也都是正的")}。{claim(all(gap(at, other).mean() + half(at, other) > 0 for _, at, other in groups), "没有哪一类是明显选错的")}{f"，只是{'、'.join(f'“{name}”' for name in unclear)}次数少，误差大，看不出差别" if unclear else ""}。</p>
<p><b>没用上的牌是不是浪费？</b>每局留在手里的塔罗牌平均 {held / n["games"]:.1f} 张，{pct(idle / held)} 到结束也没用上，{claim(wasted < 0.2 * idle, "绝大多数是不用它也过了关")}，相当于买了保险。输在第二底注的局里，{pct(left)} 手里还留着能改牌的塔罗牌。我补了一条规则来估计损失：只剩最后一次出牌、最高分也不够时，先把塔罗牌用掉。P2 {claim(abs(rescue.mean()) < 0.006, f"只多 {short(rescue.mean())} 个百分点")}。所以到最后一手时，这些局多半已经救不回来了。</p>"""


def shops(d):
    cash, data, leave = money_chart(d)
    games = {n: d.study[n][PLACES[0], "visit"] for n in (PLAIN, TAROT)}  # 打过第一个小盲、进了第一家店的局
    per = lambda n, *key: sum(d.study[n][(p, *key)] for p in PLACES) / games[n]
    planets = lambda n: sum(v for k, v in d.study[n].items() if k[1:3] == ("buy", "planet")) / games[n]
    pick = lambda n, h: sum(d.study[n][p, "pack pick", h] for p in PLACES) / sum(d.study[n][p, "pack seen", h] for p in PLACES)
    count = lambda n, what, h: sum(d.study[n][p, what, "planet", h] for p in PLACES)
    buys = lambda n, h: count(n, "buy", h) / count(n, "offer", h)
    less = sorted((h for h in HAND if count(PLAIN, "offer", h) > 1000), key=lambda h: buys(TAROT, h) - buys(PLAIN, h))[:2]
    fewer = {"明牌星球": (planets(PLAIN), planets(TAROT)), "刷新": (per(PLAIN, "reroll"), per(TAROT, "reroll")), "天体包": (per(PLAIN, "buy", "celestial", None), per(TAROT, "buy", "celestial", None))}
    return f"""
<h2>商店和钱</h2>
<p><b>买塔罗牌的钱从哪来？</b>{claim(fewer["明牌星球"][0] > fewer["明牌星球"][1] and fewer["刷新"][0] > fewer["刷新"][1], "少买星球、少刷新")}。每局买的明牌星球从 {fewer["明牌星球"][0]:.1f} 张减到 {fewer["明牌星球"][1]:.1f} 张，刷新从 {fewer["刷新"][0]:.1f} 次减到 {fewer["刷新"][1]:.1f} 次，天体包差不多（{fewer["天体包"][0]:.1f} 个和 {fewer["天体包"][1]:.1f} 个）。少买的主要是{"和".join(f"{HAND[h]}星球（买下的比例 {pct(buys(PLAIN, h))} → {pct(buys(TAROT, h))}）" for h in less)}，同花和顺子星球{claim(min(buys(n, h) for n in (PLAIN, TAROT) for h in ("Flush", "Straight")) > 0.93, "仍然见到就买")}。</p>
{figure("每家店离店时剩多少钱", "五家店按先后排列。", cash, data, legend(TWO))}
<p>天体包里有同花星球时，拿它的比例从 {pct(pick(PLAIN, "Flush"))} 升到 {pct(pick(TAROT, "Flush"))}。我的推测是，换花色的塔罗牌让同花更容易凑成，所以它又更看重同花；这一点没有单独验证。</p>
{fold("每家店的完整账目（加塔罗牌）", html(money(d.study[TAROT])))}{fold("每家店的完整账目（不加塔罗牌）", html(money(d.study[PLAIN])))}
{fold("星球牌的购买比例（加塔罗牌）", html(habits(d.study[TAROT])))}{fold("星球牌的购买比例（不加塔罗牌）", html(habits(d.study[PLAIN])))}"""


def restrictions(d):
    drawn, data, boss = boss_chart(d)
    low = sorted(boss, key=lambda b: boss[b][1])[:3]
    up = np.mean([b - a for a, b in boss.values()])
    return f"""
<h2>Boss 的限制</h2>
<p>18 种 Boss 的通过率{claim(all(b > a for a, b in boss.values()), "全都提高了")}，平均多过 {short(up)} 个百分点。{claim(np.corrcoef([a for a, _ in boss.values()], [b - a for a, b in boss.values()])[0, 1] < -0.7, "原来越难的提高越多")}，这和上一份报告的判断一致：打不过它们，主要是牌不够强。</p>
{figure("第二底注每种 Boss 的通过率", "自然对局里遇到的 Boss，走到第二底注 Boss 的局才算。灰点是同样多练但不加塔罗牌的对照。", drawn, data, legend(TWO, "dot"))}
<p>现在最难的是{"、".join(f"{full_name(b)}过 {pct(boss[b][1])}" for b in low)}。</p>
{hardest(d)}
<p>下面两份细账只逐步重放了每次训练的前 {REPLAYED:,} 局，通过率和上面略有出入。</p>
{fold("每种限制触发几次（加塔罗牌）", html(limits(d.study[TAROT])))}{fold("第一底注的 Boss（加塔罗牌）", html(limits(d.study[TAROT], 1)))}"""


def hardest(d):
    """燧石和围墙：每样本事值多少，进场时带几张塔罗牌，赢和输差在哪。"""
    groups = {"燧石": ("bl_flint",), "围墙": ("bl_wall",), "其余 16 种": tuple(b for b in BOSSES if b not in ("bl_flint", "bl_wall"))}
    full = {g: d.beat(TAROT, b) for g, b in groups.items()}
    cases = ((TAROT, "加塔罗牌（完整策略）"), (SOON, "去掉：挑时机（到手就用）"), (ANYWHERE, "去掉：挑目标（随便挑）"), (RULE, "起点 + 手写的塔罗规则"), (BAN, "去掉：买塔罗牌"), (PLAIN, "对照：同样多练，不加塔罗牌"))
    cell = lambda n, g, b: pct(full[g].mean()) if n == TAROT else f"{pct((x := d.beat(n, b)).mean())}（{signed((x - full[g]).mean())}）"
    fights = {g: [f for f in d.showdowns if f["boss"] in b] for g, b in groups.items()}
    rate = lambda fs: f"{np.mean([f['won'] for f in fs]):.0%}（{len(fs):,} 场）"
    mean = lambda g, won, get: np.mean([get(f) for f in fights[g] if f["won"] == won])
    nothing = lambda f: np.mean([h == "High Card" for h, _ in f["hands"]])  # 什么都没凑成，只当多弃了一次牌
    facts = (("进场时同花的等级", lambda f: f["levels"]["Flush"], "{:.1f}"), ("进场时顺子的等级", lambda f: f["levels"]["Straight"], "{:.1f}"), ("用掉几张塔罗牌", lambda f: len(f["used"]), "{:.1f}"),
             ("出的牌里只是高牌的", nothing, "{:.0%}"), ("最高的一手", lambda f: max((x for _, x in f["hands"]), default=0), "{:,.0f} 分"), ("总分占目标", lambda f: sum(x for _, x in f["hands"]) / f["target"], "{:.0%}"))  # fmt: skip
    queen = {g: np.mean([f["won"] for f in fights[g] if "c_empress" in f["held"]]) for g in groups}
    carry = {g: np.mean([len(f["held"]) for f in fs]) for g, fs in fights.items()}
    return f"""
<h3>最难的两种：燧石和围墙</h3>
<p>燧石（The Flint）把牌型自带的筹码和倍率减半，围墙（The Wall）把目标分翻倍，两种都要求每一手打得更高。燧石减不到加在牌上的筹码和倍率，所以塔罗牌对它特别有用：带着皇后（2 张牌各加 4 倍率）进场的局，燧石过 {pct(queen["燧石"])}，围墙过 {pct(queen["围墙"])}。</p>
<p><b>每样本事值多少。</b>同一批开局，每次只改一处。括号里是比完整策略差几个百分点。</p>
{table(["通过率", *groups], [[label, *(cell(n, g, b) for g, b in groups.items())] for n, label in cases])}
<p><b>进场时手里有几张能改牌的塔罗牌。</b></p>
{table(["", *groups], [[f"{k} 张", *(rate([f for f in fights[g] if len(f["held"]) == k]) for g in groups)] for k in range(3)])}
<p><b>打过的和没打过的差在哪。</b></p>
{table(["", *(f"{g}：{w}" for g in list(groups)[:2] for w in ("打过", "没打过"))], [[name, *(write.format(mean(g, won, get)) for g in list(groups)[:2] for won in (True, False))] for name, get, write in facts])}
<p>{claim(mean("燧石", False, nothing) > 4 * mean("燧石", True, nothing), "输的局更常凑不成牌")}：输给燧石的局里，{pct(mean("燧石", False, nothing))} 的出牌只是高牌，赢的局里只有 {pct(mean("燧石", True, nothing))}。</p>
<p>后两张表只是把两类局放在一起比，不能直接当成原因：牌带得多的局，别的条件也可能更好。原因要看第一张表，它每次只改一处。</p>
<p>{claim(max(carry.values()) - min(carry.values()) < 0.1, "它还没有明显地针对难的 Boss 提前备牌")}：进场时平均带 {carry["燧石"]:.2f} 张（燧石）、{carry["围墙"]:.2f} 张（围墙）和 {carry["其余 16 种"]:.2f} 张（其余）。</p>"""


def blinds(d):
    lost = {n: np.bincount(d.stage[n], minlength=7)[:6] / len(d.stage[n]) for n in (START, PLAIN, TAROT)}
    hands, a, b = hands_chart(d)
    return f"""
<h2>每个盲注怎么打</h2>
{table(["输在哪里（占全部开局）", *SLOT.values(), "合计"], [[name, *map(one, lost[n]), one(lost[n].sum())] for n, name in ((START, "起点"), (PLAIN, "只多练"), (TAROT, "加塔罗牌"))])}
<p>少输的局{claim((lost[PLAIN][5] - lost[TAROT][5]) > 0.7 * (lost[PLAIN].sum() - lost[TAROT].sum()), "大多来自第二底注的 Boss")}。</p>
<p>第二底注 Boss 战里，{claim(b["Flush"] > a["Flush"] and b["Straight"] < a["Straight"], "同花重新成了主力")}：占得分的比例从 {pct(a["Flush"])} 升到 {pct(b["Flush"])}，顺子从 {pct(a["Straight"])} 降到 {pct(b["Straight"])}。</p>
{figure("第二底注 Boss 战的得分来自哪种牌型", "占全部得分的比例。", hands, "", legend(TWO))}
<p>下面是加塔罗牌后的策略，{REPLAYED * len(d.seeds):,} 局逐步重放得到的统计。</p>
{html(describe(d.tally[TAROT]), drop=("商店", "各种 Boss"))}
{fold("不加塔罗牌的打法", html(describe(d.tally[PLAIN]), drop=("商店", "各种 Boss")))}"""


def example(d, seed):
    """同一个开局、同样的 Boss，不加塔罗牌的策略输在第二底注 Boss，加塔罗牌的靠它过关。返回种子和两份逐步记录。"""
    run = d.runs[seed]
    plain, roots, bosses = run.replace("T-", "J-", 1), CONFIRM4[seed % 4 * GAMES :][:400], lambda text: [line.split("，")[0] for line in text.splitlines() if "Boss（" in line]
    old, was = play(roots, policy(plain), None, "ante2", shop=store(plain))
    new, now = play(roots, policy(run), None, "ante2", shop=store(run))
    for root, a, b, x, y in zip(roots, old, new, was, now):
        if x == 5 and y == 6:
            before, after = show(root, a), show(root, b)
            if bosses(before) == bosses(after) and after.split("二底 Boss（")[1].count("战斗中：用掉") >= 1:
                return root, before, after
    raise LookupError("没找到合适的例子")


def balanced(d):
    """每张塔罗牌：拿到的 = 用掉的 + 卖掉的 + 到结束还留着的。买下就用、包里当场用掉的不进槽位，不在这笔账里。"""
    n = d.ledger[TAROT]
    held = lambda t: sum(v for k, v in n.items() if k[:2] == ("used", t)) + n["sold", t] + n["idle", t]
    return all(n["got", t] == held(t) for t in NAME) and sum(n["got", t] for t in NAME) > 0


def ahead(d):
    drawn, data = next_chart(d)
    n, value = d.study[TAROT], {k: x.mean() for k, x in d.next.items()}
    visits = sum(n[p, "visit"] for p in PLACES)
    seen = lambda what: sum(v for k, v in n.items() if k[1:3] == ("seen", what)) / visits
    a, b, dollar = d.farther[PLAIN], d.farther[TAROT], value["多 6 元"] / 6
    vouchers = sorted((k for k in value if k.startswith("优惠券")), key=lambda k: -value[k])[:3]
    paid = [k for k in vouchers if value[k] > 10 * dollar]  # 比同样多的钱更值
    every = n[PLACES[0], "visit"] / (seen("spectral") * visits)  # 几局才遇到一个幻灵包
    plain, best, suit = value["标准包：多一张普通 A"], value["标准包：多一张红封玻璃 A"], value["幻灵：8 张方片换成黑桃"]
    return f"""
<p>还没放进商店的有三样：标准包（每家店平均 {seen("standard"):.1f} 个）、幻灵包（{seen("spectral"):.1f} 个）和优惠券（每个底注 1 张）。我用练好的策略量了它们的价值：开局白送一样，看 P2 提高多少。</p>
{figure("还没放进商店的东西，白送一样值多少", f"每样 {LATER * len(d.seeds):,} 局，横线是 95% 区间。", drawn, data, legend([("标准包里能开出的牌", "--s1"), ("幻灵牌的效果", "--s2"), ("优惠券", "--s3"), ("直接给钱", "--s0")], "dot"))}
<p>策略没练过这些东西，所以这些数偏保守。“货架上有游戏牌”是负的，因为它还不会买游戏牌，货架的格子白白被占了。</p>
<p><b>和价格比一比。</b>多 6 元值 {short(value["多 6 元"])} 个百分点，粗略折算，1 元值 {short(dollar)} 个。</p>
<ul>
<li><b>优惠券 10 元，折合 {short(10 * dollar)} 个百分点。</b>最好的三种是{"、".join(f"“{k[4:]}”（{signed(value[k])}）" for k in vouchers)}，{claim(len(paid) == 1 and value[paid[0]] < 13 * dollar, "两个底注之内只有第一种勉强回本")}。</li>
<li><b>标准包 4 元起，折合 {short(4 * dollar)} 个百分点。</b>开出红封玻璃 A 这样的好牌值 {signed(best)}，普通 A 只值 {signed(plain)}，{claim(plain < 2 * dollar, "开不出好牌就亏了")}。</li>
<li><b>幻灵包也是 4 元起。</b>里面有的牌很强，比如 8 张牌换成同一花色值 {signed(suit)}，但它少见：平均 {every:.0f} 局才遇到一包，幻灵牌又有 15 种，每种见到的次数不到一种塔罗牌的一半。学它要更大的批量，或者专门从有幻灵包的店开始练。</li>
</ul>
<p><b>第三底注。</b>我让策略不经训练，直接接着往下打：</p>
{table(["", "过第一底注", "过第二底注", "过第三底注"], [[label, *(span(x[:, k]) for k in range(3))] for label, x in (("不加塔罗牌", a), ("加塔罗牌", b))])}
<p><b>我的建议是先把终点推到第三底注，商品先不加。</b>第二底注已经过了 {pct(d.p2[TAROT].mean())}，剩下的空间不大；我估计新商品的好处也大多要到后面的底注才看得出来。第三底注现在只过 {pct(b[:, 2].mean())}，空间大得多。推过去以后，把上面这张表重新量一遍，再从值钱的开始，把标准包、幻灵包和优惠券一样一样加进来。</p>"""


def closing(d):
    seed = d.seeds[int(np.argmax(d.p2[TAROT]))]  # 成绩最好的一次训练
    root, old, new = example(d, seed)
    best, replays = d.runs[seed], REPLAYED * sum(len(r) for r in cases().values())
    pre = lambda text: f"<pre><code>{escape(text)}</code></pre>"
    train = lambda start, number, updates, rest: f"<code>python -m training.joint --start {start} --tarot 1 --seed {number} --updates {updates} --games 830 --practice 0 {rest}</code>"
    return f"""
<h2>同一局，两种策略各打一遍</h2>
<p>开局种子 {root}，两边遇到的 Boss 相同。</p>
{fold("加塔罗牌的策略：逐步记录", pre(new))}{fold("不加塔罗牌的策略：逐步记录", pre(old))}

<h2>这份结果有多可靠</h2>
<ul>
<li><b>只差一样东西。</b>加和不加塔罗牌的两组，起点、训练时的随机数、更新次数、每次打多少局都相同。</li>
<li><b>开局都没用过。</b>成绩来自 {len(CONFIRM4):,} 个训练和调试都没碰过的开局，每次训练各打自己的 {GAMES:,} 个。主要的比较方法在训练结束之前就写好了。</li>
<li><b>区间包含两种运气。</b>95% 区间按 {len(d.seeds)} 次训练之间的差别算，开局又互不重复，所以重新训练的运气和牌局的运气都在里面。上一份报告里几次训练打的是同一批开局，那里 P2 本身的区间没有算进牌局的运气，偏窄。</li>
<li><b>逐步重放核对。</b>共 {replays:,} 局从开局种子一步步重放，结果全部一致，每家店的收支都对得上，{claim(balanced(d), "拿到的每一张塔罗牌都能查到去向")}。</li>
<li><b>塔罗牌的效果和模拟器一致。</b>往后看一步时，“用完之后手牌变成什么样”是在显卡上另算的。我拿七千多次用法和模拟器真正用掉之后的局面逐张对照，全部相同。</li>
</ul>
<p>没有解决的：</p>
<ul>
<li><b>牌留到最后才用，是因为第二底注的 Boss 就是终点。</b>改过的牌会一直留在牌组里，早改就能多用几次。以后打更多底注，它得重新学什么时候用。</li>
<li><b>暗牌不能当目标。</b>真实游戏里可以对暗牌用塔罗牌，我暂时没有开放，因为用完也看不出变成了什么。对“每出一手后补的牌是暗牌”这类 Boss 有点吃亏。</li>
<li><b>看结果之后才加的实验。</b>“最后一手先用掉”是看过前两次训练输掉的局以后补的，“一张塔罗牌值多少”和下面的“接下来加什么”用的是另一批开局，都只用来看差值。</li>
</ul>

<h2>接下来加什么</h2>
{ahead(d)}

<h2>可以自己试的命令</h2>
<p>先进入工作目录：<code>cd ~/balatro-rl-worktrees/exp-ante-one &amp;&amp; source .venv/bin/activate</code>。训练命令重复跑时要换一个 <code>--tag</code>，已有同名结果会报错，不会覆盖。</p>
{table(["想看什么", "命令"], [
    ["把上面那一局再打一遍（换 <code>--root</code> 就是别的开局）", f"<code>python -m training.replay {best} --root {root}</code>"],
    ["看这个策略买哪些塔罗牌、什么时候用（约 1 分钟）", f"<code>python -m training.studies.tarot_study {best}</code>"],
    ["自己练一次，更新 20 次（约 3 分半）。我试跑时，P2 从 72% 升到 79%", train("J-Ws2s11long-s31-final", 90, 20, "--tag mine")],
    ["同样练一次，但挑目标时不留随机，看学得快慢差多少（约 3 分半）", train("J-Ws2s11long-s31-final", 90, 20, "--heat 0 --tag noheat")],
    ["从现在最好的策略接着练 120 次，看还能不能提高（约 20 分钟）", train(best, 91, 120, "--tag more")],
], text=True)}"""


def body(d):
    return f"""<h1>加上塔罗牌：统计报告</h1>
<p class="sub">2026-12-26。只打第一、第二底注，没有小丑牌。P1、P2 是打过第一、第二底注 Boss 的局数占全部开局的比例。</p>
{summary(d)}{trained(d)}{sources(d)}{bought(d)}{moments(d)}{shops(d)}{restrictions(d)}{blinds(d)}{closing(d)}"""
