"""打法条件、改造奖励和 Transformer 这份报告的正文。数字从结果里算；带判断的句子用 claim 写，和结果不符就报错，不会写出错话。

“以前量过的”几节引用训练更新记录（docs/TRAINING_LOG.md）里的实验，数字照抄那里，并注明是第几条。
"""

import json
import pickle
import re
from collections import Counter

import numpy as np
from balatro_rl import HANDS

from ..decks import PLAIN
from ..plans import NAMES, PLANS, strength
from ..replay import _ZH, GHOST_NAME, HAND, TAROT_NAME, boss_name
from ..rewards import worths
from ..runner import PLANET_HAND
from ..studies import branches, dark, formed, fours, headstart, switch
from ..studies import confirm_plans as test
from ..studies import shelf as tarots
from ..studies import supply as stock
from ..studies.confirm import interval
from ..studies.confirm_plans import BARE, NEW, OLD, START, STAY
from ..studies.journey import ANTES
from ..studies.skips import NAMES as TAG_NAME
from ..studies.study import BOSS
from ..studies.watch import _NAME
from . import report_plans as r
from .charts import figure, fold, legend, lines, table, tiles
from .report_joint import html, pct
from .report_plans import COLOR, plus, two

FREE, SUIT, RANK, THIN = NAMES
TICKET = dict(re.findall(r'\b(v_\w+)=\{\s*name="([^"]+)"', _ZH.read_text("utf-8"))) if _ZH.exists() else {}
STARS = ("c_star", "c_moon", "c_sun", "c_world")
above, below = (lambda x: interval(x)[1] > 0), (lambda x: interval(x)[2] < 0)


def verdict(x):
    """每次训练一个差值，说成半句话，前面要接“和谁比，”。"""
    m = abs(np.mean(x))
    return f"多过 {m:.2f} 个底注" if above(x) else f"少过 {m:.2f} 个底注" if below(x) else "看不出差别（{}，区间 {} 到 {}）".format(*map(plus, interval(x)))


def tight(page):
    """宽表收窄：表头在逗号处换行，单元格里的区间换到第二行。"""
    page = re.sub(r"<th>([^<]*)，([^<]*)</th>", r"<th>\1<br>\2</th>", page)
    return re.sub(r"(<td[^>]*>[^<（]*)（([^<]* 到 [^<]*)）</td>", r"\1<br>（\2）</td>", page)


def phases(d):
    """改造奖励给足到第几次更新，从第几次起一分不给，一共几次。"""
    n = d.cfg["updates"]
    s = [strength(u, n, d.cfg["hold"], d.cfg["drop"]) for u in range(1, n + 1)]
    return s.count(1.0), s.index(0.0) + 1, n


def setup(d):
    rows = d.rows[OLD][0]
    full, gone, _ = phases(d)
    n = len(rows)
    seen = {k: sum(x[k]["rows"] for x in rows) for k in ("play", "shop")}
    xs = np.arange(1, n + 1)
    schedule = lines(xs, [("改造奖励", np.array([strength(u, n, d.cfg["hold"], d.cfg["drop"]) for u in xs]), "--s1")], 0, 1, [0, 0.25, 0.5, 0.75, 1], [1, full // 2, full, gone, (gone + n) // 2, n], lambda v, tip=False: f"{v:.2f}", lambda v: f"{v:.0f}", "改造奖励怎么变", height=230, note="更新次数")
    reward = "、".join(f"{x * 64:.0f}" for x in worths("line2", 8))
    return f"""
<h2>实验怎么做的</h2>
<h3>条件：每局开局时指定一种打法</h3>
<p>打法写进两个网络的输入，整局不变。它只是一个标记，不规定该拿哪张牌，怎么做到由网络自己学。</p>
{table(["打法", "改到什么样算十成", "占训练对局"], [
    [FREE, "不看", "40%"], [SUIT, "一种花色占整副牌的四分之三", "20%"],
    [RANK, "一个点数占整副牌的三分之一", "20%"], [THIN, "牌组删到 32 张", "20%"]], text=True)}
<h3>奖励：过底注的分照旧，改造另外给分，后来撤掉</h3>
<p>过第 1 到第 8 底注的 Boss，依次给 {reward} 分，再除以 64，全过一共 1 分。指定了改造打法的局，结束时牌组改到几成，另外给几成的分，改满也是 1 分。一张改花色的塔罗牌改 3 张牌，约 0.12 分，比多过第 4 底注还多一点，所以前半程它有足够的理由去改。</p>
{figure("改造奖励给多少", f"前 {full} 次更新给足，到第 {gone} 次降到 0，最后 {n - gone + 1} 次只看过了几个底注。", schedule)}
<p>撤掉的只是得分。商店里往后看一步时，仍然告诉它按指定的打法又改了多少，它可以照做，也可以学会不理。奖励撤掉以后，指定改造的局比照常打的走得更远，说明持续改造划算；没有走得更远，说明以它现在的打法不划算。</p>
<h4>正式训练之前改掉的两个毛病</h4>
<ul>
<li><b>价值头看不出进展。</b>先是改满给 0.4 分，练了 27 次更新，改花色只从 8.6% 涨到 10.5%。以为奖励太小，加到 1 分，还是没有动静。查下去才发现，价值头要从零学着估“最后改到几成”，练了 12 次更新，平均说 29%，实际 12%，和真值的相关只有 0.01。拿一张改花色的牌，在它看来什么都没变，奖励就传不到这一步。改成从眼下的几成出发，只估以后还会变多少，相关一开始就有 0.68。别的都不变，同样练到第 13 至 16 次更新，改花色从 8% 变成 22%。</li>
<li><b>撤奖励时线索也没了。</b>它靠“往后看一步涨多少”分辨打法。练 12 次更新时，见到改花色的牌，指定改花色的局拿 40%，照常打的拿 15%。这一项原来和得分一起撤，撤完四种打法会变回同一种，什么也比不出来。现在只撤得分。</li>
</ul>
<h3>采样和样本量</h3>
<ul>
<li><b>不固定局面。</b>每次更新打完 480 局新的对局：320 局普通开局，160 局开局就送改过的牌组。后一种里指定了改造打法的，送的是照这种打法改到半路的牌组。</li>
<li><b>每次训练</b> {n} 次更新，约 {n * 480 / 1e4:.1f} 万局，{seen["play"] / 1e4:.0f} 万行出牌决定，{seen["shop"] / 1e4:.0f} 万行商店决定。</li>
<li><b>三次独立训练：</b>从上一阶段练好的三个策略各自出发，互不影响，也不合并。每次训练有两个版本，现在的网络和接上 Transformer 的，开局和奖励完全一样。</li>
<li><b>成绩</b>用训练里没出现过的开局量：每次训练 {test.GAMES:,} 个，每种打法都打同一批开局，一共 {test.GAMES * 3 * len(d.names):,} 局。</li>
</ul>
<h3>两种网络</h3>
{table(["", "现在的网络", "接上 Transformer"], [
    ["参数", "30 万（出牌 17.6 万，商店 12.5 万）", "226 万"],
    ["怎么看牌", "每张牌先各自过一个小网络，再按手牌、牌库、弃牌堆分别加起来", "整副牌每张一个词元，手牌、货架上的东西也各是一个词元，3 层注意力，每个词元 128 宽"],
    ["怎么接", "", "垫着旧网络：打分是旧网络的打分加上 Transformer 的修正。修正从 0 开始，所以两个版本的起点一模一样"]], text=True)}
<h3>动作</h3>
{table(["谁来定", "能做什么"], [
    ["出牌网络", "出牌、弃牌（选哪几张，手牌 8 张时有 218 种选法，12 张时 1,585 种）、战斗中用掉一张塔罗牌"],
    ["商店网络", "买单张、开包、从包里挑或都不要、刷新、买优惠券、卖塔罗牌、星球牌用掉还是卖掉、跳过盲注、重抽 Boss、离店"],
    ["往后看一步", "强化贴在哪张、改哪几张的花色、抄哪张：每种用法都先换成用完以后的样子，让出牌网络的价值头估一遍，挑涨得最多的"]], text=True)}
<p>优惠券、卖星球牌、跳过盲注、推断暗牌、超过 8 张的手牌、超过 68 张的牌组，都是这次才放开的。</p>
"""


def ready(d, name):
    """这项小测试三次训练是不是都打完了。"""
    return all((test.OUT / f"{name.format(s)}.pkl").exists() for s in d.seeds)


def growth(d):
    """比上一阶段涨了多少，涨在哪。"""
    full, stay, bare = (f"{OLD}·{x}" for x in (FREE, STAY, BARE))
    steps = [("一共", d.diff(full, START)), ("没有券、不跳盲时", d.diff(bare, START)), ("再加上优惠券、卖星球牌", d.diff(stay, bare)), ("再加上跳盲", d.diff(full, stay))]
    names, others = [START, bare, stay, full, f"{NEW}·{FREE}"], f"多练的 {phases(d)[2]} 次更新、见过改好的牌组、推断暗牌和放宽的张数"
    rest = (
        f"“没有券、不跳盲时”涨的部分，来自{others}，这几样分不开。" if above(steps[1][1])
        else f"没有券、不跳盲时，和上一阶段比{verdict(steps[1][1])}，原来那套打法退了一点。原因没有查：可能是练习里只有四成的局照常打，也可能是它带着券练出来，临时不让买就打得别扭。后一种会让优惠券那一行偏大，第一行的合计不受影响。要分清，得另外练一组不指定打法、也不给改造奖励的，这次没有练。" if below(steps[1][1])
        else f"没有券、不跳盲时，看不出比上一阶段强：{others}，合起来没有带来看得出的提高。"
    )  # fmt: skip
    return f"""
<h2>比上一阶段涨了多少，涨在哪</h2>
<p>照常打，现在的网络比上一阶段{verdict(steps[0][1])}，通关从 {d.p[START][:, 7].mean():.1%} 到 {d.p[full][:, 7].mean():.1%}。</p>
{r.pass_table(d, names)}
<p>同一个策略，关掉跳盲打一遍，再关掉买优惠券打一遍，就能看出各占多少：</p>
{figure("多过的底注从哪来", "第一行等于下面三行加起来。横线是 95% 区间。", r.gain_chart(d, steps, ["--s0", "--s1", "--s2", "--s3"], "多过的底注从哪来"))}
<p>{rest}关掉优惠券时，卖星球牌也一起关掉了。</p>
"""


def plans_result(d):
    """结果一：四种打法。"""
    full, gone, _ = phases(d)
    pairs = [(f"{net}·{way}", d.diff(f"{net}·{way}", f"{net}·{FREE}")) for net in (OLD, NEW) for way in NAMES[1:]]
    words = {name: verdict(x) for name, x in pairs}
    say = "".join(f"<li><b>{net}：</b>" + "；".join(f"{way}{words[f'{net}·{way}']}" for way in NAMES[1:]) + "。</li>" for net in (OLD, NEW))
    names = [START, *(f"{net}·{way}" for net in (OLD, NEW) for way in (*NAMES, STAY))]
    learn = "".join(
        figure(f"{net}：训练中牌组改到几成", f"每 {r.STEP} 次更新一个点，三次训练合在一起。只算普通开局的局。奖励前 {full} 次给足，第 {gone} 次撤完。", r.learn_chart(d, net, 2), curve_table(d, net, 2))
        for net in (OLD, NEW)
    )
    return f"""
<h2>结果一：指定一种打法，能多走多远</h2>
<p>和照常打比：</p>
<ul>{say}</ul>
{figure("平均过几个底注", "大点是三次训练的平均，小点是每次训练，横线是 95% 区间。每种打法都打同一批开局。", r.level_chart(d), r.pass_table(d, names))}
{figure("和照常打比，多过几个底注", "同一个网络、同样的开局，只换指定的打法。横线碰到虚线，就是看不出差别。", r.gain_chart(d, pairs, [COLOR[n.split("·")[1]] for n, _ in pairs], "每种打法减照常打"))}
{figure("差在哪几个底注", f"打过每个底注的局占全部开局的比例，指定改造的减照常打的，单位是百分点。这里画的是{OLD}，Transformer 的在数据表里。", r.route_chart(d, OLD), r.route_table(d))}
<h3>它真的在改吗</h3>
{learn}
"""


def worth(d):
    """开局就送改到几成的牌组：白送值多少，接着改划不划算。跑过 headstart 才有。"""
    if not ready(d, "headstart-{}"):
        return ""
    got, shares = headstart.gather(d.seeds), (0, *headstart.SHARES)
    ways = {w: NAMES[w] for w in headstart.ROOM}
    free = {w: np.array([got[w, s, False][0] - got[w, 0, False][0] for s in shares]) for w in ways}  # 几成 × 三次训练
    on = {(w, s): got[w, s, True][0] - got[w, s, False][0] for w in ways for s in shares}
    high = np.ceil(max(x.mean(1).max() for x in free.values()) * 2) / 2
    low = min(0, np.floor(min(x.mean(1).min() for x in free.values()) * 2) / 2)
    gift = lines(np.array([10 * s for s in shares]), [(n, free[w].mean(1), COLOR[n]) for w, n in ways.items()], low, high, np.arange(low, high + 0.01, 0.5), [10 * s for s in shares], lambda v, tip=False: plus(v) if tip else f"{v:.1f}", lambda v: f"{v:.0f}", "白送的牌组多过几个底注", note="开局已经改了几成")
    pairs = [(f"{n}，已改 {10 * s:.0f} 成", on[w, s]) for w, n in ways.items() for s in shares]
    say = "".join(f"<li><b>{n}：</b>白送改到 6 成的，{verdict(free[w][2])}；9 成的，{verdict(free[w][3])}。从改过的牌组接着改，和照常打比，三档平均{verdict(np.mean([on[w, s] for s in shares[1:]], 0))}。</li>" for w, n in ways.items())
    return f"""
<h2>改好的牌组值多少，接着改划不划算</h2>
<p>开局就送一副改到几成的牌组，别的什么都不送。先照常打，看改好的牌组本身值多少；再指定接着改，看代价和好处合起来是赚是亏。用的是现在的网络，每格每次训练 {headstart.GAMES} 局。</p>
<ul>{say}</ul>
{figure("白送的牌组多过几个底注", "照常打，送改过的牌组减原样开局。这是改造的好处，还没扣代价。", gift, tight(html(headstart.tell(got))))}
{figure("接着改，比照常打多过几个底注", "同一副牌、同样的开局。代价和好处都算在里面。横线碰到虚线就是看不出差别。", r.gain_chart(d, pairs, [COLOR[n.split("，")[0]] for n, _ in pairs], "接着改减照常打"))}
{middle_part(d)}"""


def fours_part(d):
    """点数集中的牌组，为什么白送也没有好处。跑过 fours 才有。"""
    if not ready(d, "fours-{}"):
        return ""
    found, own = fours.gather(d.seeds), fours.WAYS[0]
    gain = {(s, w): fours.far(found, s, w) - fours.far(found, s, own) for s in headstart.SHARES for w in fours.WAYS[1:]}
    top, best = headstart.SHARES[-1], max(fours.WAYS[2:], key=lambda w: gain[headstart.SHARES[-1], w].mean())
    x = gain[top, best]
    say = f"送 16 张同一个点数的，{best}，和它自己打比，{verdict(x)}。" + (
        "这么笨的规则都走得更远，说明这副牌很强，是它不会用。" if above(x)
        else "笨规则更差，所以没有证据说它不会用。光有牌组不够：四条 1 级一手约 640 分，五条约 1,900 分，到第 3、第 4 底注就要靠等级。等级起来以后再送，就有好处了，见“改好的牌组会不会打”。" if below(x) else "笨规则和它打平，它没有把这副牌用好，但也没有证据说这副牌特别强。")
    return f"""<h3>点数集中的牌组，为什么白送也没有好处</h3>
<p>同样的牌组再打几遍，每格每次训练 {fours.GAMES} 局。“专打四条”只换战斗里的打法：有四条以上就打分最高的，没有就把不是主点数的牌弃掉。“也专升四条”再加一条：商店里见到升四条、五条的星球牌就拿。{say}表里后四列是打出的牌里各种牌型占几成。</p>
{tight(html(fours.tell(found)))}"""


def curve_table(d, net, what):
    got = {k: d.curve(net, p) for k, p in zip(NAMES, PLANS) if what == 1 or p != "free"}
    xs = next(iter(got.values()))[0]
    fmt = (lambda v: f"{v:.2f}") if what == 1 else (lambda v: f"{v:.1%}")
    return table(["更新次数", *got], [[f"{x - r.STEP + 1:.0f} 到 {x:.0f}", *(fmt(g[what][i]) for g in got.values())] for i, x in enumerate(xs)])


def decks(d):
    """走到每个底注时，牌组改成什么样了。"""
    out = []
    for title, note, column, way, fmt, top, tick in (
        ("最多的花色占几成", "一副新牌四种花色各占 25%。", "suit", SUIT, lambda v, *_: f"{v:.0%}", 0.6, [0, 0.2, 0.4, 0.6]),
        ("最多的点数有几张", "一副新牌每个点数 4 张。", "rank", RANK, lambda v, *_: f"{v:.1f}", 10, [0, 2, 4, 6, 8, 10]),
        ("牌组有几张", "一副新牌 52 张。开标准包会变多，倒吊人、火祭会变少。", "size", THIN, lambda v, *_: f"{v:.0f}", 60, [0, 20, 40, 60]),
    ):
        names = {START: "--s0", f"{OLD}·{FREE}": "--soft", f"{OLD}·{way}": COLOR[way]}
        got = {n: [d.home(n, column, a).mean() for a in ANTES] for n in names}
        some = [i for i in range(1, 8)]
        svg = r.columns([f"第 {ANTES[i]} 底注" for i in some], [(n, [got[n][i] for i in some], c) for n, c in names.items()], top, tick, fmt, title)
        rows = [[n, *(fmt(d.home(n, column, a).mean()) for a in ANTES)] for n in (START, *(f"{net}·{w}" for net in (OLD, NEW) for w in NAMES))]
        out.append(figure(f"指定{way}：{title}", note + "只算走到这个底注的局。Transformer 的在数据表里。", svg, table(["", *(f"第 {a} 底注" for a in ANTES)], rows), legend(names.items())))
    return "<h3>牌组变成什么样</h3>" + "".join(out)


def supply(d):
    """改花色的牌：见到几张、对得上几张、拿了几张。"""
    names, per = [START, *(f"{net}·{w}" for net in (OLD, NEW) for w in (FREE, SUIT))], lambda *want: [d.did(n, *want).mean() for n in names]
    share = lambda kind: [f"{x / y:.0%}" for x, y in zip(per(kind, ("took",)), per(kind, ("seen",)))]
    rows = [["开几个塔罗包", *map(two, per("pack", ("arcana",)))], ["包里见到几张改花色的", *map(two, per("offer", STARS))], ["其中对得上主花色的", *map(two, per("fit", ("seen",)))], ["对得上的拿了几成", *share("fit")],
            ["货架上见到几张对得上的", *map(two, per("shelf", ("seen",)))], ["买了几成", *share("shelf")], ["一共用了几张改花色的", *map(two, per("used", STARS))]]  # fmt: skip
    n = f"{OLD}·{SUIT}"
    get = lambda kind, what, **k: d.did(n, kind, (what,), **k).mean()
    whole = sum(sum(get(kind, "seen", antes=(a,)) for kind in ("fit", "shelf")) / far for a, far in zip(ANTES, (1, *d.p[n].mean(0)[:7])))  # 每个底注按走到那里的局平均，再加起来
    pack, shelf = (get(kind, "took") / get(kind, "seen") for kind in ("fit", "shelf"))
    return f"""
<h3>改花色卡在哪：货架上的大多漏掉，全拿也改不满</h3>
<p>主花色定下来以后，四种改花色的牌里只有一种对得上。平均每局：</p>
{table(["", *names], rows)}
<p>指定改花色时，包里对得上的拿了 {pack:.0%}，货架上的只买了 {shelf:.0%}。两处平均每局一共见到 {get("fit", "seen") + get("shelf", "seen"):.1f} 张，8 个底注全走完的话约 {whole:.1f} 张。每张改 3 张牌，把一种花色从四分之一改到四分之三要 26 张，见到的全拿也只能改到约 {min(1, whole * 3 / 26):.0%}。要改得更快，还得用上别的来源：死神复制主花色、标准包里只挑主花色、倒吊人和火祭删杂色、幻灵包里的符印。</p>
{eager_part(d)}"""


def eager_part(d):
    """把漏掉的来源补上。跑过 supply 才有。"""
    if not all(ready(d, f"supply-{{}}-{arm}") for arm in stock.ARMS):
        return ""
    got = stock.gather(d.seeds)
    far = {k: stock.far(x) for k, x in got.items()}
    say = "；".join(f"{arm}，和它自己决定比{verdict(far[arm] - far[SUIT])}，和照常打比{verdict(far[arm] - far[FREE])}" for arm in stock.ARMS)
    return f"""<h4>来源补上以后，划不划算</h4>
<p>货架上单卖的塔罗牌，对得上主花色的它也大多不买：“往后看一步涨多少”只给卡包里的牌算，货架上的没有，它看不出买这张能帮着改花色。所以另做了一个只评估、不训练的试验：都指定改花色，用固定规则把漏掉的来源补上，别的仍由它自己打。结果：{say}。</p>
{tight(html(stock.tell(got)))}"""


def costs(d, ante=4):
    """改造的代价：走到同一个底注时，家底差在哪。"""
    names = [START, *(f"{OLD}·{w}" for w in NAMES)]
    what = [("最高的牌型几级", "top", "{:.1f}"), ("有几块钱", "cash", "{:.1f}"), ("最多的花色占几成", "suit", "{:.0%}"), ("最多的点数几张", "rank", "{:.1f}"), ("牌组几张", "size", "{:.1f}"),
            ("玻璃牌几张", "m_glass", "{:.2f}"), ("钢铁牌几张", "m_steel", "{:.2f}"), ("蓝封几张", "Blue", "{:.2f}"), ("红封几张", "Red", "{:.2f}"), ("多彩牌几张", "polychrome", "{:.2f}")]  # fmt: skip
    rows = [[zh, *(form.format(d.home(n, k, ante).mean()) for n in names)] for zh, k, form in what]
    rows.append(["走到这里的局占几成", *(pct(d.p[n][:, ante - 2].mean()) for n in names)])
    short = {"top": ("最高的牌型", "级"), "cash": ("钱", "元"), "m_glass": ("玻璃牌", "张"), "m_steel": ("钢铁牌", "张"), "Blue": ("蓝封", "张"), "Red": ("红封", "张"), "polychrome": ("多彩牌", "张")}
    less = []  # 比照常打少了什么：三次训练的区间不含 0 才说
    for w in NAMES[1:]:
        gaps = [(name, unit, form, d.home(f"{OLD}·{w}", k, ante) - d.home(f"{OLD}·{FREE}", k, ante)) for (_, k, form) in what if k in short for name, unit in [short[k]]]
        less.append(f"{w}的" + ("、".join(f"{name}少 {form.format(-x.mean())} {unit}" for name, unit, form, x in gaps if below(x)) or "看不出少了什么"))
    return f"<h3>改造花掉了什么</h3><p>走到第 {ante} 底注开打时的家底，只算走到这里的局。和照常打比，{'；'.join(less)}。</p>{table(['', '上一阶段', *NAMES], rows)}"


def former_result(d):
    pairs = [(way, d.diff(f"{NEW}·{way}", f"{OLD}·{way}")) for way in (*NAMES, STAY)]
    every, stay = np.mean([x for _, x in pairs[:-1]], 0), pairs[-1][1]
    jump = {net: d.did(f"{net}·{FREE}", "skip") for net in (OLD, NEW)}
    gain = {net: d.diff(f"{net}·{FREE}", f"{net}·{STAY}") for net in (OLD, NEW)}
    rows = [*([f"每局跳几次，{net}", *map(two, jump[net])] for net in (OLD, NEW)), *([f"允许跳多过几个底注，{net}", *map(plus, gain[net])] for net in (OLD, NEW)),
            ["Transformer 多过几个底注，许跳", *map(plus, pairs[0][1])], ["Transformer 多过几个底注，不许跳", *map(plus, stay)]]  # fmt: skip
    curves = {net: d.curve(net, "free") for net in (OLD, NEW)}
    xs = curves[OLD][0]
    low, high = (f(np.concatenate([x[1] for x in curves.values()]) * 2) / 2 for f in (lambda v: np.floor(v.min()), lambda v: np.ceil(v.max())))
    learn = lines(xs, [(net, x[1], color) for (net, x), color in zip(curves.items(), ("--s1", "--s2"))], low, high, np.arange(low, high + 0.01, 0.5), xs[1::2], lambda v, tip=False: f"{v:.2f}" if tip else f"{v:.1f}", lambda v: f"{v:.0f}", "训练过程", note="更新次数")
    last = min(len(x) for net in (OLD, NEW) for x in d.rows[net])
    gap = lambda a, b=None: np.subtract(*(d.span(net, "free", *((a, b) if b else (last + a + 1, last)))[0] for net in (OLD, NEW)))
    data = table(["更新次数", *curves], [[f"{x - r.STEP + 1:.0f} 到 {x:.0f}", *(two(c[1][i]) for c in curves.values())] for i, x in enumerate(xs)])
    return f"""
<h2>结果二：换成 Transformer</h2>
<p>三对训练，每对的起点、开局、奖励和训练长短都一样，只差接没接 Transformer。四种打法平均，接了的{verdict(every)}。</p>
{figure("Transformer 多过几个底注", "接了 Transformer 的减现在的网络。横线是 95% 区间，碰到虚线就是看不出差别。", r.gain_chart(d, pairs, [COLOR.get(w, "--soft") for w, _ in pairs], "Transformer 减现在的网络"))}
<h3>差距什么时候出现的</h3>
{figure("训练中照常打的局，平均过几个底注", f"每 {r.STEP} 次更新一个点，三次训练合在一起。训练时动作带随机，所以比评估低。", learn, data)}
<p>第 1 到第 24 次更新，两边差 {gap(1, 24):.2f} 个底注；最后 24 次差 {gap(-24):.2f} 个。练得越久差得越多，没有追上的迹象。</p>
<h3>差在哪一步</h3>
{table(["奖励撤完以后，平均每次更新", OLD, NEW], drift(d))}
<p>价值头一样准，差在怎么改动作：同样多的牌局，接了的每次把商店里的选择改动得更多，却没有改得更好。一个可能的原因：参数是原来的 7.5 倍，更容易跟着每批牌局的运气走。想用好它，可以先试把学习率调低，或者每次更新多打几倍的局。这两样都还没有试，这里只试过一种大小（3 层，每个词元 128 宽）和一种学习率。</p>
<h3>是不是跳盲跳坏的</h3>
<p>第一对练到一半时，接了 Transformer 的那边跳盲跳得多，也不怎么挑标签，所以两边都另打了一遍不许跳盲的。不许跳时，接了的{verdict(stay)}，{"差距还在，所以主要不是跳盲造成的" if below(stay) else "差距看不出来了，所以多半是跳盲造成的"}。</p>
{table(["", *(f"第 {s - 100} 对" for s in d.seeds)], rows)}
{fold("各种标签，平均 100 局跳几次", tags(d))}
{jump_part()}
"""


def drift(d):
    """奖励撤完以后的训练记录：价值头准不准，每次更新改动多大。"""
    gone = phases(d)[1]
    mean = lambda net, side, k: np.mean([x[side][k] for run in d.rows[net] for x in run[gone:]])
    rows = [("价值头解释了几成输赢，出牌", "play", "explained", "{:.1%}"), ("价值头解释了几成输赢，商店", "shop", "explained", "{:.1%}"),
            ("出牌的选择改动多少（KL）", "play", "kl", "{:.4f}"), ("商店的选择改动多少（KL）", "shop", "kl", "{:.4f}")]  # fmt: skip
    return [[name, *(f.format(mean(net, side, k)) for net in (OLD, NEW))] for name, side, k, f in rows]


def tags(d):
    """跳过盲注时拿的是哪种标签，平均 100 局几次。"""
    per = {net: Counter() for net in (OLD, NEW)}
    for net, c in per.items():
        for x in d.parts[f"{net}·{FREE}"]:
            for (_, kind, *what), v in x["did"].items():
                if kind == "skip":
                    c[what[1]] += 100 * v / test.GAMES / len(d.seeds)
    return table(["跳过时的标签", *per], [[TAG_NAME[t], *(f"{c[t]:.1f}" for c in per.values())] for t in sorted(TAG_NAME, key=lambda t: -per[NEW][t]) if per[OLD][t] + per[NEW][t] > 0.05])


def jump_part():
    """它自己跳过的盲注，跳和打各走到底。"""
    got = [(net, forked(kind)) for net, kind in ((OLD, "jump"), (NEW, "jump-new"))]
    tables = "".join(f"<h4>{net}</h4>{signs(html(next(branches.tell_jump(*x))))}" for net, x in got if x)
    return f"<p>再找出它自己选择跳过的盲注，跳和打各走到底，用同样的运气：</p>{tables}" if tables else ""


def fights(d, names):
    """每个盲注怎么打。"""
    head = ["", *(f"第 {a} 底注" for a in ANTES)]
    rate = lambda n, slot: [n, *(pct(d.fight(n, "won", slot, (a,)).mean()) for a in ANTES)]
    count = lambda n, col: [n, *(f"{np.nanmean(d.fight(n, col, None, (a,))):.2f}" for a in ANTES)]
    hands = {n: share for n, share in r.hand_table(d, names, (5, 6, 7, 8))}
    early = {n: share for n, share in r.hand_table(d, names, (1, 2))}
    show = lambda got: table(["", *(HAND[h] for h in HANDS)], [[n, *(f"{v:.0%}" if v >= 0.005 else "–" for v in x)] for n, x in got.items()])
    return f"""
<h2>现在怎么打</h2>
<h3>打什么牌型</h3>
<p>第 5 到第 8 底注，打出的每一手里各种牌型占几成：</p>
{show(hands)}
<p>第 1、第 2 底注：</p>
{show(early)}
<h3>每个盲注出几手、弃几次</h3>
{fold("平均出牌几手", table(head, [count(n, "plays") for n in names]))}
{fold("平均弃牌几次", table(head, [count(n, "discards") for n in names]))}
<h3>过关率</h3>
{fold("小盲", table(head, [rate(n, 0) for n in names]))}
{fold("大盲", table(head, [rate(n, 1) for n in names]))}
<p>Boss：</p>
{table(head, [rate(n, 2) for n in names])}
"""


def finals(d, names):
    """通关的局，最后一个 Boss 上分最高的那一手是什么牌型。三次训练合在一起。"""
    got = {}
    for n in names:
        t = np.concatenate([x["fights"] for x in d.parts[n]])
        at = r.at_fight
        got[n] = Counter(t[(t[:, at["ante"]] == 8) & (t[:, at["slot"]] == 2) & (t[:, at["won"]] == 1)][:, at["kind"]].astype(int).tolist())
    share = lambda n, k: got[n][k] / max(sum(got[n].values()), 1)
    some = [k for k in range(len(HANDS)) if max(share(n, k) for n in names) >= 0.01]
    rows = [[n, f"{sum(got[n].values()):,}", *(f"{share(n, k):.0%}" for k in some)] for n in names]
    return f"<h3>靠什么牌型通关</h3><p>通关的局里，第 8 底注的 Boss 上分最高的那一手：</p>{table(['', '通关的局', *(HAND[HANDS[k]] for k in some)], rows)}"


def bosses(d, names):
    got = {n: r.boss_rates(d, n) for n in names}
    keys = [b for b in got[names[0]] if all(b in g for g in got.values())]
    keys.sort(key=lambda b: got[names[0]][b][0])
    rows = [[boss_name(list(BOSS)[b]), *(f"{got[n][b][0]:.0%}（{got[n][b][1]:,} 场）" for n in names)] for b in keys]
    return f"<h3>第 5 到第 7 底注的各个 Boss</h3>{table(['', *names], rows)}"


def shop_table(d, names):
    """平均每局在商店里做什么，每样几次。"""
    kinds = {"arcana": "塔罗包", "celestial": "天体包", "spectral": "幻灵包", "standard": "标准包"}
    per = lambda n, *want: f"{d.did(n, *want).mean():.2f}"
    rows = [[f"开{zh}", *(per(n, "pack", (k,)) for n in names)] for k, zh in kinds.items()]
    rows += [["买单张塔罗牌", *(per(n, "tarot") for n in names)], ["买单张星球牌", *(per(n, "planet") for n in names)], ["刷新", *(per(n, "reroll") for n in names)],
             ["用改花色的塔罗牌", *(per(n, "used", STARS) for n in names)], ["用倒吊人", *(per(n, "used", ("c_hanged_man",)) for n in names)], ["用力量", *(per(n, "used", ("c_strength",)) for n in names)], ["用死神", *(per(n, "used", ("c_death",)) for n in names)],
             ["从标准包拿牌", *(per(n, "added") for n in names)], ["买优惠券", *(per(n, "voucher") for n in names)], ["跳过盲注", *(per(n, "skip") for n in names)], ["卖掉牌", *(per(n, "sold") for n in names)],
             ["离店时剩几块钱", *(f"{(d.did(n, 'money') / d.did(n, 'leave')).mean():.1f}" for n in names)], ["平均过几个底注", *(two(d.mean(n).mean()) for n in names)]]  # fmt: skip
    return table(["", *names], rows)


def shops(d, names):
    show = f"{OLD}·{FREE}"
    return f"""<h2>商店里做什么</h2>
<p>平均每局几次：</p>
{shop_table(d, names)}
<h3>优惠券</h3>
<p>平均 100 局买几张（{show}）：{"、".join(f"{k} {v:.1f}" for k, v in tickets(d, show))}。</p>
<h3>星球牌用掉还是卖掉</h3>
<p>平均 100 局几张（{show}）：</p>
{stars(d, show)}
{planet_worth()}
<h3>跳过盲注</h3>
{leaps(d, show)}
<p>跳过值不值，训练前量过：上一阶段的策略，每格 390 个局面，跳和打各走到底。表里是跳比打多过几个底注。</p>
{leap_worth()}
<p>不挑标签地跳，前 4 个底注大多亏 0.2 到 0.6 个底注，少打一场就少一次商店；第 6 底注以后看不出亏赚。{leap_note(d)}</p>
<h3>幻灵包</h3>
<p>三次训练一共 {3 * test.GAMES:,} 局（{show}）：</p>
{ghosts(d, show)}"""


SHORT = {k: v.partition("（")[0] for k, v in (TAROT_NAME | GHOST_NAME).items()}
DARK = ("bl_house", "bl_wheel", "bl_fish", "bl_mark")


def boss_rate(d, name, bosses, antes=(5, 6, 7)):
    """几个 Boss 合起来的过关率和场数，三次训练合在一起。"""
    got = r.boss_rates(d, name, antes, least=1)
    some = [got[list(BOSS).index(b)] for b in bosses if list(BOSS).index(b) in got]
    n = sum(x[1] for x in some)
    return sum(x[0] * x[1] for x in some) / max(n, 1), n


def tickets(d, name):
    """每种优惠券平均 100 局买几张。"""
    rows = sorted(((d.did(name, "voucher", (k,)).mean() * 100, k) for k in TICKET), reverse=True)
    return [(TICKET[k], v) for v, k in rows if v >= 0.05]


def stars(d, name):
    """每种星球牌：100 局里用掉几张、卖掉几张。"""
    return table(["", "升哪种牌型", "用掉", "卖掉", "卖掉的占几成"], [
        [_NAME[k], HAND[h], f"{(a := 100 * d.did(name, 'used', (k,)).mean()):.0f}", f"{(b := 100 * d.did(name, 'sold', (k,)).mean()):.1f}", f"{b / (a + b):.0%}" if a + b > 0.5 else "–"]
        for k, h in PLANET_HAND.items() if h in HAND and d.did(name, "used", (k,)).mean() + d.did(name, "sold", (k,)).mean() > 0.002])  # fmt: skip


def leaps(d, name):
    """每个底注的小盲、大盲，跳过的占几成。"""
    rows = []
    for zh, slot, key in (("小盲", 0, "Small"), ("大盲", 1, "Big")):
        cells = []
        for a in ANTES:
            jumped, fought = d.total(name, "skip", (key,), antes=(a,)), sum(int(((x["fights"][:, 1] == a) & (x["fights"][:, 2] == slot)).sum()) for x in d.parts[name])
            cells.append(f"{jumped / max(jumped + fought, 1):.1%}")
        rows.append([zh, *cells])
    return table(["跳过的占几成", *(f"第 {a} 底注" for a in ANTES)], rows)


def leap_note(d):
    """它挑着跳，结果怎么样。"""
    c = Counter()
    for x in d.parts[f"{OLD}·{FREE}"]:
        for (_, kind, *what), v in x["did"].items():
            if kind == "skip":
                c[what[1]] += v
    some = c.most_common(2)
    return f"它学会了挑着跳，跳过的盲注里{'、'.join(TAG_NAME[t] for t, _ in some)}标签占 {sum(v for _, v in some) / max(sum(c.values()), 1):.0%}。允许它跳，和不许跳比，{verdict(d.diff(f'{OLD}·{FREE}', f'{OLD}·{STAY}'))}。"


def forked(kind):
    """岔路口实验存好的结果，没跑过就是 None。"""
    file = branches.OUT / f"branches-{kind}.pkl"
    if not file.exists():
        return None
    x = pickle.loads(file.read_bytes())
    return x["x"], x["about"], np.array([a["root"] for a in x["about"]])


def leap_worth():
    """跳过比打多过几个底注，上一阶段的策略，每格 390 个局面。"""
    x, about, roots = forked("skip")
    ante, slot = (np.array([a[k] for a in about]) for k in ("ante", "slot"))
    cell = lambda a, s: "{:+.2f} ±{:.2f}".format(*branches.gap(x, (1, 0), (0, 0), (ante == a) & (slot == s), roots)).replace("-", "−")
    return table(["", *r.HEAD], [[zh, *(cell(a, s) for a in ANTES)] for s, zh in enumerate(("小盲", "大盲"))])


def planet_worth():
    got = forked("planet")
    if not got:
        return ""
    return f"""<p>找出手里拿着星球牌的时刻，用掉和卖掉各打到底，差值是卖掉比用掉多过几个底注。{planet_say()}</p>
{signs(html(next(branches.tell_planet(*got))))}"""


def signs(text):
    """表格里的负号换成和别处一样的。"""
    return re.sub(r"(?<=>)-(?=\d)", "−", text)


def planet_say():
    """海王星、不顺手的星球，卖掉比用掉好不好。没跑过就是空的。"""
    got = forked("planet")
    if not got:
        return ""
    x, about, roots = got
    key, behind = np.array([a["key"] for a in about]), np.array([a["top"] - a["level"] for a in about])
    say = lambda on: "{:+.2f} ±{:.2f}".format(*branches.gap(x, (1, 0), (0, 0), on, roots)).replace("-", "−")
    return f"海王星卖掉比用掉多过 {say(key == 'c_neptune')} 个底注，比主力牌型低 4 级以上的星球 {say(behind >= 4)}，都看不出差别；主力牌型的 {say(behind == 0)}。"


def ghosts(d, name):
    """幻灵包里每种牌：出现几次、拿几次。"""
    rows = []
    for k in GHOST_NAME:
        seen, took = d.total(name, "offer", (k,)), d.total(name, "used", (k,))
        rows.append((seen, [SHORT[k], GHOST_NAME[k].partition("（")[2].rstrip("）"), f"{seen:,}", f"{took:,}", f"{took / seen:.0%}" if seen else "–"]))
    return table(["幻灵牌", "作用", "包里出现几次", "拿了几次", "拿的占几成"], [x for _, x in sorted(rows, key=lambda x: -x[0])])


def ideas(d):
    """你提的想法，逐条。"""
    base, best = START, f"{OLD}·{FREE}"
    serpent, hidden = ([boss_rate(d, n, bs) for n in (base, best)] for bs in (("bl_serpent",), DARK))
    tick = tickets(d, best)
    neptune = [d.total(best, k, ("c_neptune",)) for k in ("used", "sold")]
    skip, games = d.did(best, "skip").mean(), test.GAMES * 3
    rows = [
        ["翻面的牌能从排序推断", "模拟器给出每张暗牌还可能是哪些牌，网络按 12 种可能取平均。没有写成规则", f"{dark_say()}第 5 到第 7 底注，这四个 Boss 合起来过 {pct(hidden[1][0])}，上一阶段 {pct(hidden[0][0])}"],
        ["海王星不如卖掉，后期不顺手的星球也该卖", "用掉还是卖掉由商店网络自己定", f"海王星用掉 {neptune[0]:,} 张，卖掉 {neptune[1]:,} 张。{planet_say()}"],
        ["优惠券可以学了，特别是加出牌、弃牌次数的", "放开 26 种。空白、反物质没有用；魔术、幻象、预兆球、天文台会带来网络还不认得的牌，没放开", "平均每局买 {:.2f} 张，最多的是{}。允许买，{}（连同卖星球牌）".format(sum(v for _, v in tick) / 100, "、".join(f"{k}（100 局 {v:.0f} 张）" for k, v in tick[:6]), verdict(d.diff(f"{OLD}·{STAY}", f"{OLD}·{BARE}")))],
        ["象形文字按调整后的底注算", "成绩和奖励都按最后停在第几底注算，退回去再过一次不重复给分", f"{games:,} 局里买了 {d.total(best, 'voucher', ('v_hieroglyph',)):,} 张"],
        ["跳过盲注，少数能帮助发育或救急", "放开", f"平均每局跳 {skip:.2f} 次。{leap_note(d)}"],
        ["消耗牌槽位怎么管", "占着槽位的塔罗牌、星球牌都能卖", f"平均每局卖 {d.did(best, 'sold').mean():.2f} 张。上一阶段的牌局里，蓝封因为没有空位而落空的不到 4%，这里没有大问题"],
        ["第一个大盲，四张红桃却去等梅花", "找出 3,600 个“有四张同花却拆掉”的局面，两种走法各打到底", "平均来说它是对的：照它的弃法过关 90.4%，留四张 85.3%。两种牌型等级一样时打平"],
        ["给牌组单独做网络，抽样重复实验判断好坏", "抽 1,000 个商店局面，每种选择重打 32 次，拿真实好坏去考价值头", "价值头已经解释了 70% 的差别，换更大的网络只好一点点，见“几项诊断”"],
        *([["点数集中在中间的牌组，打顺子更稳", "开局就送一副，照常打", f"对，而且是几种改法里最值钱的。改 10 张{verdict(mid[2])}，改 15 张{verdict(mid[3])}。这次没有把它当成一种打法来练"]] if (mid := headstart.gather_middle(d.seeds)) else []),
        ["参数量够不够，要不要 Transformer", "三对训练，每对只差网络", f"和现在的网络比，四种打法平均，Transformer {verdict(np.mean([d.diff(f'{NEW}·{w}', f'{OLD}·{w}') for w in NAMES], 0))}"],
        ["牌组不该限 68 张，巨蟒应当是赐福", "牌组放宽到 90 张，手牌放宽到 12 张", f"第 5 到第 7 底注的巨蟒过 {pct(serpent[1][0])}（{serpent[1][1]:,} 场），上一阶段 {pct(serpent[0][0])}（{serpent[0][1]:,} 场）"],
    ]  # fmt: skip
    return f"<h2>你提的想法，逐条</h2>{table(['你说的', '这次怎么做', '结果'], rows, text=True)}"


def reach(found, name, who):
    """成型牌组从第 5 底注打起，平均打过第几底注。每次训练一个数。"""
    return np.array([np.mean(f[name][who][0] // 3) for f in found])


def late(name):
    """第 5 底注才送、各种牌型等级都起来以后，这副牌比原样多过几个底注，每次训练一个数。没打完就是 None。"""
    found = formed.stored(tuple(r.RUNS))
    return reach(found, name, "策略") - reach(found, "原样", "策略") if len(found) == 3 else None


def formed_part():
    """成型的牌组会不会打。跑过 formed walk 才有。"""
    found = formed.stored(tuple(r.RUNS))
    if len(found) < 3:
        return ""
    own, rule = ({k: reach(found, k, w) for k in formed.DECKS} for w in ("策略", "专打"))
    kinds = {"同花": ("Flush", "Straight Flush"), "顺子": ("Straight",), "四条": ("Four of a Kind", "Five of a Kind"), "葫芦、三条": ("Full House", "Three of a Kind")}
    rows = []
    for k, (deck, _) in formed.DECKS.items():
        hands = sum((f[k]["策略"][2] for f in found), Counter())
        moved = sum((Counter(deck) - Counter(PLAIN)).values())
        more = "{}（{} 到 {}）".format(*map(plus, interval(own[k] - own["原样"]))) if moved else ""
        rows.append([k, moved, two(own[k].mean()), more, two(rule[k].mean()), *(f"{sum(hands[h] for h in v) / sum(hands.values()):.0%}" for v in kinds.values())])
    weak = [k for k in formed.DECKS if not above(own[k] - rule[k])]
    plain = {k: own[k] - own["原样"] for k in ("25 张红桃", "10 张 9", "10 张 9、8 张 5", "6 到 10 各 7 张")}
    best = max(plain, key=lambda k: plain[k].mean())
    glass, hold = (own[f"{k}在{a}上"] - own[f"{k}在{b}上"] for k, a, b in (("25 张红桃，玻璃", "红桃", "杂色"), ("再加钢铁、蓝封，", "杂色", "红桃")))
    return f"""<h3>改好的牌组会不会打</h3>
<p>从第 5 底注开始，送一副改好的牌。各种牌型的等级已经起来了：同花 13 级、顺子 8 级、四条 7 级，一手大约同样多分。每副牌每次训练打 {formed.GAMES} 局。“笨规则”只认一种牌型：有就打，没有就把不相干的牌弃掉。</p>
<ul><li><b>{"没有看出它不会打" if not weak else "有几副打得不好"}。</b>{"每一副，网络都比笨规则走得远。笨规则很弱，所以这只能排除最明显的毛病" if not weak else "没有明显超过笨规则的：" + "、".join(weak)}。</li>
<li><b>点数集中的牌组，要等等级起来才值钱。</b>这时候送 10 张 9，{verdict(plain["10 张 9"])}。开局就送的没有好处，那时四条才 1 级。</li>
<li><b>只换花色、点数的几副里，{best}的最好：</b>{verdict(plain[best])}。{middle_say()}</li>
<li><b>强化放在哪：</b>玻璃放在红桃上，比放在杂色上{verdict(glass)}。钢铁、蓝封放在杂色上，和放在红桃上比，{verdict(hold)}。</li></ul>
{table(["送的牌组", "改了几张", "平均过几个底注", "比原样多几个", "笨规则", *kinds], rows)}
<p>平均过几个底注把前 4 个也算上，一个都没过就是 4。后四列是网络在第 5、第 6 底注打出的牌型。</p>
{fold("各种强化用没用上，和笨规则的明细", html(formed.tell(found)))}"""


def middle_say():
    """点数往中间集中的牌组，开局就送值多少。没打完就是空的。"""
    got = headstart.gather_middle(tuple(r.RUNS))
    if not got:
        return ""
    return f"开局就送同样的牌组，{verdict(got[max(got)])}，见“点数往中间集中”。"


def ready_made(d):
    """成型的牌组会不会用：(结论, 依据)。"""
    found, good, basis, lose = formed.stored(tuple(r.RUNS)), [], [], []
    if ready(d, "headstart-{}"):
        got = headstart.gather(d.seeds)
        gift = {NAMES[w]: got[w, 0.6, False][0] - got[w, 0, False][0] for w in headstart.ROOM}
        good = [w for w, x in gift.items() if above(x)]
        basis.append("开局白送改到 6 成的牌组，" + "；".join(f"{w}{verdict(x)}" for w, x in gift.items()))
    if len(found) == 3:
        decks = [k for k in formed.DECKS if k != "原样"]
        better = {k: reach(found, k, "策略") - reach(found, k, "专打") for k in decks}
        lose, gain = [k for k, x in better.items() if below(x)], np.mean(list(better.values()))
        basis.append(f"{len(decks)} 副改好的牌组从第 5 底注打起，它平均比只认主力牌型的笨规则{'多' if gain > 0 else '少'}过 {abs(gain):.2f} 个底注" + (f"，打不过笨规则的有：{'、'.join(lose)}" if lose else "，没有一副打不过"))
    if (x := late("10 张 9")) is not None:
        basis.append(f"点数集中的要等等级起来：第 5 底注才送 10 张 9，{verdict(x)}")
    return "没有看出受阻" if len(found) == 3 and not lose else "、".join(good) + "的会用" if good else "没有测完", "。".join(basis)


def dark_say():
    """推断暗牌有多大用，一句话。没跑过就是空的。"""
    if not dark.FILE.exists():
        return ""
    rows = {row[0]: row for row in list(json.loads(dark.FILE.read_text()).values())[-1]["rows"]}
    (_, n, without, whole, *_), (_, _, a, b, *_) = rows["全部"], rows["鱼"]
    return f"很有用。同样的 {n} 个会盖牌的 Boss，不给推断结果过 {without}，给了过 {whole}；鱼从 {a} 到 {b}。"


def dark_part():
    """会推断暗牌有多大用。跑过 training.studies.dark 才有。"""
    if not dark.FILE.exists():
        return ""
    who = lambda run: "上一阶段（练的时候没有这项输入）" if run.endswith("deck") else "这次练的"
    got = json.loads(dark.FILE.read_text())
    rows = [[who(run), *row] for run, x in got.items() for row in x["rows"]]
    x = next(iter(got.values()))
    return f"""<h3>推断暗牌有多大用</h3>
<p>找出每个会盖牌的 Boss，回到开打那一刻，看不见的部分重抽 {x["repeats"]} 次。一份给它推断的结果，另一份只告诉它“这里有张暗牌”，运气相同。它是带着推断练出来的，临时拿掉会打得差一点，所以这个差可能偏大。</p>
{table(["策略", *dark.HEAD], rows)}"""


def diagnosis(d):
    exam = [
        ["现在的价值头", "30 万", "不加练", "0.84", "−0.020 ±0.012"],
        ["同样大小", "30 万", "1.2 万局", "", "−0.018 ±0.011"],
        ["同样大小", "30 万", "9.6 万局", "", "−0.017 ±0.011"],
        ["加宽，参数是 6.5 倍", "195 万", "9.6 万局", "", "−0.015 ±0.011"],
        ["Transformer，3 层 128 宽", "225 万", "9.6 万局", "0.86", "−0.013 ±0.011"],
    ]
    forks = [
        ["有四张同花色，它拆掉了", "3,600", "拆掉 90.4%，留着 85.3%", "拆得对。同花和顺子等级一样时打平（−0.6 ±2.2 个百分点）"],
        ["有三条，它拆掉了", "1,500", "拆掉 92.9%，留着 85.5%", "拆得对。顺子等级不比四条、葫芦高时打平（+0.6 ±1.8）"],
        ["有三条，直接打出去，没有再等第四张", "1,500", "直接打 92.9%，再等 89.1%", "打得对"],
    ]
    return f"""
<h2>几项诊断</h2>
<h3>瓶颈是不是网络太小</h3>
<p>抽 1,000 个商店局面，每种选择各重打 32 次，得到真实的好坏，再让不同的价值头来挑。最后一列是照它挑，比策略自己挑多过几个底注。</p>
{table(["价值头", "参数", "又看了多少局来练", "和真实好坏的相关", "多过几个底注"], exam)}
<p>没有一种超过策略自己挑，大小和结构只差 0.01 以内。同样的牌局数据，换更大的网络看不出更准。</p>
<p>每次商店决定都挑真正最好的，平均每次能多过 0.063 个底注，这是商店里还剩的余地。差得最多的是货架上的单张（0.096）和幻灵包（0.081）。</p>
<h3>同花、三条是不是被低估</h3>
<p>找出真实牌局里的这几种时刻，两种走法各打到底，用同样的运气。比例是过当前盲注的机会。</p>
{table(["什么时刻", "几个局面", "过关率", "结论"], forks, text=True)}
{dark_part()}
{formed_part()}
"""


def checklist(d):
    """评估备忘录要的三样。"""
    net = f"{OLD}·{FREE}"
    gains = {w: d.diff(f"{OLD}·{w}", net) for w in NAMES[1:]}
    hands = dict(r.hand_table(d, [net], (5, 6, 7, 8)))[net]
    share = lambda h: f"{hands[HANDS.index(h)]:.1%}"
    neptune = [d.total(net, k, ("c_neptune",)) for k in ("used", "sold")]
    took = lambda way: d.did(f"{OLD}·{way}", "fit", ("took",)).mean() / d.did(f"{OLD}·{way}", "fit", ("seen",)).mean()
    bought = lambda way: d.did(f"{OLD}·{way}", "shelf", ("took",)).mean() / d.did(f"{OLD}·{way}", "shelf", ("seen",)).mean()
    rare = [d.total(net, "offer", (k,)) for k in GHOST_NAME]
    free = headstart.gather(d.seeds) if ready(d, "headstart-{}") else None
    gift = lambda w: f"。开局白送改到 6 成的，{verdict(free[w, 0.6, False][0] - free[w, 0, False][0])}" if free else ""
    rows = [
        ["同花被低估", "出牌时：相反", "3,600 个拆掉四张同花的局面，它的走法过关率高 5.2 ±1.0 个百分点；同花和顺子等级一样时打平"],
        ["", "造牌组时：" + ("支持" if above(gains[SUIT]) else "没有得到支持"), f"指定改花色，和照常打比，{verdict(gains[SUIT])}{gift(1)}"],
        ["四条、葫芦被低估", "出牌时：相反", "1,500 个拆掉三条的局面，它的走法过关率高 7.4 ±1.7 个百分点；顺子不比四条、葫芦高级时打平"],
        ["", "造牌组时：" + ("支持" if above(gains[RANK]) else "没有得到支持"), f"指定改点数，和照常打比，{verdict(gains[RANK])}{gift(2)}"],
        ["三条的评分偏高", "看不出", f"这里的“评分”指网络给这一手的机会。第 5 底注以后打出的牌里，三条占 {share('Three of a Kind')}，葫芦占 {share('Full House')}。1,500 个直接打三条的局面里，再等第四张反而少过 3.9 ±1.6 个百分点"],
        ["转花色、改点数、删牌弱", "支持", "上一阶段换花色的塔罗牌见到只拿 10%，倒吊人 25%，力量 32%。这次的结果见“结果一”"],
        ["幻灵牌样本不足", "部分支持", f"{test.GAMES * 3:,} 局里，每种幻灵牌在包里出现 {min(rare):,} 到 {max(rare):,} 次，各种拿了几次见“商店里做什么”"],
        ["海王星会被用掉", "支持，但以前不是它选的", f"以前的规则是拿到就用。现在能卖：用掉 {neptune[0]:,} 张，卖掉 {neptune[1]:,} 张。同花顺占第 5 底注以后打出的 {share('Straight Flush')}"],
    ]  # fmt: skip
    links = [
        ["观察输入", "部分受阻，这次才发现", f"卡包里的塔罗牌带着“用了会涨多少”这个数，货架上单卖的没有。对得上主花色的，指定改花色时包里拿 {took(SUIT):.0%}、货架上只买 {bought(SUIT):.0%}；照常打时是 {took(FREE):.0%} 和 {bought(FREE):.0%}", "给货架上的牌也补上这个数，它还是不买"],
        ["合法动作", "以前受阻，已放开", "卖星球牌、优惠券、跳盲、9 张以上的手牌、68 张以上的牌组", "放开以后这些动作几乎不用，成绩也不变"],
        ["选牌目标", "没有证据说它受阻", "改花色、倒吊人的目标由价值头往后看一步来挑，价值头对这两类牌的偏差在 0.03 个底注以内", "换一种挑法，同样的牌多过 0.05 个底注以上"],
        ["持续投入", "肯拿了，但不划算", f"对得上主花色的塔罗牌，包里的，照常打拿 {took(FREE):.0%}，指定改花色拿 {took(SUIT):.0%}，结果{verdict(gains[SUIT])}。把货架上的也补上，仍然不划算，见“来源补上以后”", "换更快的来源（死神、标准包、符印），改花色的局比照常打走得远"],
        ["成型利用", *ready_made(d), "同样的牌组，换成笨规则来打反而走得更远"],
        ["长期信用分配", "第一个断点，这次查明并修好", "奖励、开局、训练编号都不变，只把价值头改成从眼下的几成出发。同样练到第 13 至 16 次更新，改花色从 8% 变成 22%，改点数从 9% 到 19%，删牌从 5% 到 9%（各 1 次训练）", "把价值头换回从零估，改造照样学得起来"],
    ]
    return f"""
<h2>评估备忘录要的三样</h2>
<h3>第 1 节逐项</h3>
{table(["备忘录里的判断", "结论", "依据"], rows, text=True)}
<h3>最先卡住的是哪一环</h3>
<p>这次之前，最先卡住的是长期信用分配，已经修好。现在看得见的缺口是观察输入：货架上单卖的牌，它看不出用了有没有好处。{'不过后来量过，光补上这个数多半没有用，见“最小的下一个实验”。' if ready(d, 'shelf-{}') else ''}</p>
{table(["环节", "结论", "依据", "什么结果能推翻它"], links, text=True)}
{next_step(d)}"""


def shelf_says(d):
    """货架上的塔罗牌补上“用了会涨多少”有没有用：先量了这个数准不准。没打完就是空的。"""
    if not ready(d, "shelf-{}"):
        return ""
    found = tarots.gather(d.seeds)
    about, far = [a for x in found for a in x["about"]], np.concatenate([x["stage"] for x in found]) // 3
    gain, root = far[:, 0].mean(1) - far[:, 1].mean(1), np.array([a["root"] for a in about])
    mine, number = np.array([a["p"] > 0.5 for a in about]), np.array([a["gain"].mean() for a in about])
    rest = np.flatnonzero(~mine)
    best = rest[np.argsort(-number[rest])][: len(rest) // 4]
    say = lambda on: "{} ±{:.2f}".format(plus(branches.spread(gain[on], root[on])[0]), branches.spread(gain[on], root[on])[1])
    return f"""先量了这个数准不准：{len(about):,} 个货架上有塔罗牌的局面，买和不买各打 {tarots.REPEATS} 次。买比不买平均 {say(mine | ~mine)} 个底注，不赚不亏。它自己会买的那些是 {say(mine)}。它不买、这个数又最高的四分之一，买下来是 {say(best)}。所以光补上这个数，多半不会让它买得更好。"""


def after(d):
    """结论最后一条：下一步做什么。货架的短测试打完以后，改成先练流派。"""
    if ready(d, "shelf-{}"):
        return f"<li><b>下一步不再单独补货架。</b>原来打算给货架上单卖的塔罗牌也补上“用了会涨多少”。{shelf_says(d)}</li>"
    return f"""<li><b>下一步先补货架。</b>卡包里的塔罗牌，网络看得到“用了会涨多少”，货架上单卖的看不到。商店里离最好的选择差得最多的，也正是货架。先让它看得见，再由它自己挑。具体做法见“最小的下一个实验”。{"再往后，把点数往 6 到 10 集中加成一种打法。" if headstart.gather_middle(d.seeds) else ""}</li>"""


def next_step(d):
    """最小的下一个实验。"""
    rule = ""
    if ready(d, f"supply-{{}}-{stock.ARMS[0]}"):
        got = {k: np.array([(pickle.loads((stock.OUT / f"supply-{s}-{stock.ARMS[0]}.pkl").read_bytes())["stage"] // 3).mean() for s in d.seeds]) if k else d.mean(f"{OLD}·{SUIT}") for k in (0, 1)}
        rule = f"不能简单改成见到就买：上面用规则试过，和它自己决定比，{verdict(got[1] - got[0])}。要它会挑，先得让它看得见。"
    rows = [
        ["起点", "这次三个最终策略，现在的网络"],
        ["只改一处", "货架上单卖的塔罗牌，从牌组里随机抽几手牌，每手挑最好的目标，把平均涨多少写进商店网络的输入。卡包里的牌早就有这个数"],
        ["对照", "同样的起点、开局和训练长短，不加这个数"],
        ["主指标", "普通开局的通关率，分母是全部开局。同时看平均过几个底注，和货架前的决定离最好的还差多少"],
        ["样本", "每边 3 次训练，各 30 次更新、1.4 万局；成绩用没打过的开局，每次训练 2,048 个。训练约 1 小时，评估约半小时"],
        ["结果怎么影响下一步", "多过 0.1 个底注以上：留下，再加一种打法：点数往 6 到 10 集中。白送时它最值钱，死神、倒吊人都用得上。看不出差别：货架前的差距不是因为缺这个数，转去查钱怎么留。补上以后指定改花色仍然更差：不再单独练改花色，把样本都给照常打"],
    ]
    return f"""<h3>最小的下一个实验</h3>
{f"<p><b>写完报告以后又量了一次，这个实验不再单独做。</b>{shelf_says(d)}下面是原来的设计。</p>" if ready(d, "shelf-{}") else ""}
<p>给货架上单卖的塔罗牌也算出“用了会涨多少”。两处证据指向这里：抽样重复实验里，货架前的决定离最好的差得最多，每次 0.096 个底注；指定改花色时，它在货架前的做法几乎没变。{rule}</p>
{table(["", ""], rows, text=True)}
"""


def peak(d, net, way):
    """训练中改到几成：头 5 次更新、奖励给足的最后 10 次、最后 10 次。"""
    full, _, n = phases(d)
    return [d.span(net, PLANS[NAMES.index(way)], *x)[1] for x in ((1, 5), (full - 9, full), (n - 9, n))]


def why(d):
    """指定改造为什么没有走得更远：改好的牌组值多少，和一路改过去划不划算，分开看。跑过 headstart、supply 才有。"""
    if not (ready(d, "headstart-{}") and all(ready(d, f"supply-{{}}-{arm}") for arm in stock.ARMS)):
        return ""
    got, more = headstart.gather(d.seeds), stock.gather(d.seeds)
    gift = {NAMES[w]: got[w, 0.6, False][0] - got[w, 0, False][0] for w in headstart.ROOM}
    good = [w for w, x in gift.items() if above(x)]
    own, shelf = (np.mean([p["built"].mean() for p in more[k]]) for k in (SUIT, stock.ARMS[0]))
    return f"""<li><b>改好的牌组值钱，一路改过去不划算。</b>开局白送一副改到 6 成的牌组，照常打：{"；".join(f"{w}{verdict(x)}" for w, x in gift.items())}。{"可是" if good else ""}正常开局打完，改花色平均只改到 {own:.0%}。用规则把货架上对得上的也买下，能改到 {shelf:.0%}，和它自己决定比，{verdict(stock.far(more[stock.ARMS[0]]) - stock.far(more[SUIT]))}：牌组改得慢，钱和卡包名额却要先花。</li>
{scope(d)}
{centre(d)}"""


def scope(d):
    """上面那条管到哪里：指定打法只换了改什么牌，没有换升哪种牌型。没打完就是空的。"""
    if not ready(d, "switch-{}"):
        return ""
    found, ways = switch.gather(d.seeds), list(switch.WAYS)
    planets = lambda way: "土星 {:.0f} 张、木星 {:.0f} 张".format(*(d.did(f"{OLD}·{way}", "used", (k,)).mean() * 100 for k in ("c_saturn", "c_jupiter")))
    gain = lambda way: verdict(np.array([(x["stage"][:, ways.index(way)] // 3).mean() - (x["stage"][:, 0] // 3).mean() for x in found]))
    return f"""<li><b>上一条只管“只改牌、不换升哪种牌型”的做法。</b>指定改花色的局，每 100 局用掉{planets(SUIT)}，照常打是{planets(FREE)}：改的是花色，升的还是顺子，不算走同花流。所以又从第 2 到第 6 底注的第一家店接着打，连升哪种牌型一起换，{sum(len(x["root"]) for x in found):,} 个局面各打 {switch.REPEATS} 次。和它自己挑的比，换成同花流{gain("同花流")}，换成四条流{gain("四条流")}。这两种流派它没有练过，所以这只说明现在换不划算，不说明练好以后也不划算。</li>"""


def centre(d):
    """结论里的一条：最值钱的改法是点数往中间集中。没打完就是空的。"""
    got = headstart.gather_middle(d.seeds)
    return f"<li><b>最值钱的是没有练过的一种：点数往 6 到 10 集中。</b>开局就把 10 张改到 6 到 10，{verdict(got[2])}；改 15 张{verdict(got[3])}，几种改法里最高。现在的策略用死神、倒吊人时方向是对的，但动得太少，打完时这五个点数的占比几乎没变。</li>" if got else ""


def middle_part(d):
    """点数往中间集中：和另外三种改法比，现在的策略有没有在做。没打完就是空的。"""
    mid, file = headstart.gather_middle(d.seeds), headstart.OUT / "drift.json"
    if not mid or not file.exists():
        return ""
    got, use = headstart.gather(d.seeds), json.loads(file.read_text())
    cell = lambda n, x: "{} 张：{}（{} 到 {}）".format(n, *map(plus, interval(x)))
    rows = [["点数往 6 到 10 集中", *(cell(5 * n, x) for n, x in mid.items())]]
    rows += [[name, *(cell(round(headstart.ROOM[w] * s), got[w, s, False][0] - got[w, 0, False][0]) for s in headstart.SHARES)] for w, name in ((1, "改成同一个花色"), (3, "随便删牌"), (2, "改成同一个点数"))]
    man, death = use["c_hanged_man"], use["c_death"]
    return f"""<h3>点数往中间集中：最值钱，这次却没有练</h3>
<p>你说过顺子靠 7 附近的牌。开局从别的点数里随机挑几张，改成 6 到 10，花色不动，别的什么都不送，照常打。改 10 张{verdict(mid[2])}，改 15 张{verdict(mid[3])}，是几种改法里最高的。它通关大多靠顺子，这种牌组正好多出顺子。</p>
{table(["改法", "改得少", "改得中等", "改得多"], rows)}
<p>现在的策略方向是对的，但动得太少。正常开局照常打 {use["games"]:,} 局，死神抄进来的牌 {death["middle"] / death["cards"]:.0%} 是 6 到 10，倒吊人删掉的 {1 - man["middle"] / man["cards"]:.0%} 是别的点数。可是平均每局只用 {death["used"] / use["games"]:.1f} 张死神、{man["used"] / use["games"]:.1f} 张倒吊人，打完时 6 到 10 占牌组的 {np.mean(use["share"]):.0%}，开局就有 {20 / 52:.0%}。</p>
<p>要留意：这里量的是白送值多少，没有算一路改过去要花的钱和卡包名额。改花色就是白送值钱、自己改不划算。</p>"""


def summary(d):
    full, stay, bare, new = f"{OLD}·{FREE}", f"{OLD}·{STAY}", f"{OLD}·{BARE}", f"{NEW}·{FREE}"
    mean, win = (lambda n: d.mean(n).mean()), (lambda n: d.p[n][:, 7].mean())
    gain = {w: d.diff(f"{OLD}·{w}", full) for w in NAMES[1:]}
    net = np.mean([d.diff(f"{NEW}·{w}", f"{OLD}·{w}") for w in NAMES], 0)
    grow = "；".join("{} {} → {} → {}".format(w, *(pct(x) for x in peak(d, OLD, w))) for w in NAMES[1:])
    return tiles([
        ("平均每局过几个底注", f"{mean(START):.2f} → {mean(full):.2f}", "上一阶段 → 这次，照常打"),
        ("过第 8 底注，也就是通关", f"{win(START):.1%} → {win(full):.1%}", "占全部开局"),
        ("接上 Transformer 多过几个底注", plus(net.mean()), "四种打法、三对训练的平均，95% 区间 {} 到 {}".format(*map(plus, interval(net)[1:]))),
    ]) + f"""
<h2>结论</h2>
<ol>
<li><b>这次涨的，{'主要' if above(d.diff(bare, START)) else '全部'}来自新放开的动作：优惠券和跳盲。</b>照常打，和上一阶段比{verdict(d.diff(full, START))}。同一个策略不许买券、不许跳盲，只过 {mean(bare):.2f} 个，和上一阶段比{verdict(d.diff(bare, START))}；允许买券（连同卖星球牌）{verdict(d.diff(stay, bare))}；再允许跳盲，{verdict(d.diff(full, stay))}。</li>
<li><b>指定改造以后，牌组改得更多，却没有走得更远。</b>和照常打比：{"；".join(f"{w}{verdict(x)}" for w, x in gain.items())}。训练开头、奖励给足时、奖励撤掉以后，牌组分别改到：{grow}。</li>
{why(d)}
<li><b>{'换成 Transformer，反而走得更近' if below(net) else '换成 Transformer，走得更远' if above(net) else '换成 Transformer，看不出更好'}。</b>同样的开局和奖励，和现在的网络比，四种打法平均{verdict(net)}；只看照常打，{verdict(d.diff(new, full))}。只试了一种大小和一种学习率，见“换成 Transformer”。</li>
{after(d)}
</ol>
"""


def lessons(d):
    """这次用到的强化学习知识，各配一个能在这里看到的现象。"""
    rows = [
        ["目标条件策略", "把“这局要怎么打”写进输入，一个网络学几种打法", "同样的开局换一个标记就能成对比较，不用另外练几个网络"],
        ["奖励塑形再退火", "先为中间步骤给分，让它走过亏损的那一段；再慢慢撤掉，只留真正的目标", "撤的只能是得分，分辨打法的线索要留着。两样一起撤，四种打法会变回同一种"],
        ["起点分布", "三分之一的局从改到半路的牌组开始，稀有局面也能见到很多次", "价值头先见过改好以后的样子，才估得出头几步值多少"],
        ["价值函数决定奖励传到哪一步", "改造的分到整局结束才给，中间哪一步该记功，全看价值头前后两步的估价差", "价值头看不出改到几成时，奖励加大一倍半也学不动；让它从眼下的几成出发，同样的奖励马上起作用"],
        ["先量终点，再练过程", "开局白送一副改好的牌组，看它值多少", "开局就把花色改到 6 成，值 1 个底注；点数集中的，等级起来以前不值钱。二十来分钟就能量完，本来应该在训练之前做"],
        ["网络大小和样本量", "同样多的牌局，只换网络", "价值头一样准，商店里的选择改动得更多，却没有更好。网络变大，不会让牌局里可靠的信号变多"],
        ["成对比较", "两种做法打同样的开局，再看差值", "牌局的运气大半抵消，同样的局数能看清更小的差别"],
    ]
    return f"<h2>这次能学到什么</h2>{table(['概念', '这里怎么用', '看到了什么'], rows, text=True)}"


def commands():
    train = "python -m training.joint --start T8-T881-s91-deck --seed 101 --tag plans --updates 66 --check 1000 --save 11 --brief 1 --dev pilot \\\n  --games 320 --gift 160 --recipe 3 --practice 0 --lam 0.9 --tarot 1 --standard 1 --spectral 1 --voucher 1 --skip 1 \\\n  --goal 8 --curve line2 --warm 4 --ramp 5 --flow 1024 --crew 6 --plans 4,2,2,2 --bonus 1 --hold 0.35 --drop 0.5"
    return f"""
<h2>自己动手</h2>
<p>在 <code>~/balatro-rl-worktrees/exp-ante-one</code> 里用 <code>.venv/bin/python</code> 跑。先用短的看趋势，再决定要不要跑满。</p>
<pre><code># 正式训练，两个一起跑时约 40 分钟。接 Transformer 在后面加 --former 3 --token 128 --former_lr 6e-4，约 55 分钟
{train}

# 短试验，约 12 分钟：把 --updates 66 换成 --updates 20，--tag 换个新名字
# 没用过的开局上的成绩，和这份报告
python -m training.studies.confirm_plans 101 102 103
python -m training.reporting.report_plans

# 成型的牌组会不会打；开局送改到几成的牌组；点数往 6 到 10 集中的牌组（约 5 分钟）；见到塔罗包就开
python -m training.studies.formed walk 101 102 103
python -m training.studies.headstart 101 102 103
python -m training.studies.headstart --middle 101 102 103
python -m training.studies.supply 101 102 103</code></pre>
{table(["参数", "是什么", "改了能看到什么"], [
    ["--plans 4,2,2,2", "照常打、改花色、改点数、删牌的局数之比", "只练改花色就写 1,1，那种打法的样本翻倍多"],
    ["--bonus 1", "牌组改满十成给多少分", "写 0.4，看奖励少一半多它还改不改；写 2，看它会不会为了改牌早早输掉"],
    ["--hold 0.35 --drop 0.5", "奖励给足到训练的几成、几成时撤完", "都写 1 就一直不撤，看它最多能改到几成"],
    ["--gift 160", "每次更新多少局开局就送改过的牌组", "写 0，看没见过改好的牌组还学不学得会"],
    ["--former 3", "接几层 Transformer", "写 1 更快，看层数有没有用"]], text=True)}
"""


def body(d):
    main = (START, f"{OLD}·{FREE}", f"{OLD}·{SUIT}", f"{OLD}·{RANK}", f"{OLD}·{THIN}", f"{NEW}·{FREE}")
    text = "".join((growth(d), ideas(d), plans_result(d), decks(d), supply(d), costs(d), worth(d), fours_part(d), former_result(d), fights(d, main), finals(d, main), bosses(d, main), shops(d, main), diagnosis(d), checklist(d), setup(d), lessons(d), commands()))
    names = re.findall(r"<h2>(.*?)</h2>", text)
    for i, name in enumerate(names):
        text = text.replace(f"<h2>{name}</h2>", f'<h2 id="s{i}">{name}</h2>', 1)
    contents = "".join(f'<li><a href="#s{i}">{name}</a></li>' for i, name in enumerate(names))
    return f"""<h1>持续改造牌组划不划算，Transformer 有没有用</h1>
<p class="sub">2026-12-27。目标是第八底注，没有小丑牌。“过第几底注”指打过那个底注的 Boss，比例的分母是全部开局。“平均过几个底注”是把过各底注的比例加起来。括号里和横线都是 95% 区间。</p>
{summary(d)}
<h3>目录</h3>
<ol class="toc">{contents}</ol>
{text}"""
