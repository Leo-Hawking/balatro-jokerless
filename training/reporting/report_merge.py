"""第 15 份报告：出牌和商店合成一个网络。一个网页文件：python -m training.reporting.report_merge

只读存好的结果，约半分钟写完。考试成绩见 rounds.py，槽位的统计见 studies/slots.py，家底见 studies/attribution.py，训练见 onelearn.py。
"""

import json

import numpy as np

from .. import rounds
from ..ante_two import DATA
from ..studies import attribution, habits, slots
from . import reports
from .charts import diagram, dots, figure, fold, legend, page, table
from .report_schools import minus, pct

TITLE = "出牌和商店合成一个网络"
OLD, AGAIN, COPY, NEW = NAMES = ("r1-new", "r2", "one-copy", "one-mean")  # 考试的名目
NAME = {OLD: "第一版", AGAIN: "两个网络再练一轮", COPY: "合成一个，刚学完第一版", NEW: "合成一个，再练一轮"}
RUN = {OLD: "T8-r1-mean-new", AGAIN: "T8-r2-mean", COPY: "T8-one-s215-copy", NEW: "T8-one-mean"}
COLOR = {OLD: "--s0", AGAIN: "--s0", COPY: "--s1", NEW: "--s1"}
TRAINED = {AGAIN: [f"T8-r1meannewfit-s{k}-r2" for k in (201, 202, 203)], NEW: [f"T8-one-s{k}-main" for k in (212, 213, 214)]}
HEADS = ["", *NAME.values()]
say = lambda v, k=1: f"{minus(f'{v[0]:+.{k}f}')} ±{v[1]:.{k}f}"
more = lambda v, k=1: f"{v[0]:.{k}f} ±{v[1]:.{k}f}"  # 前面已经写了“多”，不再带加号
won = lambda name: rounds.stage(name) == 24
wide = lambda x: 196 * (x.mean() * (1 - x.mean()) / len(x)) ** 0.5  # 一个通关率自己的误差，百分点
far = lambda n, base=OLD: rounds.versus(rounds.stage(n) // 3, rounds.stage(base) // 3, 1)


def bosses(name, a, b):
    """第 a 到第 b 底注的 Boss，走到面前的局里过几成。"""
    s, x = rounds.stage(name), [0, 0]
    for k in range(a, b + 1):
        x[0] += (s >= 3 * k).sum()
        x[1] += (s >= 3 * k - 1).sum()
    return x[0] / x[1]


def shares(name, base=OLD):
    """通关率是 24 关的过关率连乘，取对数就能分开算：涨幅里，中后期的 Boss、中后期的小盲大盲、前三个底注各占几成。"""
    rate = lambda n, k: ((s := rounds.stage(n)) > k).sum() / (s >= k).sum()
    up = np.array([np.log(rate(name, k) / rate(base, k)) for k in range(24)])
    boss, late = np.arange(24) % 3 == 2, np.arange(24) >= 9
    return [up[on].sum() / up.sum() for on in (boss & late, ~boss & late, ~late)]


def same_cards(new, old):
    """第 4 底注以后的 Boss，家底、Boss、底注都一样时，每场多过几个百分点：(多几个, 误差)。"""
    return attribution.skill([old, new])[new]


def alike():
    """三次训练的改动两两有多像，见 slots.alike：{名目: {"出牌" 或 "商店": …}}。"""
    return {n: json.loads((slots.OUT / f"agree-{RUN[n]}.json").read_text()) for n in (AGAIN, NEW)}


def look_part():
    held, one, two = {n: slots.held(n) for n in NAMES}, alike()[NEW], alike()[AGAIN]
    door, keep = {n: slots.told(RUN[n]) for n in NAMES}, slots.shifted(RUN[COPY], RUN[NEW], 0)
    return f"""
<p><b>合成一个以后，通关 {pct(won(NEW).mean(), 1)}，第一版 {pct(won(OLD).mean(), 1)}，多 {more(rounds.versus(won(NEW), won(OLD)))} 个百分点。</b>同样再练一轮、但还是两个网络的，只有 {pct(won(AGAIN).mean(), 1)}。考的都是同样 {len(won(NEW)):,} 个开局，没有一局拿来训练过。你说合起来一定有实质性提升，这次的数支持你。</p>
<ul>
<li><b>涨幅的 {shares(NEW)[0]:.0%} 在第 4 到第 8 底注的 Boss 战上。</b>走到面前的，过 {pct(bosses(OLD, 4, 8), 1)} → {pct(bosses(NEW, 4, 8), 1)}，一局要连过五场。进门时的家底差不多，是同样的牌打得更好：家底一样时，每场多过 {more(same_cards(NEW, OLD))} 个百分点。<a href="#where">细看</a></li>
<li><b>同一张牌，店门两边的估价靠拢了。</b>过关那一手和紧接着进店，平均差 {door[OLD][2]:.2f} → {door[NEW][2]:.2f} 个百分点。原来在盲注里总估得高一些，现在两边一样。<a href="#door">细看</a></li>
<li><b>三次训练学到的东西一致多了，和你说的“割裂引入噪声”对得上。</b>改动两两有多像，全凭运气是 0，一模一样是 1：出牌 {np.mean(two['出牌']['like']):.2f} → {np.mean(one['出牌']['like']):.2f}，商店 {np.mean(two['商店']['like']):.2f} → {np.mean(one['商店']['like']):.2f}。<a href="#agree">细看</a></li>
<li><b>没有压力时，强牌更舍得留，但幅度不大。</b>再练一轮以后，同样的局面，马上用掉的机会少了 {abs(keep[0]):.1f} 个百分点；整局看，一张塔罗牌平均在手里过 {held[COPY]['在手里过了几个盲注']:.2f} → {held[NEW]['在手里过了几个盲注']:.2f} 个盲注。你说的那种保留开始出现了，还没有练透。<a href="#slots">细看</a></li>
<li><b>用不上的星球牌，学会卖掉换钱了。</b>进过槽的星球牌，卖掉的从 {held[OLD]['星球牌卖掉']:.1f}% 涨到 {held[NEW]['星球牌卖掉']:.1f}%。</li>
<li><b>还分不清是哪一项的功劳。</b>网络合并、整局连成一条线算功劳、盲注里开放卖牌，这三样是一起改的，只能合着看。</li>
</ul>
"""


def wins_part():
    rows, data = [], []
    for n in NAMES:
        x, d = won(n), rounds.versus(won(n), won(OLD))
        rows.append((NAME[n], [(100 * x.mean(), COLOR[n], False)], (100 * x.mean() - wide(x), 100 * x.mean() + wide(x), COLOR[n]), [(f"{100 * x.mean():.1f}% ±{wide(x):.1f}", "通关率")] + ([] if n == OLD else [(say(d), "个百分点，比第一版")])))
        data.append([NAME[n], pct(x.mean(), 1), "" if n == OLD else say(d), f"{(rounds.stage(n) // 3).mean():.2f}", "" if n == OLD else say(far(n), 2), *(pct((rounds.stage(n) // 3 >= k).mean(), 1) for k in range(1, 9))])
    low, high = int(min(r[2][0] for r in rows)) - 1, int(max(r[2][1] for r in rows)) + 2
    chart = dots(rows, low, high, range(low, high + 1), lambda v: f"{v:.0f}%", "几个版本的通关率", left=200)
    return f"""
<h2 id="wins">成绩</h2>
{figure(f"同样 {len(won(OLD)):,} 个开局，各通关多少", "点是通关率，横线是 95% 误差。灰色是两个网络，蓝色是合成一个。", chart, table(["", "通关", "比第一版多几个百分点", "平均过几个底注", "比第一版多几个", *(f"过第 {k} 底注" for k in range(1, 9))], data))}
<p>三个数要连着看：</p>
<ul>
<li><b>刚学完第一版，还没有自己练：</b>{pct(won(COPY).mean(), 1)}，和第一版差不多（{say(rounds.versus(won(COPY), won(OLD)))}）。所以光换结构，看不出提升。</li>
<li><b>自己再练一轮：</b>多 {more(rounds.versus(won(NEW), won(COPY)))}。</li>
<li><b>两个网络也再练一轮：</b>{say(rounds.versus(won(AGAIN), won(OLD)))}，没有涨。更新次数、开局配比都一样，那一轮开头还多放了三样示范。</li>
</ul>
<p>第一版的 {pct(won(OLD).mean(), 1)} 偏高一点：它是在这批开局上从几个版本里挑出来的，换没用过的开局是 {pct((rounds.stage(OLD, True) == 24).mean(), 1)}。合成一个的没有挑过，所以真正的差距多半不比 {rounds.versus(won(NEW), won(OLD))[0]:.1f} 小。</p>
"""


def structure_part():
    before = diagram(
        [
            (0, 20, 210, 84, "盲注里的局面", ("手牌、牌库、等级、Boss", "手里有哪几种塔罗牌"), "--s0"),
            (290, 20, 210, 84, "出牌网络，63 万参数", ("自己的主干", "自己的价值头"), "--s2"),
            (580, 20, 280, 84, "出牌、弃牌、用塔罗牌", ("留到开包值不值，它不知道",), "--s2"),
            (0, 134, 210, 84, "商店、拆包时的局面", ("货架、包里的牌、等级、钱", "手里有哪几种消耗牌"), "--s0"),
            (290, 134, 210, 84, "商店网络，45 万参数", ("自己的主干", "自己的价值头"), "--s3"),
            (580, 134, 280, 84, "买、开包、刷新、卖、离店", ("留着会不会马上被用掉，它不知道",), "--s3"),
        ],
        [((210, 62), (286, 62)), ((500, 62), (576, 62)), ((210, 176), (286, 176)), ((500, 176), (576, 176))], [], 230, "以前是两个网络，各看各的局面，各有各的价值头",
    )  # fmt: skip
    after = diagram(
        [
            (0, 10, 230, 66, "整副牌", ("手里的、没见过的、弃掉的",), "--s0"),
            (0, 90, 230, 66, "每个槽位里是什么", ("盲注里、店里看到的一样",), "--s1"),
            (0, 170, 230, 66, "等级、钱、Boss、优惠券", ("盲注里再加：还差多少分",), "--s0"),
            (0, 250, 230, 66, "货架、包里的牌", ("只有店里才有",), "--s0"),
            (310, 120, 190, 96, "主干，只有一个", ("两层，512 和 384 宽", "整局的理解都在这里"), "--s1"),
            (580, 10, 280, 66, "价值头，只有一个", ("打过每个底注的机会，也挑塔罗牌的目标",), "--s1"),
            (580, 90, 280, 66, "槽位里每张牌：用掉、卖掉、留着", ("盲注、商店、拆包，同一组参数",), "--s1"),
            (580, 170, 280, 66, "出哪几张、弃哪几张", ("只在盲注里",), "--s2"),
            (580, 250, 280, 66, "买、开包、刷新、离店", ("只在店里",), "--s3"),
        ],
        [((230, 43), (270, 43), (270, 150), (306, 150)), ((230, 123), (250, 123), (250, 162), (306, 162)), ((230, 203), (250, 203), (250, 174), (306, 174)), ((230, 283), (270, 283), (270, 186), (306, 186)),
         ((500, 150), (540, 150), (540, 43), (576, 43)), ((500, 162), (556, 162), (556, 123), (576, 123)), ((500, 174), (556, 174), (556, 203), (576, 203)), ((500, 186), (540, 186), (540, 283), (576, 283))], [], 326, "现在是一个网络：一个主干，一个价值头，槽位里的牌由同一组参数管",
    )  # fmt: skip
    return f"""
<h2 id="structure">合成了什么样</h2>
{figure("以前：两个网络，在店门口换人", "过关进店、离店开打，都换一个网络从头看。", before)}
{figure("现在：一个网络从头管到尾，158 万参数", "蓝色是盲注里、店里共用的部分。", after)}
<p>另外改了两处：</p>
<ul>
<li><b>整局的决定按先后连成一条线算功劳。</b>以前出牌的下一步是下一次出牌，商店的下一步是下一次逛店，中间跳过去。现在过关那一手的下一步就是进店，留一张牌的好处可以一路传回留的那一步。</li>
<li><b>盲注里多了几样能做的事。</b>卖牌，用愚者、女祭司、皇帝、隐者。星球牌以前进盲注前自动用掉，现在也由它决定。</li>
</ul>
"""


def where_part():
    homes = {(n, a): attribution.homes(n, a) for n in NAMES for a in (5, 8)}
    kinds = (("most", "主力牌型的等级", 1), ("n_m_glass", "玻璃牌", 1), ("n_m_steel", "钢铁牌", 1), ("room", "手牌上限", 2), ("tosses", "弃牌次数", 2), ("held", "手里的塔罗牌", 2))
    boss, blinds, early = shares(NEW)
    passes = [[f"第 {a} 底注的 Boss 过", *(pct(bosses(n, a, a), 1) for n in NAMES)] for a in range(1, 9)]
    return f"""
<h2 id="where">涨在哪里</h2>
<p>通关要连过 24 关。把多出来的通关按关分：第 4 到第 8 底注的 Boss 占 {boss:.0%}，这几个底注的小盲、大盲占 {blinds:.0%}，前三个底注 {minus(f"{early:.0%}")}，没有变化。</p>
{table(HEADS, passes)}
<p>走到 Boss 面前时，家底差不多。等级、钢铁牌到后面略少，玻璃牌、手牌上限略多：</p>
{table(HEADS, [[f"第 {a} 底注，{zh}", *(f"{homes[n, a][c]:.{k}f}" for n in NAMES)] for a in (5, 8) for c, zh, k in kinds])}
<p>把两个版本第 4 底注以后的 Boss 战放在一起，扣掉家底、Boss、底注的差别，剩下的就是打得好多少：</p>
<ul>
<li><b>合成一个，比第一版每场多过 {more(same_cards(NEW, OLD))} 个百分点。</b>其中再练的这一轮涨了 {more(same_cards(NEW, COPY))}。</li>
<li>两个网络再练一轮：{say(same_cards(AGAIN, OLD))}，看不出变化。</li>
</ul>
"""


SHOWN = ("强牌，没有压力也用掉", "在手里过了几个盲注", "带着塔罗牌进 Boss", "Boss 盲注里用掉", "拆包时用掉", "商店里卖掉", "星球牌卖掉", "盲注里卖牌", "过关时槽满着")


def slots_part():
    got, kinds = {n: slots.held(n) for n in NAMES}, [*slots.KINDS]
    rows, data = [], []
    for k, zh in enumerate(kinds):
        a, b = slots.shifted(RUN[OLD], RUN[AGAIN], k), slots.shifted(RUN[COPY], RUN[NEW], k)
        rows += [(zh, [(b[0], "--s1", False)], (b[0] - b[1], b[0] + b[1], "--s1"), [(say(b), "个百分点，合成一个"), (f"{b[2]:,}", "个局面")]), ("", [(a[0], "--s0", False)], (a[0] - a[1], a[0] + a[1], "--s0"), [(say(a), "个百分点，两个网络"), (f"{a[2]:,}", "个局面")])]
        data.append([f"{zh}（{b[2]:,} 个）", *(f"{slots.leaning(RUN[n], k)[0]:.1f}%" for n in NAMES), say(a), say(b)])
    chart = dots(rows, -8, 4, range(-8, 5, 2), lambda v: minus(f"{v:+.0f}") if v else "0", "再练一轮以后，马上用掉强牌的机会变了几个百分点", left=250, step=30, mark=(0, "没有变化"))
    cells = lambda names: [[r, *(slots.ROWS[r].format(got[n][r]) for n in NAMES)] for r in names]
    return f"""
<h2 id="slots">手里的牌，现在怎么管</h2>
<p>强牌指死神、正义、战车、力量、倒吊人。我从第一版打过的牌局里挑出手里有强牌的局面，让每个网络各说一遍：这张现在就用，还是先不用。</p>
{figure("再练一轮以后，马上用掉的机会变了几个百分点", "往左是更舍得留。上面三类是第一版当时用掉了的局面，按结果分开；最后一类是它当时留着没用的。", chart, table(["局面，手里是强牌", *(NAME[n] for n in NAMES), "两个网络，变了", "合成一个，变了"], data) + "<p>局面是按“第一版用掉了”挑的，所以第一版自己的数天然偏高，它那一列的变化会显得偏低一点。</p>", legend([("合成一个再练一轮", "--s1"), ("两个网络再练一轮", "--s0")], "dot"))}
<p>没有压力的时候留得最多，Boss 盲注里照样用。这就是你说的：不用也过得去，就把它留给开包、留给后面的 Boss。两个网络再练一轮，没有压力时只少了 {abs(slots.shifted(RUN[OLD], RUN[AGAIN], 0)[0]):.1f} 个百分点。</p>
<p>各自打的 {len(won(OLD)):,} 局里，整局的用法：</p>
{table(HEADS, cells(SHOWN))}
{fold("全部统计", table(HEADS, cells(slots.ROWS)))}
<p>整局看，变化比上面那张图小。留得久了一点，带着牌进 Boss 的多了一点，真正拿去拆包时用的反而少了一点。变化最大的是卖掉用不上的星球牌。</p>
"""


def door_part():
    rows, data = [], []
    for n in NAMES:
        a, b, gap, same = slots.told(RUN[n])
        rows.append((NAME[n], [(a, "--s2", False), (b, "--s3", False)], (min(a, b), max(a, b), "--axis"), [(f"{a:.2f}", "个百分点，过关那一手", "--s2"), (f"{b:.2f}", "个百分点，进店以后", "--s3")]))
        data.append([NAME[n], f"{a:.2f}", f"{b:.2f}", f"{gap:.2f}", f"{same:.2f}"])
    n = len(np.load(slots.OUT / f"price-{RUN[OLD]}.npz")["key"])
    return f"""
<h2 id="door">店门两边，同一张牌值多少</h2>
<p>打过一个盲注，手里还留着一张塔罗牌。我把同一张牌估两次价：过关那一手时估一次，紧接着进店再估一次。估的是留着它比当场卖掉，通关机会多几个百分点。一共 {n:,} 个局面。</p>
{figure("留着一张塔罗牌，通关机会多几个百分点", "橙色是过关那一手时估的，绿色是进店以后估的。两个点越近，两边说得越一致。", dots(rows, 1.8, 3.0, (1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0), lambda v: f"{v:.1f}", "同一张牌在店门两边的估价", left=200), table(["", "过关那一手", "进店以后", "同一张牌平均差几个百分点", "两边的相关"], data), legend([("过关那一手", "--s2"), ("进店以后", "--s3")], "dot"))}
<ul>
<li><b>系统性的偏差没了。</b>两个网络时，盲注里总比店里估得高半个百分点左右；现在两边平均一样。</li>
<li><b>单张牌的差别小了三成，</b>平均差 {slots.told(RUN[OLD])[2]:.2f} → {slots.told(RUN[NEW])[2]:.2f}。剩下的差别不全是毛病：进了店看得到货架，本来就该有些不同。</li>
<li>刚学完第一版的那份，两边已经近了一些；自己练过以后，偏差才完全消掉。</li>
</ul>
"""


def train_part():
    steps = {r: [json.loads(x) for x in (DATA / r / "metrics.jsonl").read_text().splitlines()] for rs in TRAINED.values() for r in rs}
    x, mid = alike(), lambda v: f"{np.mean(v):.2f}（{minus(f'{min(v):.2f}')} 到 {max(v):.2f}）"
    rows = [[zh, *(mid(x[n][side][c]) for side in ("出牌", "商店"))] for zh, n, c in ((NAME[AGAIN], AGAIN, "like"), (NAME[NEW], NEW, "like"), ("合成一个，去掉往第一版靠的部分", NEW, "own"))]
    slow = [[m["slow"] for m in steps[r]] for r in TRAINED[NEW]]
    when = [i + 1 for v in slow for i in range(1, len(v)) if v[i] < v[i - 1]]  # 第几次更新减的速
    assert len(when) == 2 * len(slow) and {v[-1] for v in slow} == {0.25}
    copied = [json.loads(x) for x in (DATA / RUN[COPY] / "metrics.jsonl").read_text().splitlines()][-1]
    return f"""
<h2 id="train">怎么练的</h2>
<ol>
<li><b>先照着第一版学，45 分钟。</b>参数对不上，不能照抄，只能让第一版当老师：每个局面它说出各种做法的把握，新网络照着学。学完以后，选的和老师一样的，出牌 {copied['same']['play']:.0%}，商店 {copied['same']['shop']:.0%}。</li>
<li><b>三次独立训练，每次更新 22 次，约 23 分钟一次。</b>开局配比、奖励曲线、更新次数都和“两个网络再练一轮”那次一样。</li>
<li><b>三份参数取平均，再考试。</b></li>
</ol>
<p>和那次不一样的，除了网络本身，还有这几处：</p>
<ul>
<li>功劳往前传得更远：λ 从 0.9 改成 0.95。这个值没有单独试过。</li>
<li>没有放示范。那次开头示范了三样。</li>
<li>加了一道刹车：打法一次改动太大，学习率就减半。三次训练都在第 {min(when)} 到第 {max(when)} 次更新之间踩了两下，后面用的是原来的四分之一。</li>
</ul>
<h3 id="agree">三次训练，学到的一不一样</h3>
<p>每次训练的改动里有两样东西：真学到的，和碰运气碰上的。真学到的，三次会一样；碰运气的，三次各不相同。所以看两次训练的改动有多像，全凭运气是 0，一模一样是 1。取三对的平均，括号里是最低和最高：</p>
{table(["", "出牌", "商店"], rows)}
<p>两个网络那一轮，出牌的改动几乎全是运气。合成一个以后，出牌、商店都有三四成是共同的。</p>
<p>我还排除了一种假象：新网络是照着第一版学出来的，没学全，三次训练可能只是一起在补课。去掉“往第一版靠”的那部分再算，一样像，所以不是补课。</p>
<p>这和你说的“割裂引入噪声”对得上。不过三样是一起改的，还不能单独算在合并头上。</p>
"""


def lost_part():
    now = {n: dict(zip(habits.KEEP, habits.count(n).mean(0))) for n in NAMES}
    held = slots.held(NEW)
    return f"""
<h2 id="lost">退步的，和没学到的</h2>
<ul>
<li><b>教过的“先腾槽”松了。</b>蓝封给的星球，因为槽满白丢的，一局 {now[COPY]['星球白丢']:.2f} → {now[NEW]['星球白丢']:.2f} 张。这一轮没有放示范，它自己练着练着又忘了一部分。以前量过，这种局面先用掉一张塔罗牌，通关多 5.3 个百分点。</li>
<li><b>先贴再抄也少了。</b>包里有死神、手里有正义或战车时，先贴的占 {now[COPY]['其中先贴'] / now[COPY]['包里有死神、手里有正义或战车']:.0%} → {now[NEW]['其中先贴'] / now[NEW]['包里有死神、手里有正义或战车']:.0%}。</li>
<li><b>盲注里卖牌、用愚者这些新动作，练完几乎不用。</b>训练开头它试过，一局卖 0.7 次，练到最后只剩 0.1 次；考试时一局 {held['盲注里卖牌'] + held['愚者、女祭司、皇帝、隐者在盲注里用']:.3f} 次。多数时候留到店里再处理也一样，所以不奇怪。</li>
<li><b>星球牌还是拿到就用或者卖，很少留。</b>留着隔了盲注才用的只有 {held['星球牌隔了盲注才用']:.1f}%。</li>
</ul>
"""


def next_part():
    return """
<h2 id="next">接下来</h2>
<ol>
<li><b>从合成一个的网络再练一轮，把“先腾槽”的示范放回来。</b>三次训练的改动还有三四成是共同的，多半还没有练到头；“先腾槽”是量过确定赚的一招，它忘了一部分。改代码加训练、考试，约两小时。</li>
<li><b>要是又涨，换一批没用过的开局考一次，定成第二版。</b>约半小时。</li>
<li><b>不涨就停。</b>两个网络的时候，第二轮就没有再涨，所以不保证还有这么多。</li>
</ol>
<p>天文台先不做：买得起它的局只有百分之四，放开也多不了多少。</p>
"""


def body():
    return look_part() + wins_part() + where_part() + slots_part() + door_part() + structure_part() + train_part() + lost_part() + next_part()


def main():
    print("写好", reports.save("merge", page(TITLE, f"<h1>{TITLE}</h1>\n{body()}")))


if __name__ == "__main__":
    main()
