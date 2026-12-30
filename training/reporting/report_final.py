"""第 16 份报告：最后一次训练，只奖励通关。一个网页文件：python -m training.reporting.report_final

只读存好的结果，约半分钟写完。考试成绩见 rounds.py，新动作和天文台见 studies/opened.py，槽位见 studies/slots.py，家底见 studies/attribution.py。
先跑 facts() 看数再写结论：python -m training.reporting.report_final facts
"""

import json
import sys

import numpy as np

from .. import rounds, text
from ..ante_two import DATA
from ..studies import attribution, habits, opened, slots
from . import reports
from .charts import dots, figure, fold, legend, page, table, tiles
from .report_schools import minus, pct

TITLE = "最后一次训练，只奖励通关"
FIRST, OLD, NEW = NAMES = ("r1-new", "one-mean", "win")  # 考试的名目
NAME = {FIRST: "第一版（两个网络）", OLD: "合成一个网络", NEW: "最终版"}
COLOR = {FIRST: "--s0", OLD: "--s2", NEW: "--s1"}
RUNS = [f"T8-one-s{k}-win" for k in (217, 220, 221)]
FINAL = "final"  # 只给最终版用的那 8,192 个开局
HEADS = ["", *NAME.values()]
say = lambda v, k=1: f"{minus(f'{v[0]:+.{k}f}')} ±{v[1]:.{k}f}"
won = lambda name, fresh=False: rounds.stage(name, fresh) == 24
wide = lambda x: 196 * (x.mean() * (1 - x.mean()) / len(x)) ** 0.5  # 一个通关率自己的误差，百分点
far = lambda n, base, fresh=False: rounds.versus(rounds.stage(n, fresh) // 3, rounds.stage(base, fresh) // 3, 1)


def scores():
    """[(哪批开局, 名目, 通关率, 误差, 比最初那个多, 比合成一个的多, 平均过几个底注, 过每个底注的比例)]"""
    out = []
    for fresh, names in ((False, NAMES), (FINAL, (OLD, NEW))):
        for n in names:
            s = rounds.stage(n, fresh)
            base = None if n == OLD else rounds.versus(won(n, fresh), won(OLD, fresh))
            out.append((fresh, n, won(n, fresh).mean(), wide(won(n, fresh)), base, None if n == OLD else far(n, OLD, fresh), (s // 3).mean(), [(s // 3 >= k).mean() for k in range(1, 9)]))
    return out


def rates(name, fresh=False):
    """24 关，每一关走到面前的过几成。"""
    s = rounds.stage(name, fresh)
    return np.array([(s > k).sum() / max((s >= k).sum(), 1) for k in range(24)])


def shares(new, old):
    """通关率是 24 关的过关率连乘，取对数就能分开算：前三个底注、第 4 到第 6、第 7 和第 8 各占多少（对数），加起来是通关率的变化。"""
    up = np.log(rates(new) / rates(old))
    return {"第 1 到 3 底注": up[:9].sum(), "第 4 到 6 底注": up[9:18].sum(), "第 7、8 底注": up[18:].sum()}


def facts():
    """先把数都摆出来，看完再写结论。"""
    print("成绩")
    for fresh, n, w, e, base, more, antes, each in scores():
        print(f"  {'没用过的开局' if fresh else '平时的开局'} {NAME[n]}：通关 {w:.2%} ±{e:.2f}", "" if base is None else f"，比合成一个的 {say(base, 2)}，底注 {say(more, 3)}", f"，平均 {antes:.3f}，每个底注", " ".join(f"{x:.1%}" for x in each))
    print("对数变化（最终版比合成一个的）", {k: round(v, 3) for k, v in shares(NEW, OLD).items()})
    print("新动作")
    got = {n: opened.summary(opened.count(n)) for n in (OLD, NEW)}
    print("\n".join(text.table(["一局平均", *got], [[k, *(f"{got[n][k]:.3f}" for n in got)] for k in got[NEW]])))
    print("习惯")
    print("\n".join(text.table(["一局平均几次", *NAMES], [[k, f"{b:.3f}", *(f"{m:.3f}（{d:+.3f} ±{e:.3f}）" for m, (d, e) in rest)] for k, b, rest in habits.tell(NAMES)])))
    held = {n: slots.held(n) for n in NAMES}
    print("\n".join(text.table(["槽位", *NAMES], [[r, *(how.format(held[n][r]) for n in NAMES)] for r, how in slots.ROWS.items()])))
    print("家底")
    for a in (3, 5, 8):
        print(" ", a, {n: {c: round(v, 2) for c, v in attribution.homes(n, a).items()} for n in NAMES})
    skill = attribution.skill([OLD, NEW])
    print("家底一样时，每场 Boss 多过几个百分点", {k: (round(a, 2), round(b, 2)) for k, (a, b) in skill.items()})
    for r in RUNS:
        rows = [json.loads(x) for x in (DATA / r / "metrics.jsonl").read_text().splitlines()]
        print(r, len(rows), "次更新", round(rows[-1]["seconds"] / 60), "分钟", "学习率", rows[-1]["slow"], "普通开局通关", " ".join(f"{x['won']:.0%}" for x in rows[4:]))


def wins_part(text):
    rows, data = [], []
    for fresh, n, w, e, base, more, antes, each in scores():
        where = "没用过的开局" if fresh else "平时的开局"
        rows.append((f"{NAME[n]}，{'没用过的' if fresh else '平时的'}", [(100 * w, COLOR[n], False)], (100 * w - e, 100 * w + e, COLOR[n]), [(f"{100 * w:.1f}% ±{e:.1f}", "通关率")] + ([] if base is None else [(say(base), "个百分点，比合成一个网络那版")])))
        data.append([where, NAME[n], pct(w, 1), "" if base is None else say(base), f"{antes:.2f}", "" if more is None else say(more, 2), *(pct(x, 1) for x in each)])
    low, high = int(min(r[2][0] for r in rows)) - 1, int(max(r[2][1] for r in rows)) + 2
    chart = dots(rows, low, high, range(low, high + 1, 2), lambda v: f"{v:.0f}%", "几个版本的通关率", left=280)
    head = ["开局", "", "通关", "比合成一个多几个百分点", "平均过几个底注", "多过几个", *(f"过第 {k} 底注" for k in range(1, 9))]
    return f"""
<h2 id="wins">成绩</h2>
{figure("各版本通关多少", "点是通关率，横线是 95% 误差。上面三行是平时考试用的 8,192 个开局，下面两行是从来没用过的 8,192 个。", chart, table(head, data), legend([(NAME[n], COLOR[n]) for n in NAMES], "dot"))}
{text}
"""


def new_part(text):
    n = opened.count(NEW)
    s, used = opened.summary(n), (n > 0).mean(0)
    names = {**{k: k for k in opened.NEW}, "v_magic_trick": "买魔术", "v_illusion": "买幻象", "v_omen_globe": "买预兆球", "v_directors_cut": "买导演剪辑版", "v_retcon": "买重构", opened.OBSERVATORY: "买天文台"}
    rows = [[zh, f"{s[k]:.2f}" if s[k] >= 0.005 else f"{s[k]:.3f}", pct(used[opened.AT[k]], 1)] for k, zh in names.items()]
    eye = tiles([
        ("摆着、又买得起时，买它", pct(s["摆着又买得起天文台时买它"], 0), "没教之前 20%，刚教完 57%"),
        ("打完时有它的局", pct(s["有天文台的局"], 1), "先要有望远镜，再碰上它"),
        ("开打前，手里留着几张主力星球", f"{s['有天文台时，开打前留着几张主力星球']:.2f}", "刚教完 0.9"),
        ("出的牌里，乘上了的", pct(s["有天文台时，出的牌乘上了的"], 0), f"平均乘 {s['有天文台时，倍率平均乘多少']:.2f}"),
    ])  # fmt: skip
    return f"""
<h2 id="new">新放开的动作，用得多不多</h2>
{text[0]}
{table(["以前不让做的", "一局平均几次", "多少局里做过"], rows)}
<h3 id="eye">天文台</h3>
{eye}
{text[1]}
"""


def play_part(text):
    told, held = dict((k, (b, rest)) for k, b, rest in habits.tell([OLD, FIRST, NEW])), {n: slots.held(n) for n in NAMES}
    mean = {n: dict(zip(habits.KEEP, habits.count(n).mean(0))) for n in NAMES}
    part = lambda a, b: [pct(mean[n][a] / max(mean[n][a] + mean[n][b] if b else mean[n]["包里有死神、手里有正义或战车"], 1e-9), 0) for n in NAMES]
    line = lambda k, zh, form="{:.2f}": [zh, *(form.format(mean[n][k]) for n in NAMES), say(told[k][1][1][1], 2)]
    rows = [
        line("星球白丢", "蓝封给的星球，槽满白丢，张"), ["槽不够时，先腾槽的", *part("槽不够时先腾槽", "槽不够时没腾"), ""], ["包里有死神、手里有正义或战车时，先贴再抄的", *part("其中先贴", None), ""],
        line("战斗中用掉塔罗牌", "盲注里用掉塔罗牌，张"), line("拆包时用手里的牌", "拆包时用手里的牌，张"), line("跳过盲注", "跳过盲注，次"), line("刷新货架", "刷新货架，次"),
    ]  # fmt: skip
    keep = [[r, *(slots.ROWS[r].format(held[n][r]) for n in NAMES), ""] for r in ("在手里过了几个盲注", "带着塔罗牌进 Boss", "过关时槽满着", "星球牌隔了盲注才用", "星球牌卖掉")]
    homes = {(n, a): attribution.homes(n, a) for n in NAMES for a in (3, 5, 8)}
    kinds = (("most", "主力牌型的等级", 1), ("n_m_glass", "玻璃牌", 1), ("n_m_steel", "钢铁牌", 1), ("room", "手牌上限", 2), ("tosses", "弃牌次数", 2), ("held", "手里的塔罗牌", 2))
    base = [[f"第 {a} 底注，{zh}", *(f"{homes[n, a][c]:.{k}f}" for n in NAMES)] for a in (3, 5, 8) for c, zh, k in kinds]
    return f"""
<h2 id="play">打法变了什么</h2>
{text[0]}
{table(["一局平均", *NAME.values(), "最终版比合成一个"], rows + keep)}
{text[1]}
{fold("走到 Boss 面前时，家底有多少", table(HEADS, base))}
"""


def train_part():
    steps = {r: [json.loads(x) for x in (DATA / r / "metrics.jsonl").read_text().splitlines()] for r in RUNS}
    minutes, slow = [x[-1]["seconds"] / 60 for x in steps.values()], sorted({x[-1]["slow"] for x in steps.values()})
    n = {len(x) for x in steps.values()}
    return f"""
<h2 id="train">怎么练的</h2>
<ol>
<li><b>先教会新动作，7 分钟。</b>以前不让做的，网络没见过，直接放开会乱点。先照自己原来的打法学几轮，新选项只留很小的机会；有天文台的局面由示范来打，教它买、教它留主力的星球。</li>
<li><b>校准价值头，10 分钟。</b>取平均的网络打得比价值头想的好，开练前先对齐。</li>
<li><b>三次独立训练，各更新 {n.pop()} 次，一次约 {np.mean(minutes):.0f} 分钟。</b>奖励只有一条：打过第八底注得 1，其余是 0。</li>
<li><b>三份参数取平均，再考试。</b></li>
</ol>
<p><b>顺便改掉一个老毛病：练的时候，塔罗牌的目标挑得太随便。</b>目标牌靠往后看一步来挑，训练时加了随机，好多试几种。原来加得太多：挑对了平均多赚 0.89 个百分点，随机要丢掉 0.50。所以前几轮里塔罗牌看上去只值一半。现在丢掉的不到两成。</p>
<p>打法一次改得太多，学习率就减半。三次训练最后用的是原来的 {"、".join(f"{x:g}" for x in slow)} 倍。</p>
"""


def left_part(text):
    return f"""
<h2 id="left">还关着的，和还没学会的</h2>
{text}
"""


def look_part():
    new, old, fresh = scores()[2], scores()[1], scores()[-1]
    return f"""
<p><b>最终版在从没用过的 {len(won(NEW, FINAL)):,} 个开局上，通关 {pct(fresh[2], 1)}（±{fresh[3]:.1f}）；上一版在同一批上是 {pct(won(OLD, FINAL).mean(), 1)}，差 {say(fresh[4])} 个百分点。</b>平时考试的那批开局，{pct(old[2], 1)} → {pct(new[2], 1)}，差 {say(new[4])}。</p>
<ul>
<li><b>只奖励通关，它学会了用前期换后期。</b>过第 3 底注的少了，{pct(old[7][2], 0)} → {pct(new[7][2], 0)}；从第 6 底注起反超。平均过的底注没有变多，通关却多了。<a href="#wins">细看</a></li>
<li><b>“先腾槽”更像是取舍，不像是忘了。</b>没有示范，白丢的星球又多了一点，可是玻璃牌、钢铁牌、带进 Boss 的塔罗牌都更多，通关也更多。你猜的“为了攒塔罗牌，牺牲一部分星球牌”和这些数对得上。<a href="#play">细看</a></li>
<li><b>死神的“先贴再抄”自己回来了，</b>39% → 48%，没有教。</li>
<li><b>天文台会买了，还不会占满槽位。</b>买得起时 83% 会买，可是开打前平均只留 0.45 张主力星球。<a href="#eye">细看</a></li>
<li><b>打法更窄了。</b>通关的局里，主力是顺子的 86% → 93%，同花只剩 7%。<a href="#left">细看</a></li>
</ul>
<p>放开动作、换奖励、教天文台、塔罗牌目标挑得更准、多练一半，这几样是一起改的，分不出各占多少。</p>
"""


def body():
    wins = """<ul>
<li><b>前面让一点，后面赢更多。</b>前三个底注过得少了，第 4 底注起，走到面前的都过得更多，涨的几乎全在 Boss 战上：第 6 底注的 Boss 多过 3.1 个百分点，第 7 的多 2.7，第 8 的多 6.6。以前每过一个底注都给分，稳稳走到第 5 底注也有好处；现在走到第 7 底注再输，和第 1 底注就输是一样的，所以它愿意早点投资。</li>
<li><b>没用过的开局上，成绩没有掉。</b>这批开局只用这一次，就是给最终版定稿的。</li>
</ul>"""
    new = ["<p>最常用的是买星球牌留着，和拆包时卖掉手里的牌腾位置。其余的几乎不用：魔术、幻象、预兆球一次都没买，Boss 也很少提前重置。放开以后不用，不等于它们没用，也可能是练得太少。</p>",
           "<p>你说后期拿主力星球把槽位占满，可能都值得。它没有学到这一步：刚教完时平均留 0.9 张，自己练完只剩 0.45 张。有天文台的局不到 4%，样本太少，所以这不能证明占满是错的，只能说没有练出来。</p>"]
    play = ["<p>两件你关心的事放在最上面。白丢的星球确实又多了；先贴再抄回到了第一版的水平。</p>",
            "<p>塔罗牌留得更久，带着进 Boss 的更多，在盲注里用掉的更少；用不上的星球牌卖得更多。走到第 8 底注的 Boss 面前时，等级、玻璃牌、钢铁牌都比上一版多一点。扣掉家底的差别，每场 Boss 只多过 0.3 ±0.4 个百分点，看不出变化。要小心的是：弱的局在前面就输掉了，剩下的本来就更强，也会抬高这几个数，所以分不清多少是真的攒得更好。</p>"]
    left = """<ul>
<li><b>还关着的：</b>空白、反物质，命运之轮、节制、审判（在这个挑战里没有效果）；会让牌组超过 90 张、手牌超过 16 张的动作，网络看不下。</li>
<li><b>不会换流派。</b>顺子占了通关的 93%，四条、葫芦不会主动去做。要让它按开局挑流派，这个训练方法还不够。</li>
<li><b>一半的局死在第 6 底注之前。</b>第 2 到第 4 底注输掉 37%。</li>
<li><b>最难的 Boss 还是燧石，</b>过 75%；水、靛紫之杯、围墙在 84% 到 86%，别的大多九成以上。</li>
<li><b>多半还没练到头。</b>这轮仍然涨了 4 个百分点。你说了这是最后一次，所以没有接着练。</li>
</ul>"""
    return look_part() + wins_part(wins) + new_part(new) + play_part(play) + train_part() + left_part(left)


def main():
    if "facts" in sys.argv:
        return facts()
    print("写好", reports.save("final", page(TITLE, f"<h1>{TITLE}</h1>\n{body()}")))


if __name__ == "__main__":
    main()
