"""第 12 份报告：先贴再抄、省玻璃、流派和份数、接下来怎么迭代。一个网页文件：python -m training.reporting.report_next

只读存好的结果，几秒写完。数怎么来的见 nextstep.py。
"""

import ast
from collections import Counter
from math import comb

import numpy as np

from ..replay import HAND, TAROT_NAME, TRIM, boss_name, full_card
from ..studies import answers as old
from ..studies import nextstep as got
from ..studies import watch
from ..studies.answers import load
from ..studies.skips import NAMES as TAG
from . import reports
from .charts import _hot, _svg, columns, diagram, dots, figure, fold, legend, page, table
from .report_schools import minus, pct, searched

TITLE = "先贴再抄、策略份数、接下来怎么迭代"
LOOK = """<style>
b.red{color:#c62828}b.ink{color:var(--ink)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])) b.red{color:#ff7b7b}}
:root[data-theme=dark] b.red{color:#ff7b7b}
h4{font-size:15px;margin:26px 0 6px}
.scene{background:var(--card);border:1px solid var(--line);border-radius:10px;border-collapse:separate;border-spacing:0;margin:8px 0}
.scene th,.scene td{text-align:left;border-bottom:0;padding:4px 14px}.scene tr:first-child>*{padding-top:10px}.scene tr:last-child>*{padding-bottom:10px}
.scene th{width:7.5em;font-weight:500}.scene b{font-weight:600;margin-right:4px;white-space:nowrap}
.ways{list-style:none;padding:0;margin:8px 0}.ways li{margin:3px 0}
</style>"""
PAPERS = {
    "ROLL": ("Tesauro 和 Galperin，1996", "https://arxiv.org/abs/2501.05407"),
    "EXIT": ("Anthony 等，2017", "https://arxiv.org/abs/1705.08439"),
    "AIVAT": ("Burch 等，2018", "https://arxiv.org/abs/1612.06915"),
    "LEVEL": ("Jiang 等，2021", "https://arxiv.org/abs/2010.03934"),
    "SGD": ("Stich，2018", "https://arxiv.org/abs/1805.09767"),
    "UED": ("Dennis 等，2020", "https://arxiv.org/abs/2012.02096"),
    "SHAPE": ("Skalse 等，2022", "https://arxiv.org/abs/2203.07475"),
}
cite = lambda k: f'<a href="{PAPERS[k][1]}">{PAPERS[k][0]}</a>'
about = lambda v, k=1: minus(f"{100 * v[0]:+.{k}f} ±{100 * v[1]:.{k}f}")  # 差和 95% 误差，百分点
plain = lambda v, k=1: about(v, k).lstrip("+").replace("−0 ", "0 ")  # 前面已经写了“多”，就不再写加号
span = lambda v, k=1: minus(f"{100 * v[0]:+.{k}f} [{100 * v[1]:+.{k}f}, {100 * v[2]:+.{k}f}]")
whole = lambda v: pct(v) if round(v * 100, 6) % 10 == 0 else pct(v, 1)


# ---------------------------------------------------------------- 先贴再抄


def copy_part():
    x = got.copying()
    (both, took, first, hit), (held, none, _), (early, strong, plain) = x["两张都能拿"], x["手里有、包里有"], x["战斗中"]
    each = lambda n: f"{n / got.N:.2f}"
    return f"""
<h2 id="copy">先贴玻璃，再用死神抄：它会不会</h2>
<p><b>有这个选项的时候它会；你说的“手里拿着正义、包里开出死神”，它一次都没做过，因为选项里没有。这次已经补上，见<a href="#handy">下一节</a>。</b>下面数的是补上之前三次训练取平均的那个网络打的 {got.N:,} 局。</p>
{table(["场合", "每局几次", "它怎么做"], [
    ["一个包能拿两张，里面既有死神，又有正义或战车", each(both), f"会。{both} 次里两张都拿了 {took} 次，其中 {first} 次先强化、再用死神，{hit} 次死神抄的正是刚强化的那张"],
    ["手里拿着正义或战车，开出来的包里有死神", each(held), f"<b>那时做不了。</b>{held:,} 次里，有 {none} 次发出来的牌里没有同样强化的牌，正是你说的情形"],
    ["盲注里，死神和正义（或战车）都在手里，先用了死神", each(early), f"基本没错。{pct(strong / early)} 抄的本来就是玻璃或钢铁，抄没强化的牌只占 {pct(plain / early)}"],
], True)}
<p>这是我的疏漏，不是它没练够。游戏允许拆着包的时候用手里的塔罗牌，目标就从发出来的 8 张里挑。我写拆包那一段时，只给了网络“拿包里哪一张”和“不要了”，漏了“用手里的”。<b>没有的选项，练多久都学不会。</b></p>
{duel_part()}
<h3>已经补上</h3>
<p>没有换网络。商店网络有 20 个格子，其中 3 个是“用掉手里的第几张”，以前拆包时一直空着；现在拆塔罗包、幻灵包时也打开了，贴在哪张上照旧让价值头挑，旧的参数接着用。还没有重新训练。</p>
"""


def duel_part():
    if load("next-combo") is None:
        return "<p>（对照测试还在跑）</p>"
    d = lambda on=None: got.duel("next-combo", 0, 1, on)
    a, justice, chariot = d(), d(lambda w: w[:, 2] == 0), d(lambda w: w[:, 2] == 1)
    rows = [("手里是正义（贴玻璃）", justice), ("手里是战车（贴钢铁）", chariot), ("两种合起来", a), ("其中，发出来的牌里没有同样强化的", d(lambda w: w[:, 3] == 0)), ("其中，已经有同样强化的", d(lambda w: w[:, 3] == 1))]
    often = got.copying()["其中手里有正义"] / got.N
    gain = justice["通关"][2]
    return f"""
<h3>这一手值多少</h3>
<p>找了 {a['n']} 个“手里有正义或战车、包里有死神”的真实局面，同样的牌打两遍：一遍照它自己打；一遍照你说的，先把手里的贴上，再用死神抄。贴哪张、抄哪张，由价值头把每种都看一遍来挑。没看到的牌重抽，两种打法各打 4 遍。</p>
{table(["", "局面", "照它自己打，通关", "先贴再抄，通关", "差，百分点"], [[zh, f"{v['n']}", pct(v["通关"][0], 1), pct(v["通关"][1], 1), about(v["通关"][2:])] for zh, v in rows])}
<ul>
<li><b>正义加死神，你说得对。</b>最后通关多 {plain(justice['通关'][2:])} 个百分点。</li>
<li><b>好处在先贴这一步。</b>同样的局面还试过只指定先贴、后面随它：多 {plain(got.third()['all']['first'])} 个；再硬指定抄，没有多出什么。这一组上一版漏了，外部审计指出后补上，细节在{LATER("paste")}。</li>
<li><b>战车加死神，看不出差别。</b>局面少，误差大，也可能真有一点。</li>
<li><b>放到整局里不大。</b>正义遇上死神，每局 {often:.2f} 次，合起来大约多 {100 * gain * often:.1f} 个百分点。值得补，但别指望它一项就把通关率拉上去。</li>
</ul>
{early_part()}
"""


LATER = lambda k: f'<a href="{reports.name("audit")}#{k}">第 13 份报告</a>'


def early_part():
    if load("next-early") is None:
        return "<p>（“包里没有死神，也当场用掉”的对照测试还在跑）</p>"
    d = lambda on=None: got.duel("next-early", 0, 1, on)
    justice, chariot, a = d(lambda w: w[:, 2] == 0), d(lambda w: w[:, 2] == 1), d()
    line = lambda zh, v: [zh, f"{v['n']:,}", pct(v["通关"][0], 1), pct(v["通关"][1], 1), about(v["通关"][2:])]
    return f"""
<h3>包里没有死神呢</h3>
<p>同样的办法，找了 {a['n']:,} 个“手里有正义或战车、开着塔罗包、包里没有死神”的局面：一遍照它自己打，也就是先留着；一遍当场贴在发出来的牌上。{EARLY_SAYS(justice, chariot, a)}</p>
{table(["", "局面", "先留着，通关", "当场用掉，通关", "差，百分点"], [line("手里是正义（贴玻璃）", justice), line("手里是战车（贴钢铁）", chariot), line("两种合起来", a)])}
"""


def EARLY_SAYS(justice, chariot, a):
    return "<b>单独早贴，看不出好处；和死神连着用，才看得出。</b>"


# ---------------------------------------------------------------- 拆包时用手里的牌


TAROT = {k: v.split("（")[0] for k, v in TAROT_NAME.items()} | {"c_mercury": "水星", "c_venus": "金星", "c_earth": "地球", "c_mars": "火星", "c_jupiter": "木星", "c_saturn": "土星", "c_uranus": "天王星", "c_neptune": "海王星", "c_pluto": "冥王星", "c_planet_x": "X行星", "c_ceres": "谷神星", "c_eris": "阋神星"}


def handy_part():
    x = got.opened()
    if x is None:
        return ""
    made, copied, fools, chance = got.chains(x["packs"])
    n, d = x["n"], x["now"].astype(float) - x["old"]
    used = Counter(k for p in x["packs"] for how, k, *_ in p["moves"] if how == "use")
    per = lambda v: f"{v / n:.2f}"
    fresh = [m for m in made if m[2]]
    both = sum(chance.values())
    copies = sum(copied.values())
    zh = {"c_justice": "正义", "c_chariot": "战车", "c_strength": "力量", "c_death": "死神", "c_fool": "愚者", "c_empress": "皇后"}
    rows = [[zh[k], per(used[k])] for k in ("c_justice", "c_strength", "c_chariot", "c_death", "c_fool", "c_empress")] + [["其余各种", per(sum(v for k, v in used.items() if k not in zh))]]
    fool = sorted(fools, key=lambda k: -fools[k])
    return f"""
<h2 id="handy">拆包时用手里的牌：它会不会用，学不学得会</h2>
{HANDY_SAYS(x, d, used, fresh, chance, n)}
<h3>没练过，它已经会用</h3>
<p>同样的 {n:,} 个开局、同一个网络，只把选项打开，一局都没训练。通关 {pct(x["now"].mean(), 1)}，不打开是 {pct(x["old"].mean(), 1)}（差 {about((d.mean(), 1.96 * d.std(ddof=1) / n ** 0.5))}）。拆包时用掉手里的牌，每局 {x["use"].mean():.1f} 次，{pct((x["use"] > 0).mean())} 的局用过。</p>
{table(["拆包时用掉手里的", *(r[0] for r in rows)], [["每局几次", *(r[1] for r in rows)]])}
<h3>先强化、再照着抄</h3>
<p>一共 {len(made)} 次，出现在 {len({m[0] for m in made})} 局里。其中 {len(fresh)} 次是用手里的牌强化的，{sum(m[1] == "c_justice" for m in fresh)} 次贴玻璃，{sum(m[1] == "c_chariot" for m in fresh)} 次贴钢铁。手里有正义或战车、包里又有死神的时候，每局 {per(both)} 次，它这样做：</p>
{table(["怎么做", "占几成"], [["先把手里的贴上，再拿死神", pct(chance["先贴再拿死神"] / both)], ["拿死神，手里的先留着", pct(chance["只拿死神"] / both)], ["贴上，但没拿死神", pct(chance["只贴"] / both)], ["两样都没做", pct(chance["都没有"] / both)]])}
<h3>死神抄了什么，愚者变成了什么</h3>
<ul>
<li><b>死神不只抄玻璃。</b>包里的和手里的死神一共抄了 {copies:,} 次：玻璃牌 {pct((copied["pick", "玻璃牌"] + copied["use", "玻璃牌"]) / copies)}，钢铁牌 {pct((copied["pick", "钢铁牌"] + copied["use", "钢铁牌"]) / copies)}，别的强化牌 {pct((copied["pick", "别的强化牌"] + copied["use", "别的强化牌"]) / copies)}，没有强化、只有蜡封或版本的 {pct((copied["pick", "带蜡封或版本的牌"] + copied["use", "带蜡封或版本的牌"]) / copies)}，什么都没有的 {pct((copied["pick", "没强化的牌"] + copied["use", "没强化的牌"]) / copies)}。</li>
<li><b>愚者也用上了，</b>{sum(fools.values())} 次。愚者会变成最近用过的那张，变出来当场就能再用；它变成{"、".join(f"{TAROT.get(k, k)} {fools[k]} 次" for k in fool[:5])}。</li>
</ul>
{HANDY_TRY()}
"""


def HANDY_SAYS(x, d, used, fresh, chance, n):
    miss = got.handy_miss()
    if miss is None:
        return ""
    _, does, _, lost, rare = miss
    return f"""<p><b>它会用，可是最值钱的那一手，它多半不会主动做。</b>打开选项以后，一局都没练，它拆包时就会用掉手里的牌，也会先贴再抄，整局的通关率没有变。难在接下来的学：手里有正义、包里有死神，它有 {pct(1 - does)} 不会先贴；这些局面照你说的做一整套，通关多 {plain(lost)} 个百分点。<b>你怕它学不会，怕得有道理：</b>给每张牌估价时只看一步，贴完、还没抄的时候看不出好处，见{LATER("paste")}。</p>"""


ZH_KIND = {"combo": "手里有强化牌或改花色的牌，包里有死神或神秘生物", "death": "手里有死神", "fool": "手里有愚者", "other": "手里有别的能用的牌", "all": "合起来"}


def HANDY_TRY():
    t, miss = got.handy_try(), got.handy_miss()
    if t is None or miss is None:
        return ""
    a = t["all"]
    rows = [[ZH_KIND[k], f"{v['n']:,}", pct(v["close"], 1), pct(v["open"], 1), about(v["diff"]), pct(v["used"]), about(v["right"]), about(v["miss"])] for k, v in t.items()]
    n, does, easy, lost, rare = miss
    return f"""
<h3>用在这时候，对不对</h3>
<p>从存好的牌局里，按手里有什么分四类，挑了 {a["n"]:,} 个拆着包、手里有能用的牌的局面。同样的牌用三种打法各打 3 遍：选项关着；打开，随它自己；打开，但第一步和它反着来，它要用的不许用，它不用的硬用一张。</p>
{table(["局面", "几个", "关着，通关", "打开，通关", "打开减关着", "第一步就用", "它用了的，用减不用", "它没用的，硬用减它自己"], rows, True)}
<ul>
<li><b>打开选项，眼下不赚不亏。</b>合起来差 {about(a["diff"])} 个百分点。</li>
<li><b>平均看，它用得不亏，不用也没有漏掉便宜。</b>用了的，用比不用 {about(a["right"])}；没用的，硬用一次 {about(a["miss"])}。随手一用，大多不赚。</li>
<li><b>例外就是你说的正义接死神。</b>上次试过硬做一整套的 {n} 个局面，打开以后它有 {pct(does)} 第一步就贴；不贴的那 {pct(1 - does)}，当时照旧打法打，硬做一整套多 {plain(lost)} 个。单看这一组，误差里也包含零；和上一节全部 {n} 个的 +3.0 ±2.4 对得上。</li>
</ul>
<h3>学不学得会，差在哪里</h3>
<ul>
<li><b>机会不少。</b>每局拆 {len(got.opened()["packs"]) / got.opened()["n"]:.1f} 个塔罗包、幻灵包，正义或战车碰上死神 {sum(got.chains(got.opened()["packs"])[3].values()) / got.opened()["n"]:.2f} 次。一次训练，光是从头打起的 8,800 局里就有两千多次。</li>
<li><b>可是它很少去试。</b>训练时按概率选，不贴的那些里有 {pct(rare)}，它给“先贴”的机会不到 1%，一百次也试不到一次。</li>
<li><b>这里改正一句话。</b>上一版接着写“所以要给这些局面一个保底的机会”，查下来不对：机会不到 1% 的那些，硬贴并没有更好，该多贴的是它本来就有点犹豫的。真正的原因是估价只看一步，见{LATER("paste")}；下一轮怎么练，也以那边为准。</li>
</ul>
"""


# ---------------------------------------------------------------- 按过关率的倒数给 Boss 加权


def boss_part():
    b, swap, drill = got.bosses(), got.boss_swap(), got.boss_practice()
    order = sorted(b, key=lambda k: b[k]["rate"]); hard, easy = order[0], order[-1]
    cup = {w: next(r for r in swap if r[0] == w and r[1] == "bl_final_vessel") for w in ("小盲", "大盲")}
    tried = [k for k in sorted(drill, key=lambda k: -drill[k][0]) if drill[k][2] is not None]
    look = searched()
    wan = lambda n: f"{n / 1e4:.1f} 万" if n >= 1e4 else f"{n / 1e3:.1f} 千"
    chart = dots([(f"{boss_name(k)}（练 {wan(drill[k][0])}场）", [(100 * drill[k][2], "--s1", False)], (100 * (drill[k][2] - drill[k][3]), 100 * (drill[k][2] + drill[k][3]), "--s1"), [f"涨 {about(drill[k][2:4])} 个百分点", f"门口练了 {drill[k][0]:,.0f} 场"]) for k in tried], -4, 6, (-4, -2, 0, 2, 4, 6), lambda v: minus(f"{v:+d}") if v else "0", "练完以后，从 Boss 门口开打，过关率涨了几个百分点", left=230, mark=(0, "没涨"))
    rows = [[boss_name(k), pct(b[k]["rate"], 1), f"{b[k]['weight']:.2f}", f"{b[k]['often']:.2f}", minus(f"{100 * b[k]['cost']:+.1f}"), pct(b[k]["share"], 1), pct(b[k]["weighed"], 1), f"{drill[k][0]:,.0f}" if k in drill else "—", about(drill[k][2:4]) if k in drill and drill[k][2] is not None else "没考"] for k in order]
    w = [b[k]["weight"] for k in b]
    antes = got.boss_antes()
    return f"""
<h2 id="boss">按过关率的倒数给 Boss 加权，要不要</h2>
<p><b>奖励不要动。抽样上次已经这样做过，偏得还更狠，难的 Boss 大多没练出来。</b>要多练，就按“还能学到多少”来抽，不按“多难”来抽。这一节只用存好的牌局算，没有新打牌。</p>
<h3>倒数有多大</h3>
<p>最难的是{boss_name(hard)}，过关率 {pct(b[hard]["rate"])}，倒数换成权重是 {b[hard]["weight"]:.2f} 倍；最容易的{boss_name(easy)} {pct(b[easy]["rate"])}，是 {b[easy]["weight"]:.2f} 倍。最大的只有最小的 {max(w) / min(w):.2f} 倍，本来就不算陡。</p>
<h3>改奖励：难的 Boss 本来就多给了，再乘倒数会教错</h3>
<ul>
<li><b>训练里已经偏向难的 Boss。</b>价值头先猜这一场能不能过，猜差了多少，就按多少来奖惩。过关率 67% 的 Boss，过了奖 0.33，没过罚 0.67；97% 的，过了只奖 0.03。{boss_name(hard)}碰到的次数只比{boss_name("bl_tooth")}多 {10 * (b[hard]["often"] / b["bl_tooth"]["often"] - 1):.0f} 成，却占全部奖惩的 {pct(b[hard]["share"])}，{boss_name("bl_tooth")}只占 {pct(b["bl_tooth"]["share"], 1)}。</li>
<li><b>乘了倒数，会教它不去重抽 Boss。</b>第 8 底注最后的 Boss 只有靛紫之杯和蔚蓝之铃两种，碰上靛紫之杯，跳过盲注拿 Boss 标签，就能换成蔚蓝之铃。在小盲跳，通关多 {100 * cup["小盲"][4]:.1f} 个百分点；在大盲跳，多 {100 * cup["大盲"][4]:.1f} 个。奖励乘了倒数，打赢靛紫之杯给得更多，跳的好处就变成 {minus(f"{100 * cup['小盲'][5]:+.1f}")} 和 {minus(f"{100 * cup['大盲'][5]:+.1f}")}，等于教它别跳。<b>而该跳没跳，正是后面机器挑出来的错里亏得最多的那一个</b>：打，通关 42%；跳，95%。</li>
<li><b>第 3 到第 7 底注，几乎没有影响。</b>跳大盲拿杂耍标签、留一张正义打 Boss、提前囤牌，这几样乘不乘倒数，哪个划算都不变。</li>
</ul>
<p>理论上也是这样。有一种改奖励的办法（势函数）证明了不会改变最好的打法（{cite("SHAPE")}引 Ng 等，1999）；按 Boss 乘一个倍数不是这种，因为 Boss 是可以换的，上面那条就是例子。</p>
<h3>改抽样：不会教错，但上次已经做过</h3>
<p>多抽难的 Boss，只改变练什么，不改变怎样打算赢。上次训练，从 Boss 门口开打练了 {sum(v[0] for v in drill.values()) / 1e4:.0f} 万场，每种抽多少，看它让牌局少赢多少、手法还有没有余地，抽得最多的是最少的 13 倍，比倒数偏得多。练完再考：同样的家底，从门口开打，过关率涨了多少？</p>
{figure("练得多，不等于涨得多", "上次训练里，每种 Boss 从门口练了多少场，练完涨了几个百分点（三次训练取平均的网络；误差只含牌局的运气）。从上到下，练得越来越少。", chart, table(["Boss", "过关率", "倒数权重", "每局碰几次", "要是和不难的一样好过，多通关几个百分点", "占训练奖惩", "加权以后占", "上次门口练几场", "练完涨几个百分点"], rows))}
<ul>
<li><b>练得最多的眼睛和燧石，只涨了 {100 * drill["bl_eye"][2]:.1f} 和 {100 * drill["bl_flint"][2]:.1f} 个百分点。</b>每一步往后多试打几遍再出手，眼睛还能多过 {plain(look["bl_eye"][2:4], 0)} 个，燧石 {plain(look["bl_flint"][2:4], 0)} 个（每种试了 {look["bl_eye"][4]} 场）：余地多半有，光靠多练没有学到。</li>
<li><b>涨得最多的是巨蟒，{100 * drill["bl_serpent"][2]:.1f} 个</b>，因为窍门简单，一次少弃几张就行。</li>
<li><b>水、围墙、靛紫之杯，手法上看不出多少余地。</b>同样往后试打，水多过 {plain(look["bl_water"][2:4], 0)} 个，围墙 {plain(look["bl_wall"][2:4], 0)}，靛紫之杯 {plain(look["bl_final_vessel"][2:4], 0)}，都在误差以内。这几种多半难在牌不够强，要在前面几个底注把牌养强，在门口练帮不上多大忙。</li>
</ul>
<p>别人的做法也是这样：{cite("LEVEL")}按“以后再练还能学到多少”来抽练习局面，不按难度；{cite("UED")}指出，专挑最难的，常常挑出根本过不去的，他们改成挑“两个策略成绩差得最多”的。</p>
<h3>如果是说每个底注</h3>
<p>也算了一下。取平均的网络，走到并打过第 1 到第 8 底注 Boss 的局分别占 {"、".join(pct(v) for v in antes)}，倒数最多差到 {1 / antes[-1]:.1f} 倍。现在的奖励一层比一层多 1.5 倍，第 8 底注是第 1 底注的 17 倍。换成倒数，等于把奖励又挪回前面几个底注，是往回走。</p>
<h3>要做的话，这样做</h3>
<ul>
<li>奖励不动。</li>
<li>抽样的权重换成“碰到几次 × 还能多过多少 × 打过以后值多少”，每转一轮重新估一遍，不用过关率的倒数。</li>
<li>从 Boss 门口开打的场数减下来。现在每次更新练 2,300 场，1,600 场是从 Boss 门口开打的；大部分换成拆包时的练习局面，正好用来练上一节的新选项。</li>
<li>第 8 底注碰上靛紫之杯该跳就跳，下一轮先示范。这一个错亏得最多，用现成的标签就能补上。</li>
</ul>
"""


# ---------------------------------------------------------------- 玻璃


def glass_part():
    played, waste, sure, part, spare = got.saving()
    chance = lambda n: 1 - comb(50 - n, 8) / comb(50, 8)
    return f"""
<h2 id="glass">玻璃牌：该打还是该攒</h2>
<p><b>为什么值这么多：</b>一张玻璃让这一手翻倍，三张一起打就是 8 倍；中后期主力牌型升一级，分数只多一到两成半。上次量的是牌组里多了 3 张以后能多通关多少，不是说见了就打。</p>
<p>它现在是这样用的：</p>
<ul>
<li><b>它已经会省了。</b>每局打出 {played:.1f} 张玻璃，{pct(sure)} 是打在“这一手稳过关”的时候。这些手里，换一手也稳过、还能少用玻璃的，只有 {pct(part, 1)}；算下来每局白打 {waste:.2f} 张。</li>
<li><b>没有别的稳过关打法时，它才打。</b>有 {pct(spare)} 的手，玻璃就算当普通牌也够分，只是同花或顺子里正好有它，躲不开。</li>
</ul>
{hoard_part()}
<h3>玻璃碎了，死神就抄不到</h3>
<p>你担心的这件事，算一下就很清楚。50 张牌的牌组，拆塔罗包发 8 张，里面至少有一张玻璃的机会：</p>
{table(["牌组里有几张玻璃", *(str(n) for n in (1, 2, 3, 4, 6, 8))], [["发出来的 8 张里至少有一张", *(pct(chance(n)) for n in (1, 2, 3, 4, 6, 8))]])}
<p>牌组里只有一两张玻璃时，死神多半抄不到。所以“手里留一张正义，等死神”能把这件事变成百分之百，这正是上面那个漏掉的选项值钱的地方。</p>
"""


def hoard_part():
    if load("think-hoard") is None:
        return "<p>（“攒着不打”的对照测试还在跑）</p>"
    h = lambda on=None: got.duel("think-hoard", 0, 1, on)
    a = h()
    rows = [("全部", a), ("第 1 到 3 底注", h(lambda w: w[:, 1] <= 3)), ("第 4、5 底注", h(lambda w: (w[:, 1] == 4) | (w[:, 1] == 5))), ("第 6 到 8 底注", h(lambda w: w[:, 1] >= 6)), ("至少还剩 3 次出牌、2 次弃牌", h(lambda w: (w[:, 2] >= 3) & (w[:, 3] >= 2)))]
    return f"""
<h3>硬要攒，会不会更好</h3>
<p>挑了 {a["n"]} 个真实局面：手里有一手稳过关，里面有玻璃，而且至少还剩两次出牌。同样的牌打两遍：一遍照打；一遍这一步不许打玻璃，换成它第二想做的，以后照常。{HOARD_SAYS(a)}</p>
{table(["", "局面", "照打，通关", "先不打玻璃，通关", "差，百分点"], [[zh, f"{v['n']}", pct(v["通关"][0], 1), pct(v["通关"][1], 1), about(v["通关"][2:])] for zh, v in rows])}
"""


def HOARD_SAYS(a):
    z = load("think-hoard")
    passed, _, more, err = a["通关"]
    here = (z["stage"] > z["now"][z["who"][:, 0].astype(int)]).mean()
    return f"""</p>
<p><b>结果打平：</b>先不打玻璃的，最后通关多 {plain((more, err))} 个百分点，哪一段底注都看不出好处，也看不出坏处。两边这一关都有 {pct(here, 1)} 过得去，所以硬攒不危险；只是一手平均才碎 {z["broke"].mean():.2f} 张，省一次省不下多少。</p>
<p>所以不用为“攒玻璃”加规则。想让玻璃多起来，让死神多抄到几张，比少打几张更管用。这里只改了一步，从头到尾都攒着，没有试过。"""


# ---------------------------------------------------------------- 流派和份数


def grid_chart(rate):
    """三行是流派，三列是独立训练，右边和下面写两个方向各怎么合。"""
    left, top, w, h, step, down = 168, 44, 118, 46, 130, 60
    out = [f'<text x="{left + step * j + w / 2}" y="26" text-anchor="middle">第 {j + 1} 次训练</text>' for j in range(3)]
    rows = (("主力", "顺子、同花都打", "--s1"), ("同花流", "不给升顺子的星球牌", "--s8"), ("同点数流", "三条、葫芦、四条", "--s4"))
    for i, (zh, note, color) in enumerate(rows):
        y = top + i * down
        out.append(f'<text class="n" x="0" y="{y + 20}">{zh}</text><text x="0" y="{y + 38}">{note}</text>')
        for j in range(3):
            x = left + step * j
            out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="var(--wash)" stroke="var(--line)"/><path d="M{x + 3},{y + 9}v{h - 18}" stroke="var({color})" stroke-width="3" stroke-linecap="round"/><text class="n" x="{x + w / 2}" y="{y + 28}" text-anchor="middle">一个网络</text>')
    x, y = left + step * 3 + 4, top + 23
    out.append(f'<path d="M{x},{y}h34" stroke="var(--soft)" stroke-width="1.5"/><path d="M{x + 34},{y}l-7,-4v8z" fill="var(--soft)"/>')
    out.append(f'<text class="v" x="{x + 44}" y="{y - 4}">横着合：取平均</text><text x="{x + 44}" y="{y + 14}">{pct(rate["一份"], 1)} → {pct(rate["三份平均"], 1)}，投票 {pct(rate["三份投票"], 1)}</text>')
    x, y = left + w / 2, top + 3 * down - 8
    out.append(f'<path d="M{x},{y}v30" stroke="var(--soft)" stroke-width="1.5"/><path d="M{x},{y + 30}l-4,-7h8z" fill="var(--soft)"/>')
    out.append(f'<text class="v" x="{x + 14}" y="{y + 20}">竖着合：每一步，听估得最高的那个流派</text><text x="{x + 14}" y="{y + 38}">普通开局里没有变强，只在有超强牌的局面里多 7 个百分点</text>')
    return _svg(860, top + 3 * down + 40, "".join(out), "三个流派乘三次训练")


def school_part():
    rate, gaps = got.rounds()
    return f"""
<h2 id="grid">三个流派、三个策略，是两个方向</h2>
<p><b>是的，它们在不同的维度上。</b>一共练了 3 × 3 = 9 个网络：三行是三个流派，练的东西不一样；三列是三次独立训练，同一件事各练一遍，只是牌局不同。你说的“三个策略”，是主力这一行的三个。</p>
{figure("九个网络，两个方向", "每个格子是一个网络，都从同一个起点练出来。百分数是普通开局的通关率。", grid_chart(rate))}
<ul>
<li><b>横着合（同一个流派的三次训练），合的是运气。</b>三个学的是同一件事，学偏的地方各不相同，合起来就抵消一部分。可以把参数取平均，变回一个网络；也可以投票，打牌时三个都算一遍。现在用的就是主力这一行的平均。</li>
<li><b>竖着合（三个流派），合的是专长。</b>每到一步，三个流派各估一次“照我的打法走下去，通关的机会有多大”，照估得最高的来；要换流派，得多估 2 个百分点才换。合起来以后，58% 的局一次都没换过，大多数时候听的还是主力。</li>
<li><b>三个流派教给同一个网络，还没试过。</b>上次教的是同一个流派的三个策略。</li>
<li><b>两个方向不能混着平均。</b>这次补打了两组，同样的 {got.N:,} 个开局：主力三个加同花流三个，六个一起平均，通关 {pct(rate["六份平均"], 1)}；九个全平均，{pct(rate["九份平均"], 1)}。只平均主力三个是 {pct(rate["三份平均"], 1)}。混进别的流派，横着合赚到的就全赔回去了。</li>
</ul>
"""


def count_part():
    rate, gaps = got.rounds()
    top, lost, far = got.more(["一份", "两份平均", "三份平均"])
    vote = got.more(["一份", "两份投票", "三份投票"]) if "两份投票" in rate else None
    groups = ["1 份", "2 份", "3 份", "5 份（估）", "7 份（估）"]
    mean = [rate["一份"], rate["两份平均"], rate["三份平均"], far[5][0], far[7][0]]
    series = [("取平均", mean, "--s1")]
    if vote:
        series.append(("投票", [None, rate["两份投票"], rate["三份投票"], vote[2][5][0], vote[2][7][0]], "--s2"))
    chart = columns(groups, series, 0.4, (0, 0.1, 0.2, 0.3, 0.4), whole, "份数和通关率", left=48)
    long = gaps["一半，三份平均", "三份平均"]
    return f"""
<h2 id="more">五个、七个策略，或者加大样本，值不值</h2>
<p><b>五个比三个大约多 1 个百分点，七个多 1 到 2 个，不划算。</b>省下的时间，拿去从平均出来的网络再练一轮更值。</p>
{figure("练几份、怎么合，通关率多少", f"前三组是同样 {got.N:,} 个开局实打的，后两组是推算的。", chart, table(["", "取平均", "投票"], [[g, whole(a), "" if not vote or series[1][1][i] is None else whole(series[1][1][i])] for i, (g, a) in enumerate(zip(groups, mean))]), legend([("取平均，合成一个网络", "--s1"), ("投票，打牌时几个都要算", "--s2")] if vote else [("取平均", "--s1")]))}
<p>推算的办法：多练一份，抵消的只是运气，运气造成的损失跟份数成反比。拿取平均的成绩算，只练一份损失 {100 * lost:.1f} 个百分点，三份剩 {100 * lost / 3:.1f} 个，五份剩 {100 * lost / 5:.1f} 个，七份剩 {100 * lost / 7:.1f} 个。份数再多，取平均也就到 {pct(top)} 左右{f"，投票到 {pct(vote[0])} 左右" if vote else ""}，因为这一轮学到的东西就这么多。</p>
<p><b>这也解释了以前的一个怪事：单独练一次经常看不出长进。</b>这一轮真学到的东西值 {100 * (top - rate["起点"]):.1f} 个百分点，单次训练的运气又吃掉 {100 * lost:.1f} 个，正好抵光。</p>
<h3>加大一次训练的样本量</h3>
<ul>
<li><b>练得更久：这一轮看不出好处。</b>训练中途存过档，我把练到一半的三份也取了平均，通关 {pct(rate["一半，三份平均"], 1)}，练满是 {pct(rate["三份平均"], 1)}，差 {span((-long[0], -long[2], -long[1]))}。单份也一样，练到一半 {pct(rate["一半，一份"], 1)}，练满 {pct(rate["一份"], 1)}。</li>
<li><b>每一步用更多局：要加几十倍才算解决。</b>第 10 份报告量过，两批各 400 局算出来的改进方向几乎不相干；出牌网络要方向可靠，一批约要 2 万局，是现在的 50 倍。</li>
<li><b>只加两三倍，和多练几份是同一笔账。</b>用三倍的局数算一步，和三份各算一步再平均，抵消的运气差不多（{cite("SGD")} 在简单的问题上证明过，两种做法一样快）。分开练还能投票，还能看出运气有多大，所以我选分开练。</li>
</ul>
{table(["做法", "多花多少显卡时间", "大约多几个百分点"], [
    ["3 份改成 5 份，取平均", "62 分钟", span(far[5][3:])], ["3 份改成 7 份，取平均", "124 分钟", span(far[7][3:])],
    ["每份练的局数加倍（从 5 万到 10 万）", "47 分钟", span((-long[0], -long[2], -long[1])) + "，看不出"],
    ["不再练，打牌时改成三个投票", "0，但打牌要两到三倍的时间", span(gaps["三份投票", "三份平均"])], ["从平均出来的网络再练一轮，再平均", "95 分钟；每份只练一半的话 47 分钟", f"上一轮是 {span(old.soup()[1]['三次取平均', '起点'])}，往后会越来越少"],
], True)}
<p><b>所以我的建议是：还是三份，每份只练一半，把省下的时间拿去多转几轮。</b></p>
"""


# ---------------------------------------------------------------- 接下来怎么迭代


def next_part():
    some, every, mean, n = got.room()
    return f"""
<h2 id="next">低垂的果子摘完了，接下来怎么迭代</h2>
<p><b>我的看法：一步一步地抠，已经抠不出什么了。剩下的好处在三个地方：它现在选不了的动作，几步连着做的套路，还有一轮一轮慢慢攒。</b>前两样过去多半靠你说，以后让机器成批地找，你来出主意。</p>
<h3>先看还有没有空间</h3>
<p>有。同样的 {got.N:,} 个开局，这一代 {n} 个版本都打过，单个版本通关 23% 到 30%，可是<b>至少有一个版本通关的开局占 {pct(some)}</b>，全都通关的只有 {pct(every, 1)}。里面有运气，不等于这些局都能稳赢；但大多数开局不是死局，输赢多半定在后面的抽牌和选择上。</p>
{regret_part()}
{sift_part()}
{lack_part()}
{noise_part()}
{big_part()}
{you_part()}
{plan_part()}
"""


ZH = {"tarot_pack": "开着塔罗包", "spectral_pack": "开着幻灵包", "战斗中": "盲注里", "优惠券": "商店里"}
CARD = {"手里要选目标的牌": "用手里的塔罗牌", "c_fool": "用愚者", "c_hermit": "用隐者", "c_high_priestess": "用女祭司", "c_emperor": "用皇帝", "第三种塔罗牌": "用手里第三种塔罗牌", "v_blank": "买“空白”", "v_magic_trick": "买“魔术”", "v_observatory": "买“天文台”"}
WORTH = {
    ("tarot_pack", "手里要选目标的牌"): "<b>已经补上。</b>就是你说的那一手，也能腾出空位",
    ("spectral_pack", "手里要选目标的牌"): "<b>已经补上。</b>和塔罗包是同一段代码",
    ("优惠券", "v_blank"): "不补。它本身没有作用，升级以后只加小丑牌位",
    ("优惠券", "v_magic_trick"): "先不补。货架上会多出游戏牌，用处多大没量过",
    ("战斗中", "c_fool"): "先不补。回到商店也能用，抄的是最后用过的那张",
    ("战斗中", "c_hermit"): "不补。翻倍的是钱，回商店用一样",
    ("战斗中", "第三种塔罗牌"): "可以补。有水晶球、拿着三种牌时才碰得到",
    ("优惠券", "v_observatory"): "值得试。手里留着的星球牌，会让对应牌型的倍率乘 1.5",
}


def lack_part():
    rows = [r for r in got.lack() if r[:2] in WORTH]
    return f"""
<h3>选不了的，先补上（拆包这两项已经补好）</h3>
<p>你今天指出的那一手，机器自己也能找出来：把 {got.N:,} 局逐步重放，每一步比一比“游戏允许什么”和“网络能选什么”，差出来的就是漏掉的选项。跑一遍只要十几秒。</p>
{table(["漏掉的选项", "碰到过的局", "每局几次", "补不补"], [[f"{ZH[a]}，{CARD[b]}", pct(g), f"{n:.1f}", WORTH[a, b]] for a, b, n, g in rows], True)}
<p>第 7 份报告里通关从 5.2% 涨到 13.0%，全部来自新放开的动作。所以补选项排第一，每次改完规则都该重跑这张表。</p>
"""


def regret_part():
    if load("think-regret") is None:
        return "<h3>单独一步，已经抠不动了</h3><p>（还在跑）</p>"
    x = got.regret()
    order = sorted(x, key=lambda k: -x[k]["差别"][0])
    real = lambda v: f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"
    walk = lambda n: f"{round(n, -1):,.0f}" if n < 5000 else "几千以上"
    return f"""
<h3>单独一步，已经抠不动了</h3>
<p>我原来的打算是让它每步多想一会儿：几种选法各打很多遍，挑最好的，再把答案教给它。双陆棋的程序这样做，效果很好（{cite("ROLL")}）。动手之前先试了试：每类决定抽 {x[order[0]]["局面"]} 个真实局面，它最想选的三个选项各走 16 遍，打到这个底注结束，再看通关的机会。</p>
{table(["哪类决定", "每局几次", "几个选项真实差多少", "走一遍的波动", "要走几遍才分得清", "走 16 遍再挑，每步多"], [[got.WHERE[k], f"{x[k]['每局']:.0f}" if x[k]["每局"] >= 10 else f"{x[k]['每局']:.1f}", real(x[k]["差别"]), f"{100 * x[k]['一遍']:.0f}", walk(x[k]["要走"]), about(x[k]["赚"])] for k in order])}
<p class="sub" style="margin:0">除了次数，都是百分点。方括号是 95% 区间。</p>
<ul>
<li><b>走 16 遍再挑，没有变好。</b>六类都和 0 分不开。</li>
<li><b>差别太小，运气太大。</b>它最想选的几种做法，真实差别多半不到 3 个百分点；走一遍，运气就能晃 12 到 17 个。要分清，每个选项得走几百遍，一步要想 4 到 14 秒，攒一万道题要半天到一天半。双陆棋那篇论文也写了，一步要走几万遍，用的是超级计算机。</li>
<li><b>这就是你说的“噪声更大”。</b>反过来也是好消息：它排在最前面的几种做法本来就差不多好，单步上很少有明显的傻。</li>
</ul>
"""


def sift_part():
    if load("sift") is None:
        return "<p>（成批的测试还在跑）</p>"
    x, again = got.sifted(), got.sifted("sift-again") if load("sift-again") is not None else []
    bad, second = [r for r in x if r[1] < -r[2]], {r[0]: r for r in again}
    every = [[named(k), f"{often:.1f}" if often >= 0.1 else f"{often:.2f}", str(n), about((m, e))] for k, m, e, n, often in sorted(x, key=lambda r: -r[1])]
    steps, up = sum(v["每局"] for v in got.regret().values()), old.soup()[1]["三次取平均", "起点"][0]
    return f"""
<h3>一类一类地比，也没有更好的</h3>
<p>一个局面上分不清，那就把同一类做法放到几百个局面里一起比，看它是不是一直看错了哪一类。我试了 {len(x)} 类，都是商店里和拆包时的决定：每类找 {max(r[3] for r in x)} 个它没有这样选的局面，硬换成这一类，看通关的机会多了还是少了。</p>
{figure("硬换成这一类，通关的机会多几个百分点", "每个点是一类做法，从好到坏排；竖线是 95% 误差。指上去看是哪一类。", spread_chart(x), table(["硬换一次成为", "每局能换几次", "局面", "差，百分点"], every), legend([("和 0 分不开", "--s1"), ("明显更差", "--soft")]))}
<ul>
<li><b>没有一类明显更好，{len(bad)} 类明显更差。</b>多买什么、改拿什么、多开哪种包、多跳哪种盲注，已经没有哪一类是它一直看错的。打牌这一边没有成批试过，外部审计以后就在那里找到一个：见{LATER("room")}。</li>
<li><b>看着最好的 {len(again)} 类，大半也是碰巧。</b>换一批牌、每个局面改走 12 遍，五类回到 0；还剩一点的是“拆包时用掉手里的正义”，就是这次补上的那个选项。</li>
</ul>
{table(["看着最好的几类", "初选，百分点", "复查，百分点"], [[named(k), about((m, e)), about(second[k][1:3])] for k, m, e, *_ in x[: len(again)]])}
{hanged_part()}
<h3>那为什么再练还会涨</h3>
<p>一局约 {round(steps, -1):.0f} 个决定，每个只要多 {100 * up / steps:.3f} 个百分点，合起来就是上一轮涨的 {100 * up:.1f} 个。差别这么小，一个一个试是试不出来的；训练把十万局里的微弱信号加在一起，几份取平均再把运气去掉，攒的就是这个。所以还能接着练，只是每一轮多半会越涨越少。</p>
<h3>想一步涨多一点，得靠套路</h3>
<p>你说的“先贴再抄”就是例子：几步连着，每次值 3 个百分点。第 6 份报告里的蓝封和死神抄牌也是这样：几步要连着做对才有好处，它自己碰不出来，先示范几遍才学会。所以下次成批试的，该是两三步连着的套路，还有打牌这一边、按具体情形分的做法。</p>
"""


def spread_chart(x):
    """每类一个点，从好到坏排，竖线是误差。"""
    x = sorted(x, key=lambda r: -r[1])
    left, width, high, low, height = 44, 860, 4, -13, 300
    at, y = lambda i: left + 14 + i * (width - left - 24) / (len(x) - 1), lambda v: 10 + (high - v) / (high - low) * (height - 20)
    out = [f'<line x1="{left}" x2="{width}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="var({"--axis" if t == 0 else "--grid"})"/><text x="{left - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{f"{t:+d}".replace("-", "−") if t else "0"}</text>' for t in (4, 0, -4, -8, -12)]
    for i, (k, m, e, n, often) in enumerate(x):
        color, m, e = "--soft" if m < -e else "--s1", 100 * m, 100 * e
        out.append(_hot([named(k), (about((m / 100, e / 100)), "个百分点"), (f"{often:.1f}", "次，每局能换")], f'<rect class="hit" x="{at(i) - 4.5:.1f}" y="0" width="9" height="{height}"/><path d="M{at(i):.1f},{y(m + e):.1f}V{y(m - e):.1f}" stroke="var({color})" stroke-width="1.5" opacity=".45"/><circle class="mark" cx="{at(i):.1f}" cy="{y(m):.1f}" r="3.5" fill="var({color})"/>'))
    first, last, roof = x[0], x[-1], max(100 * (m + e) for _, m, e, *_ in x[:14])
    out.append(f'<text class="v" x="{at(0) + 10:.1f}" y="{y(roof) - 6:.1f}">{named(first[0])}</text><text class="v" x="{at(len(x) - 1) - 10:.1f}" y="{y(100 * last[1]) + 5:.1f}" text-anchor="end">{named(last[0])}</text>')
    return _svg(width, height, "".join(out), "各类做法硬换一次的好坏")


def named(k):
    """成批试的一类做法，写成话。"""
    way, x = k
    fixed = {"reroll": "多刷新一次货架", "leave_shop": "不再买，马上离开"}
    if way in fixed:
        return fixed[way]
    if way == "open_pack":
        return f"买{x}"
    if way == "skip":
        return f"跳过盲注，拿{tagged(x)}"
    what = "改花色的牌" if x == "suit" else ENHANCED.get(x) or (TRIM[x.split("_")[1]] + "牌" if x.startswith(("seal_", "edition_")) else watch.item(x)[1])
    if way == "pick":
        return ("标准包里拿" if x in ENHANCED or x.startswith(("seal_", "edition_")) else "塔罗包里拿" if x == "suit" or watch.item(x)[0] == "tarot" else "幻灵包里拿") + what
    return {"hold": "拆包时当场用掉手里的", "buy_card": "货架上买下", "buy_and_use": "买下就用：", "buy_voucher": "买优惠券"}[way] + what


def hanged_part():
    """货架上的倒吊人，单独查的那一遍。"""
    if load("hanged-far") is None:
        return ""
    (_, near, near_e, n, _), = got.sifted("hanged-near")
    far = got.duel("hanged-far", 0, 1, arm=1)["通关"]
    return f"""
<p><b>倒吊人单独又查了一遍。</b>你一直觉得删牌被低估，它在货架上又几乎不买，所以另找了 {n} 个第 6 到 8 底注、买得起也放得下的局面，硬买一次。到这个底注结束，通关的机会差 {about((near, near_e))} 个百分点；打到底，通关率 {pct(far[0], 1)} → {pct(far[1], 1)}，差 {about(far[2:])}。{HANGED_SAYS(near, near_e, *far[2:])}</p>
"""


def HANGED_SAYS(near, near_e, far, far_e):
    return "上一份报告把它不买倒吊人列成例外，现在量清楚了：单买一张看不出好处，它不买不算错。删牌值钱要成批，还要删对：第 11 份报告里，从牌组两端一口气删掉 6 张，通关多 12.5 个百分点；一张倒吊人只能从手里的 8 张里挑两张。攒几张一起删，才值得当套路试。"


def noise_part():
    need = {g: got.games_needed(g) for g in (0.05, 0.03, 0.02, 0.01)}
    about_ = lambda n: f"约 {n / 10000:.1f} 万" if n >= 10000 else f"约 {round(n, -2):,.0f}"
    minutes = lambda n: f"{2 * n / 3072 * 3.1:.0f} 分钟"
    card, move = old.pairing()
    return f"""
<h3>噪声会不会大到看不清</h3>
<p>你的担心是对的：提升越小，越难分清是本事还是运气。不过算下来还够用：</p>
{table(["两个策略通关率差多少", "要看得出来，两边各打几局", "显卡要多久"], [[f"{100 * g:.0f} 个百分点", about_(n), minutes(n)] for g, n in need.items()])}
<p>这是“八成把握看得出来”的局数，两个策略打同一批开局。真正的麻烦在训练那一头：一步好不好，信号太弱。能用的办法：</p>
<ul>
<li><b>成对比。</b>同一个局面、同样的牌，两种做法各打一遍，直接相减。上次量过：牌一样、只换用法，要打的局数能少 {pct(1 - move)}；比“多一张牌和不多”，少 {pct(1 - card)}。</li>
<li><b>同一类放在一起比。</b>单独一个局面要走几百遍，几百个局面各走三遍也一样准，还能看出它是不是一直看错了这一类。</li>
<li><b>不打到底。</b>打到这个底注结束，后面用价值头的估计。走一遍的波动从 45 个百分点降到 12 到 17 个。</li>
<li><b>扣掉已知的运气。</b>扑克的研究用这种办法，要打的手数不到原来的十分之一（{cite("AIVAT")}）。我们还没试过。</li>
</ul>
"""


def big_part():
    return """
<h3>加大网络、让它疯狂学，为什么我排在后面</h3>
<ul>
<li><b>现在的网络还装得下。</b>上一轮把三个策略的投票教给一个网络，打同样的开局，学生通关 23.4%，三个老师投票是 23.3%。学生把老师会的全学到了，说明 108 万个参数还没满。30 万个参数的学生是 21.8%，那才是装不下。</li>
<li><b>现在学得慢，是信号弱，不是脑子小。</b>以前加宽、换 Transformer，自己练的时候都没有涨。</li>
<li><b>什么时候该加：</b>有了明显比它强的老师（几个网络投票，或者示范的套路），它却怎么学都学不像，那才是装不下。到时候再加，一眼就看得出有没有用。</li>
</ul>
"""


def you_part():
    return f"""
<h3 id="help">你还能帮上什么</h3>
<p>胜率比你高，不等于你看不出它的毛病。今天这个漏洞我查了好几轮统计都没发现，是你一句“手打的时候还挺常见”带出来的。以后你不用告诉它每一步怎么打，更有用的是两件事：</p>
<ul>
<li><b>说套路，说情形。</b>几步连着做的操作最难自己碰出来；单独一步也有用，只要说清是什么情形下该做。哪怕少见，也值得问一句“我会这样操作，它做得到吗”。每个套路我五六分钟就能量出值多少。</li>
<li><b>看它最贵的几手。</b>不用整局看回放，只看复查过、确实选亏了的那几手，想想它为什么会错。</li>
</ul>
{worst_part()}
"""


ENHANCED = {"m_glass": "玻璃牌", "m_steel": "钢铁牌", "m_mult": "倍率牌", "m_bonus": "奖励牌", "m_lucky": "幸运牌", "m_wild": "万能牌", "m_gold": "黄金牌", "m_stone": "石头牌"}


def tagged(t):
    """标签的名字，英文名和中文之间留个空。"""
    return f" {TAG[t]} 标签" if TAG[t].isascii() else f"{TAG[t]}标签"


def face(c):
    """一张牌，红桃方片写成红色，强化、版本、蜡封跟在后面。"""
    if c is None:
        return "暗牌"
    return f'<b class="{"red" if c[0] in ("Hearts", "Diamonds") else "ink"}">{full_card(c)}</b>'


def say(o, m):
    """一个动作写成一句话。"""
    hand = o["hand"]
    on = lambda aim: [] if aim is None else [hand[i] for i in range(len(hand)) if aim >> i & 1] if isinstance(aim, int) else [hand[i] for i in aim]
    name = lambda x: face(x) if isinstance(x, tuple) else watch.item(x)[1]
    fixed = {"leave_shop": "什么都不买，离开", "skip_pack": "包里的都不要", "play_blind": "打"}
    if m[0] in fixed:
        return fixed[m[0]]
    if m[0] == "reroll":
        return f"花 {o['reroll_cost']} 元刷新"
    if m[0] == "skip_blind":
        return f"跳过，拿{tagged(o['skip_tags'][o['next_blind'] == 'Big'])}"
    if m[0] in ("play", "discard"):
        return ("出 " if m[0] == "play" else "弃 ") + " ".join(map(face, on(m[1])))
    zone = {"pick": "pack", "use": "consumables", "sell": "consumables", "buy_voucher": "shop_vouchers", "open_pack": "shop_packs"}.get(m[0], "shop")
    x = o[zone][m[1]]
    what = name(x if zone == "pack" else x[0])
    verb = {"pick": "拿", "use": "用掉", "sell": "卖掉", "buy_voucher": "买优惠券", "open_pack": "买", "buy_card": "买下留着：", "buy_and_use": "买下就用："}[m[0]]
    aim = on(m[2]) if len(m) > 2 else []
    where = f"，把 {face(aim[0])} 变成 {face(aim[1])}" if len(m) > 2 and isinstance(m[2], tuple) else f"，贴在 {' '.join(map(face, aim))}" if aim else ""
    return verb + what + where


def scene(o):
    """把一个局面写成几行。"""
    name = lambda x: watch.item(x)[1]
    blind = {"Small": "小盲", "Big": "大盲", "Boss": " Boss "}[o["next_blind"]]
    boss = boss_name(o["blinds"][2])
    level = "、".join(f"{HAND[h]} {n} 级" for h, n in sorted(o["levels"].items(), key=lambda x: -x[1])[:3] if n > 1) or "都是 1 级"
    deck = [c for c in [*o["unseen"], *o["discard"], *o["hand"]] if c]
    suits = Counter(c[0] for c in deck)
    marks = Counter(c[2] for c in deck if c[2])
    kinds = "、".join(f"{ENHANCED[k]} {n} 张" for k, n in marks.most_common()) or "没有强化牌"
    seal = Counter(c[4] for c in deck if c[4])
    kinds += "".join(f"、{TRIM[k]} {n} 张" for k, n in seal.most_common())
    now = "正在打" if o["phase"] == "hand" else "接下来打"
    rows = [("在哪", f"第 {o['ante']} 底注，{now}{blind}，这个底注的 Boss 是{boss}".replace(" ，", "，"))]
    if o["phase"] == "hand":
        rows += [("分数", f"要 {o['target']:,.0f} 分，已经打了 {o['chips']:,.0f} 分"), ("还剩", f"{o['hands_left']} 次出牌，{o['discards_left']} 次弃牌"), ("手牌", " ".join(map(face, o["hand"])))]
    copy = f"（用掉会变成{name(o['last_used'])}）" if o.get("last_used") else ""  # 愚者抄上一张用过的
    rows.append(("手里的塔罗牌", "、".join(name(k) + copy * (k == "c_fool") for k, _ in o["consumables"]) or "没有"))
    if o["phase"] == "shop":
        shelf = [f"{name(k)}（{p} 元）" for k, p in [*o["shop"], *o["shop_packs"]]] + [f"优惠券{name(k)}（{p} 元）" for k, p in o["shop_vouchers"]]
        rows.append(("货架", "、".join(shelf) or "空的"))
    if o["phase"].endswith("_pack"):
        rows.append(("包里", "、".join(face(x) if isinstance(x, tuple) else name(x) for x in o["pack"])))
        if o["hand"]:
            rows.append(("发出来的牌", " ".join(map(face, o["hand"]))))
    if o["phase"] == "blind_select":
        rows.append(("跳过能拿", tagged(o["skip_tags"][o["next_blind"] == "Big"])))
    rows += [("钱", f"{o['dollars']} 元"), ("牌型", level), ("牌组", f"{len(deck)} 张，" + " ".join(f"{s}{suits[k]}" for k, s in (("Spades", "♠"), ("Hearts", "♥"), ("Clubs", "♣"), ("Diamonds", "♦"))) + "，" + kinds)]
    return "<table class=\"scene\">" + "".join(f"<tr><th>{a}</th><td>{b}</td></tr>" for a, b in rows) + "</table>"


def worst_part():
    if load("think-worst") is None:
        return ""
    z, x = load("think-worst"), got.recheck()
    real = [i for i, v in enumerate(x) if v[2] > v[3]]
    show = sorted(real, key=lambda i: x[i][3] - x[i][2])
    pick, kinds = [], Counter()
    for i in show:  # 每类最多两个，凑六个。几个选项写出来一样的（只差哪张暗牌）没法当题目，跳过
        moves = ast.literal_eval(str(z["moves"][i]))
        if kinds[x[i][0]] < 2 and len(pick) < 6 and len({say(z["obs"][i], m) for m in moves}) == len(moves):
            pick.append(i), kinds.update([x[i][0]])
    tabs = got.tables("think-worst")
    out = []
    for n, i in enumerate(pick, 1):
        o, moves, t = z["obs"][i], ast.literal_eval(str(z["moves"][i])), tabs[i][2]
        best = x[i][4]
        letter = np.random.default_rng(i).permutation(len(moves))  # 打乱选项，免得一看就知道哪个是它选的
        name = {int(j): "甲乙丙"[p] for p, j in enumerate(letter)}
        choices = "".join(f"<li><b>{name[int(j)]}</b>&ensp;{say(o, moves[int(j)])}</li>" for j in letter)
        rows = [[name[int(j)], say(o, moves[int(j)]), pct(t[int(j)].mean(), 1), "它选的" if j == 0 else "更好的" if j == best else ""] for j in letter]
        out.append(f'<h4>第 {n} 题：{got.WHERE[x[i][0]]}</h4>{scene(o)}<ul class="ways">{choices}</ul>' + fold("看答案", f"<p>复查 96 遍，换成更好的那种，通关的机会多 {plain(x[i][2:4])} 个百分点。</p>" + table(["", "做法", "通关的机会", ""], rows, True)))
    first, again, total = np.mean([v[1] for v in x]), np.mean([v[2] for v in x]), len(load("think-n")["n"])
    return f"""
<h3>机器挑出来的几手，你来选选看</h3>
<p>前面抽的 {total:,} 个局面里，我挑出它看着亏得最多的 {len(x)} 个，换一批牌再各走 96 遍。<b>第一遍看着平均亏 {100 * first:.0f} 个百分点，复查只剩 {100 * again:.0f} 个。</b>这就是噪声的厉害：只挑看着最亏的，大半是碰巧。能确认的有 {len(real)} 个，多数亏 2 到 9 个百分点，只有一个亏得多。挑 {len(pick)} 个出成题，你先选，再点开答案。</p>
<p class="sub" style="margin:0">牌后面的字：玻是玻璃，钢是钢铁，倍是倍率，筹是加筹码的奖励牌，运是幸运，万是万能，金是黄金。</p>
{"".join(out)}
"""


def plan_part():
    boxes = [
        (0, 8, 194, 96, "1 对照规则", ["游戏允许、它却", "选不了的，补上"], "--s1"), (222, 8, 194, 96, "2 成批地试", ["商店单步试过了，", "接下来试套路"], "--s3"),
        (444, 8, 194, 96, "3 练", ["更好的先示范再练；", "三份各练半程，取平均"], "--s2"), (666, 8, 194, 96, "4 新开局考试", ["不比旧的差就留下，", "攒几轮再确认一次"], "--s7"),
    ]  # fmt: skip
    arrows = [((196, 56), (220, 56)), ((418, 56), (442, 56)), ((640, 56), (664, 56)), ((763, 106), (763, 136), (319, 136), (319, 108))]
    return f"""
<h3>下一轮我打算这样练（还没开始，等你点头）</h3>
{figure("一轮怎么转", "第 1 步只在改了规则或选项以后重做，第 2 到第 4 步一直转。", diagram(boxes, arrows, [(430, 156, "用新网络，再试一批")], 164, "四步循环"))}
<p>这里原来有一张时间表，还有一条“一圈涨不到 2 个百分点就停”的规矩。外部审计以后都换了，新的在{LATER("plan")}。</p>
<ul>
<li><b>第 2 步试哪些套路，我先列了几种，你看还缺什么：</b>
<ul>
<li>先贴再抄：正义、战车、皇后，接死神或者幻灵包里的神秘生物（一次复制两张）</li>
<li>叠在同一张牌上：力量改点数、贴强化、贴蜡封，一张接一张</li>
<li>攒两张一起用：两张死神抄同一张，两张倒吊人一起删</li>
<li>符印开头，再一路用塔罗牌换花色</li>
<li>跳盲拿双倍标签，再接投资、经济、Boss 标签</li>
</ul></li>
<li><b>最大的风险在价值头。</b>成批地试只走到这个底注结束，后面靠它估。它看低蓝封、钢铁和手里拿着的牌，所以挑出来的几样，都要打到底再确认一次。</li>
</ul>
"""


# ---------------------------------------------------------------- 你的四个回答


def reply_part():
    x = got.placed()
    glass = x["c_justice"]
    return f"""
<h2 id="reply">对上你的四个回答</h2>
<ul>
<li><b>强化贴在能打出最大分的那一手。</b>它也是这样做的。正义用上以后，{pct(glass[1])} 的时候接着就出牌，这时强化的牌有 {pct(glass[2])} 就在这一手里，{pct(glass[3])} 的手当场过关。没有马上出牌的，几乎不会把它弃掉，只有 {pct(glass[4])}。{early_says()}</li>
<li><b>缺钱、不缺发展时，跳盲攒钱。</b>它也学到了。碰上投资标签（打过 Boss 给 25 元），手里不到 10 元时跳 91%，10 到 24 元跳 38%，25 元以上跳 25%。</li>
<li><b>删牌按曲线来。</b>同意。上次的曲线是每个底注 384 个局面量的，误差 3 到 5 个百分点，大的趋势可信，相邻两个底注的高低不用当真。</li>
<li><b>同花先靠幻灵牌改一手，改起来以后用塔罗牌。</b>这里它和你相反：符印（手牌全变成同一种花色），花色还很平均时它拿 33%，已经改到四成以上时拿 56%（后一种只有 25 次，不太准）。改成哪种花色是随机的，改起来以后再用，有可能把主花色冲掉，这一点你更有道理。不过花色还平均、它没拿的 183 个局面，硬拿一次，通关的机会少 4.5 ±1.5 个百分点：它拿完不一定接着改，光有第一步是亏的。“先符印、再一路用塔罗牌改”是一整套，要当套路来试。</li>
</ul>
"""


def early_says():
    x = got.waited()
    return f"钢铁早点贴，它也一样：战车拿到以后平均隔 {x['c_chariot'][1]:.1f} 个盲注就用，正义隔 {x['c_justice'][1]:.1f} 个，力量留得最久，隔 {x['c_strength'][1]:.1f} 个。"


def how_part():
    return f"""
<h2 id="how">数字怎么来的</h2>
<ul>
<li><b>没有训练。</b>“拆包时用手里的牌”那一节，是把选项打开，拿同一个网络把同样的 {got.N:,} 个开局重打一遍，再从 1,700 个拆着包的真实局面接着打；关着选项重打 1,024 个开局，97.8% 的局每一步都和存档一样，剩下的 23 局，第一次分开都是在两张一模一样的牌里选了另一张；通关 29.0%，存档 29.1%。数习惯的，是把三次训练取平均的网络存好的 {got.N:,} 局逐步重放。比打法的，是从真实牌局的半路接着打，同一个局面两种打法用同样的牌。</li>
<li><b>误差。</b>“±”是 95% 误差，只含牌局的运气；方括号是 95% 区间，取“三批开局之间的差别”和“牌局的运气”里宽的那个。推算五份、七份的区间，是把开局反复重抽算出来的。</li>
<li><b>开局。</b>几份取平均的那些组，打的都是第 10 份报告用过的 {got.N:,} 个开局，只拿来互相比，不当成新成绩。封存的那批没有动。</li>
<li><b>改正过一个错。</b>“先不打玻璃”第一次读出来，第 6 到 8 底注多通关 6.5 个百分点。好得不像真的，一查，是程序把“这一手就打赢整局”的记成了没过。改正后重算，只有 1.0。以前的报告不受影响。</li>
<li><b>论文</b>里的数字都核对过原文。</li>
</ul>
"""


# ---------------------------------------------------------------- 给第一次看这个项目的人


def audit_part():
    words = [
        ["底注", "游戏分 8 关，叫第 1 到第 8 底注。每个底注依次打小盲、大盲、Boss 三场，叫盲注；打过第 8 底注的 Boss 就算通关"],
        ["Boss", "带特殊规则的一场，比如燧石把牌型的基础分砍半、水不给弃牌。每个底注开头就知道是哪一个"],
        ["塔罗牌、星球牌、幻灵牌", "一次性的牌，叫消耗牌，手里默认最多留 2 张。塔罗牌改手牌（正义贴玻璃、战车贴钢铁、死神把一张变成另一张的样子），星球牌升牌型，幻灵牌效果大、风险也大"],
        ["包", "商店里卖的补充包。塔罗包拆开时会发 8 张牌，供你当场选目标"],
        ["通关率", "从头打到底，赢下来的局占几成。这里都在同一批开局上算，新旧打法两两配对相减"],
        ["价值头", "网络里专门估“走到这一步，最后能打过哪几个底注”的部分。训练靠它判断每一步是好是坏，拆包时也用它替塔罗牌挑目标"],
        ["取平均、投票", "同样的训练独立做三次，得到三个网络。取平均是把三份参数平均成一个网络；投票是每一步问三个，听加起来最高的"],
        ["±", "95% 误差，只算牌局的运气"],
    ]
    rate = got.opened() or {}
    return f"""
<h2 id="audit">给第一次看这个项目的人</h2>
<p><b>在做什么：</b>训练一个程序，打《小丑牌》里不许用小丑的挑战，目标是打过第 8 底注。现在最好的单个网络，在开发用的 {got.N:,} 个开局上通关 {pct(rate["old"].mean(), 1) if rate else "27.8%"}；三个网络投票 30.0%。没有用真正封存的那批开局考过。</p>
{table(["词", "意思"], words, True)}
<h3>数从哪来</h3>
<ul>
<li><b>牌局都在自己写的模拟器里打。</b>规则和原版游戏逐步对照过，剩下的几处有意不同，都是极少碰到的情况，写在 docs/DIVERGENCES.md。</li>
<li><b>比打法，都用同样的牌。</b>同一个局面，两种打法用同一批种子接着打，差值是两两配对算的，所以比两个独立样本准得多。</li>
<li><b>开局分几批用。</b>训练、开发、每一次确认，各用各的，互不重叠，分法在 training/splits.py。封存的 65,536 个开局（TEST）还没有打过。</li>
<li><b>这份报告没有训练。</b>新的测试都是拿已有的网络，重打同样的开局，或者从真实牌局的半路接着打；Boss 加权那一节只重算了存好的牌局。</li>
</ul>
<h3>东西在哪</h3>
<ul>
<li><b>代码</b>在仓库的 exp/ante-one 分支：engine/ 是模拟器，training/ 是训练和统计，tests/training/ 是测试。<b>这几天的改动还没有提交</b>，在本机的工作目录里，包括新加的拆包选项（training/shopnet.py、training/tarot.py、training/crew.py）和它的测试（tests/training/test_handy.py）。</li>
<li><b>记录</b>在 docs/TRAINING_LOG.md，从头到尾每个实验、每个卡住的地方都有，包括做错的。README 还停在模拟器阶段，训练的事看这份。</li>
<li><b>这份报告的数</b>由 training/studies/nextstep.py 算，python -m training.studies.nextstep 会全部打印一遍；python -m training.reporting.report_next 重写这个网页。存好的牌局在 data/training/answers/，生成它们的脚本备份在 data/training/lab1228/ask/，都只在本机。</li>
</ul>
<h3>最可能错的地方，请先查这几处</h3>
<ul>
<li><b>这 {got.N:,} 个开局用得太多了。</b>第 10 份报告拿它们做确认，之后挑份数、挑打法又反复拿它们来比，所以这些通关率多半偏高。要一个干净的数，只能用封存的那批考一次，还没有做。</li>
<li><b>误差只算了牌局的运气。</b>同样的训练再做一次，练出来的网络也会不一样，这部分没有算进“±”。凡是只有一个网络的数，都只能说是这个网络的，不能说是这种训练方法的。</li>
<li><b>“值多少”都是跟着现在这个网络算的。</b>接着打的后半局是它在打，换一个会用这一步的网络，值可能更大。</li>
<li><b>挑目标靠价值头，它会看走眼。</b>已知它低估拿在手里的牌、钢铁和蓝色蜡封。</li>
<li><b>Boss 占多少奖惩，是近似算的。</b>按“过关率 p 的一场，奖惩的大小是 p(1−p)”来估，假设价值头每次都估得准，训练里的随机性也没算。</li>
</ul>
"""


PARTS = (
    ("copy", "先贴玻璃，再用死神抄：它会不会", copy_part), ("handy", "拆包时用手里的牌：它会不会用，学不学得会", handy_part), ("boss", "按过关率的倒数给 Boss 加权，要不要", boss_part), ("glass", "玻璃牌：该打还是该攒", glass_part), ("grid", "三个流派、三个策略，是两个方向", school_part), ("more", "五个、七个策略，或者加大样本，值不值", count_part),
    ("next", "低垂的果子摘完了，接下来怎么迭代", next_part), ("reply", "对上你的四个回答", reply_part), ("how", "数字怎么来的", how_part), ("audit", "给第一次看这个项目的人", audit_part),
)  # fmt: skip


def verdict():
    if any(load(k) is None for k in ("next-combo", "think-hoard", "think-regret")):
        return ""
    go = lambda k, zh: f'<a href="#{k}">{zh}</a>'
    rate, gaps = got.rounds()
    justice, hoard = got.duel("next-combo", 0, 1, lambda w: w[:, 2] == 0), got.duel("think-hoard", 0, 1)
    far, vote = got.more(["一份", "两份平均", "三份平均"])[2], got.more(["一份", "两份投票", "三份投票"])[2]
    return f"""
{table(["你问的", "简短回答"], VERDICT(go, rate, justice, hoard, far, vote), True)}
"""


def VERDICT(go, rate, justice, hoard, far, vote):
    return [
        [go("copy", "先贴玻璃，再用死神抄"), f"它那时做不到，是我漏给了这个选项；包里能拿两张时它会。硬做一整套，手里是正义的，每次最后通关多 {plain(justice['通关'][2:])} 个百分点，好处在先贴那一步"],
        [go("handy", "加上“拆包时用手里的牌”，它学不学得会"), HANDY_SHORT()],
        [go("boss", "按过关率的倒数，给 Boss 的奖励或抽样加权"), "奖励不要动：会教它不去重抽最难的 Boss，那正好是它现在亏得最多的错。抽样上次已经偏向难的 Boss，还更狠，大多没练出来。要多练，就按“还能学到多少”来抽"],
        [go("glass", "玻璃该不该攒"), HOARD_SHORT(hoard)],
        [go("grid", "三个流派怎么融合，和三个策略是一个维度吗"), f"不是。三个流派，每个练三次，一共 9 个网络。同一流派的三次取平均，抵消运气；不同流派是每一步听估得最高的那个，混在一起平均反而掉到 {pct(rate['九份平均'], 1)}"],
        [go("more", "改成 5 个、7 个策略，或者加大样本"), "5 个大约多 1 个百分点，7 个多 1 到 2 个；每次多练一倍，看不出好处。同样的时间，多转一轮更值"],
        [go("next", "果子摘完了，怎么迭代"), "单独一步已经抠不动了，值钱的是漏掉的选项和几步连着的套路。以后让机器自己找漏掉的选项、成批地试套路，每一轮小步走、考过不比旧的差才换。加大网络、让它疯狂学，排在后面"],
        [go("help", "你还能帮什么"), "说套路，说清什么情形下该做。今天这一手就是这么来的"],
        ["报告的次序", '已经按写的先后编号，都在一个文件夹里，从 <a href="00-目录.html">目录</a> 看起'],
    ]  # fmt: skip


def HANDY_SHORT():
    miss, x = got.handy_miss(), got.opened()
    if miss is None or x is None:
        return ""
    return f"没练过就会用，每局 {x['use'].mean():.1f} 次，也会先贴再抄，整局通关率没变。但手里有正义、包里有死神时，它有 {pct(1 - miss[1])} 不会先贴，因为估价只看一步，见{LATER("paste")}"


def HOARD_SHORT(a):
    part = got.saving()[3]
    return f"它已经在攒：稳过关的手里，能少用玻璃却没少用的只有 {pct(part, 1)}。再硬攒一次，最后通关多 {plain(a['通关'][2:])} 个百分点，看不出好处"


def body():
    made = [(k, zh, part()) for k, zh, part in PARTS]
    toc = '<ol class="toc">' + "".join(f'<li><a href="#{k}">{zh}</a></li>' for k, zh, html in made if html) + "</ol>"
    return LOOK + verdict() + toc + "".join(html for *_, html in made)


def main():
    print("写好", reports.save("next", page(TITLE, f"<h1>{TITLE}</h1>\n{body()}")))


if __name__ == "__main__":
    main()
