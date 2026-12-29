"""教一个网络、分流派练、Boss 专项练习，这一阶段的统计报告，一个网页文件：python -m training.reporting.report_schools

只读存好的结果，约半分钟写出 data/training/reports/ 里的第 10 份。要先跑完：

    data/training/lab1228 里的小测试                                  # 训练之前的分析，见文件里各自的开头
    python -m training.studies.confirm_teach first                           # 三个策略的投票和两个学生，打同一批没用过的开局
    python -m training.studies.confirm_schools play | exam | bosses …        # 流派、合起来的策略，没用过的开局、考场、换 Boss
"""

import json
import re

import numpy as np
from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS

from ..ante_two import DATA
from ..studies import confirm_schools as test
from ..studies import confirm_teach as teach
from ..studies.confirm import interval
from ..studies.confirm_full import cleared
from ..studies.journey import ANTES
from ..studies.study import BOSS, boss_name
from . import reports
from .charts import bars, columns, diagram, dots, figure, fold, legend, lines, page, stack, table, tiles

TITLE = "三个流派分开练，再合起来"
LAB, SEEDS = DATA / "lab1228" / "out", (111, 112, 113)
LV = ("Straight", "Flush", "Full House", "Four of a Kind", "Three of a Kind", "Two Pair", "Pair", "High Card")
COLS = [
    "game", "ante", "slot", "boss", "target", "total", "won", "best", "plays", "discards", "thrown", "big", "kinds", "hands", "discs", "size0", "peak", "over8", "ones", "capped",
    "cash", "tarots", "planets", "slots", "main", "deck", "suit", "suit2", "mid", "ends", "rank", "stacked", "kept", "made", "nblue", "first",
    *["lv " + h for h in LV], *ENHANCEMENTS, *EDITIONS, *SEALS,
]  # fmt: skip
C = {k: i for i, k in enumerate(COLS)}
NAMED = ("bl_flint", "bl_wall", "bl_eye", "bl_water", "bl_needle", "bl_hook", "bl_fish")  # 大佬点名的七个
EASY = ("bl_ox", "bl_tooth")  # 只扣钱，不碍着打牌
SAME = ("Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five")  # 靠同一个点数的牌型
minus = lambda s: re.sub(r"-(0\.0+)(?!\d)", r"\1", s).replace("-", "−")  # −0.0 写成 0.0
pct = lambda v, k=0: f"{100 * v:.{k}f}%"


def rows(group):
    """rows.py 存的逐个盲注的表，三次训练各一张。group：plain、steep 是单个策略的两个版本，vmix 是投票。"""
    return [np.load(LAB / f"rows-{group}-{s}.npz")["x"] for s in SEEDS]


def won_at(x):
    """这一场打没打赢 Boss，只取 Boss 盲。"""
    return x[x[:, C["slot"]] == 2]


def hardness(groups=("plain", "steep")):
    """每种 Boss：过关率、比同一个底注的别的 Boss 低多少、有几场。几次训练合在一起算。"""
    x = np.concatenate([won_at(r) for g in groups for r in rows(g)])
    names, out = list(BOSS), {}
    boss, ante, won = x[:, C["boss"]].astype(int), x[:, C["ante"]], x[:, C["won"]]
    for b in np.unique(boss):
        mine, gap = boss == b, []
        for a in np.unique(ante[mine]):
            here = mine & (ante == a)
            rest = ~mine & (ante == a)
            if rest.sum() > 50:
                gap.append((here.sum(), won[here].mean() - won[rest].mean()))
        n, d = np.array(gap).T
        out[names[b]] = (won[mine].mean(), (n * d).sum() / n.sum(), int(mine.sum()))
    return out


def lost():
    """每种 Boss 让通关率少了几个百分点：要是它和只扣钱的公牛、牙齿一样容易，多过的局照现在的水平接着打，会多通关几局。
    第 1、2 底注还没有公牛和牙齿，拿灵媒和只废一种花色的四种比；第 8 底注只有两种，靛紫之杯和蔚蓝之铃比。返回 (通关率, {Boss: 少几个百分点})。"""
    easy = lambda a: ("bl_final_bell",) if a == 8 else EASY if a >= 3 else ("bl_psychic", "bl_club", "bl_goad", "bl_head", "bl_window")
    names, out, win = np.array(list(BOSS)), {b: [] for b in BOSS}, []
    for g in ("plain", "steep"):
        for s in SEEDS:
            f = np.load(LAB / f"rows-{g}-{s}.npz")
            x, games = won_at(f["x"]), int(f["games"])
            boss, ante, won = names[x[:, C["boss"]].astype(int)], x[:, C["ante"]], x[:, C["won"]]
            wins, cost = ((ante == 8) & (won == 1)).sum(), dict.fromkeys(BOSS, 0.0)
            for a in ANTES:
                here = ante == a
                best, later = won[here & np.isin(boss, easy(a))].mean(), wins / (here & (won == 1)).sum()
                for b in np.unique(boss[here]):
                    mine = here & (boss == b)
                    cost[b] += mine.sum() / games * (best - won[mine].mean()) * later
            win.append(wins / games)
            for b, v in cost.items():
                out[b].append(v)
    return np.mean(win), {b: np.mean(v) for b, v in out.items()}


def swapped():
    """同样的家底换上不同的 Boss：每种 Boss 比公牛、牙齿的平均少过多少，三次训练各一个数。"""
    out = {}
    for s in SEEDS:
        x = np.load(LAB / f"swap-{s}.npz")
        kinds, rate = x["kinds"].tolist(), x["won"].mean((0, 2))
        base = np.mean([rate[kinds.index(b)] for b in EASY])
        for b, r in zip(kinds, rate):
            if b != "own" and b not in EASY:
                out.setdefault(b, []).append(r - base)
    return out


def searched():
    """Boss 门口开打，每一步把几种打法往后试打几遍再选：{Boss: (它自己, 往后看, 差, 差的 95% 误差, 几场)}。"""
    x = [np.load(LAB / f"look-{s}.npz") for s in SEEDS]
    boss, own, got = (np.concatenate([v[k] for v in x]) for k in ("boss", "base", "passed"))
    out = {}
    for b in dict.fromkeys(boss.tolist()):
        m = boss == b
        d = got[m].astype(float) - own[m]
        out[b] = own[m].mean(), got[m].mean(), d.mean(), 1.96 * d.std(ddof=1) / m.sum() ** 0.5, int(m.sum())
    return out


def stocked():
    """进 Boss 门时手里有 0、1、2 张以上塔罗牌的局，各过多少。单个策略两个版本合在一起，从第 3 底注起。"""
    x = np.concatenate([won_at(r) for g in ("plain", "steep") for r in rows(g)])
    x = x[x[:, C["ante"]] >= 3]
    names, held = np.array(list(BOSS))[x[:, C["boss"]].astype(int)], np.minimum(x[:, C["tarots"]], 2)
    return {b: [(x[(names == b) & (held == k), C["won"]].mean(), int(((names == b) & (held == k)).sum())) for k in range(3)] for b in np.unique(names)}


def by_school():
    """第 4 到第 7 底注的 Boss 战，主力是顺子的和主力是同花的各过多少：{Boss 或 "没有限制": {牌型: (过关率, 场数, 平均等级)}}。"""
    x = np.concatenate([won_at(r) for g in ("plain", "steep") for r in rows(g)])
    x = x[(x[:, C["ante"]] >= 4) & (x[:, C["ante"]] <= 7)]
    names, main = np.array(list(BOSS))[x[:, C["boss"]].astype(int)], x[:, C["main"]].astype(int)
    out = {}
    for b in (*NAMED, "没有限制"):
        on = np.isin(names, EASY) if b == "没有限制" else names == b
        out[b] = {h: (x[m, C["won"]].mean(), int(m.sum()), x[m, C["lv " + h]].mean()) for h in ("Straight", "Flush") for m in [on & (main == HANDS.index(h))]}
    return out


def stacked():
    """第 5 底注、主力 10 级、投入 7 张塔罗牌的开局：{强牌: {牌型: 三次训练各自的通关率}}。"""
    f = [np.load(LAB / f"super-{s}.npz") for s in SEEDS]
    return {card: {way: np.array([(x[f"{card}-{way}-网络"] == 24).mean() for x in f]) for way in ("顺子", "葫芦", "四条")} for card in ("玻璃", "玻璃+红封", "玻璃+多彩+红封")}


def serpent():
    """巨蟒，同一批局面：{打法: 三次训练各自的过关率}。"""
    small, big = ([np.load(LAB / f"serpent-{w}-{s}.npz") for s in SEEDS] for w in (12, 16))
    return {"现在的打法": np.array([x["own"].mean() for x in small]), "每次只弃 1 张": np.array([x["one"].mean() for x in small]), "每次只弃 1 张，手牌放宽到 16 张": np.array([x["one"].mean() for x in big])}


def seals():
    """开局白送几张蓝封：{张数: [(通关率, 每个过了的盲注留住几张)]}，每次训练一项，测过几次算几次。"""
    f = [np.load(LAB / f"blue-{s}.npz") for s in SEEDS if (LAB / f"blue-{s}.npz").exists()]
    return {n: [((x[f"{n}-自己"] == 24).mean(), x[f"{n}-自己-kept"].sum() / x[f"{n}-自己"].sum()) for x in f] for n in (0, 2, 4)}


def hanged():
    """货架上有倒吊人，买和不买各打到底：{阶段: [(平均多过几个底注, 多通关几个百分点)]}，每次训练一项；还有它自己买的比例。"""
    out, buys = {k: [] for k in ("第 1 到 3 底注", "第 4、5 底注", "第 6 到 8 底注")}, []
    for s in SEEDS:
        x = np.load(LAB / f"hanged-{s}.npz")
        far, win = ((f(x["stage"][:, 0]) - f(x["stage"][:, 1])).mean(1) for f in (lambda v: (v // 3).astype(float), lambda v: (v == 24).astype(float)))
        for k, name in enumerate(out):
            out[name].append((far[x["part"] == k].mean(), win[x["part"] == k].mean()))
        buys.append((x["p"] > 0.5).mean())
    return out, np.mean(buys)


def judged():
    """每个底注开头，价值头说的通关机会和实际通关的比例：[(底注, 说的, 实际, 排得准不准 AUC)]。"""
    x = np.concatenate([np.load(LAB / f"value-{s}.npz")["x"] for s in SEEDS])
    out = []
    for a in ANTES:
        y = x[x[:, 1] == a]
        said, won = y[:, 3 + 7], y[:, 2] == 24
        rank = said.argsort().argsort() + 1
        n1, n0 = won.sum(), (~won).sum()
        out.append((a, said.mean(), won.mean(), (rank[won].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)))
    return out


def opening(x, ante=None):
    """每局在每个底注（或者指定的那个底注）打的第一个盲注，一局一行。跳过小盲注的局，第一个是大盲注或 Boss。"""
    x = x if ante is None else x[x[:, C["ante"]] == ante]
    x = x[np.lexsort((x[:, C["slot"]], x[:, C["ante"]], x[:, C["game"]]))]
    return x[np.unique(x[:, [C["game"], C["ante"]]], axis=0, return_index=True)[1]]


def growth():
    """第几底注开头：主力牌型几级、第二高几级、蓝封几张、牌组几张；单个策略。"""
    x = np.concatenate([opening(r) for g in ("plain", "steep") for r in rows(g)])
    lv = np.sort(x[:, [C["lv " + h] for h in LV]], 1)
    return [(a, lv[m, -1].mean(), lv[m, -2].mean(), x[m, C["nblue"]].mean(), (x[m, C["nblue"]] == 0).mean(), x[m, C["deck"]].mean()) for a in ANTES for m in [x[:, C["ante"]] == a]]


# ---------------------------------------------------------------- 训练之前的分析，写成网页


span = lambda v, unit=" 个百分点": minus("{:+.1f}{} [{:+.1f}, {:+.1f}]".format(100 * interval(v)[0], unit, *(100 * k for k in interval(v)[1:])))
near = lambda m, e: minus(f"{100 * m:+.0f} ±{100 * e:.0f}")


def boss_part():
    """Boss 难在哪：少通关多少、换 Boss、往后看、备牌。"""
    h, (win, cost), s, l, t = hardness(), lost(), swapped(), searched(), stocked()
    some = sorted(cost, key=lambda b: -cost[b])[:13]
    color = lambda b: "--s1" if b in NAMED else "--s0"
    chart = bars(
        [(boss_name(b), 100 * cost[b], color(b), [(f"{100 * cost[b]:.2f} 个百分点", "少通关"), (pct(h[b][0], 1), f"过关率，{h[b][2]:,} 场"), (minus(f"{100 * h[b][1]:+.1f}"), "比同一个底注的别的 Boss")]) for b in some],
        3, lambda v: f"{v:.1f}" if v else "0", "每种 Boss 让通关率少几个百分点", left=100, tick=(0, 1, 2, 3))  # fmt: skip
    cells = lambda b: [boss_name(b), BOSS[b], pct(h[b][0], 1), minus(f"{100 * h[b][1]:+.1f}"), f"{100 * cost[b]:.1f}", span(s[b], "") if b in s else "", near(*l[b][2:4]) if b in l else "", " / ".join(pct(p) for p, _ in t[b])]
    data = table(["Boss", "规则", "过关率", "比同底注的别的 Boss", "少通关几个百分点", "同样的家底，比公牛、牙齿少过", "往后看几步能多过", "进门时有 0 / 1 / 2 张塔罗牌，各过"], [cells(b) for b in some])
    named = sum(cost[b] for b in NAMED)
    looked = [b for b in l if b != "bl_tooth"]
    both = columns([boss_name(b) for b in looked], [("它自己打", [l[b][0] for b in looked], "--s0"), ("每一步先往后试打几遍再选", [l[b][1] for b in looked], "--s1")], 1, (0, 0.25, 0.5, 0.75, 1), pct, "从 Boss 门口开打的过关率")
    room = "、".join(f"{boss_name(b)}多过 {100 * l[b][2]:.0f} 个（±{100 * l[b][3]:.0f}）" for b in sorted(looked, key=lambda b: -l[b][2]) if l[b][2] > l[b][3])
    return f"""
<h2 id="boss">Boss 难在哪：缺准备，还是缺手法</h2>
<p>先算每种 Boss 值多少：要是它和只扣钱的公牛、牙齿一样容易，通关率能高几个百分点。单个策略现在通关 {pct(win, 1)}，全部 Boss 加起来占 {100 * sum(cost.values()):.0f} 个百分点。</p>
{figure("每种 Boss 让通关率少了几个百分点", f"单个策略，{h['bl_flint'][2]:,} 场燧石、{h['bl_final_vessel'][2]:,} 场靛紫之杯。没画的几种都不到 0.2。", chart, data, legend([("大佬点名的", "--s1"), ("没点名的", "--s0")]))}
<ul>
<li>大佬点名的七个合计 {100 * named:.1f} 个百分点。燧石、水、围墙、眼睛确实排在最前面；针、钩子、鱼每种只占 0.4 到 0.5，和嘴巴、镣铐差不多。</li>
<li><b>他没提到的靛紫之杯花的最多</b>，{100 * cost["bl_final_vessel"]:.1f} 个百分点。它是第 8 底注的 Boss，目标分是别的 Boss 的 3 倍，两局里就碰上一局。它考的是总的牌力，没有手法可言。</li>
<li><b>提前囤塔罗牌有用。</b>进门时手里有两张以上塔罗牌的局，燧石过 {pct(t["bl_flint"][2][0])}，一张都没有的只过 {pct(t["bl_flint"][0][0])}；针是 {pct(t["bl_needle"][2][0])} 对 {pct(t["bl_needle"][0][0])}。这里面有一部分是因为有余钱囤牌的局本来就更强，所以不能全算成囤牌的功劳。</li>
</ul>
<h3>手法还能提高多少</h3>
<p>从 Boss 门口开打，每一步把它自己最想做的 6 种打法各往后试打 12 遍，挑过关最多的那种。多过的部分就是手法的余地，家底一点没变。</p>
{figure("同样的局面，往后看几步能多过多少", f"每种 Boss {l['bl_flint'][4]} 场，三次训练各三分之一。", both, table(["Boss", "它自己打", "往后看", "差（95% 误差）"], [[boss_name(b), pct(l[b][0], 1), pct(l[b][1], 1), near(*l[b][2:4])] for b in l]), legend([("它自己打", "--s0"), ("往后试打几遍再选", "--s1")]))}
<p>{room}。别的 Boss 看不出差别。所以你们说“眼睛、水、钩子、鱼的手法没学到”，数据支持眼睛，也支持巨蟒和燧石；钩子和鱼没有看到余地，它们输在牌力上。专项练习就按这个分配场次。</p>
"""


def serpent_part():
    x = serpent()
    rows_ = [(k, v.mean(), "--s1" if i else "--s0", [(pct(v.mean(), 1), "三次训练的平均"), ("、".join(pct(k, 1) for k in v), "每次训练")]) for i, (k, v) in enumerate(x.items())]
    now, one, more = x.values()
    return f"""
<h3>巨蟒应该是最容易的</h3>
<p>巨蟒每次出牌或弃牌后固定补 3 张，所以一次只弃 1 张，手牌就多 2 张。策略没学会这一手，平时一次弃三四张。原来还有一条我写的限制：手牌最多 12 张，会超过的选法不让选。</p>
{figure("巨蟒的过关率", "第 5 到第 7 底注，同一批局面，每次训练约 500 个。", bars(rows_, 1, pct, "巨蟒的过关率", left=250, tick=(0, 0.25, 0.5, 0.75, 1)))}
<p>只改弃法，多过 {span(one - now)}；再把上限放到 16 张，又多过 {span(more - one)}。只放宽上限、不改弃法，没有变化。你说得对，规则不该限制打法，不过主要的损失在手法。这次训练已经把上限改成 16 张。</p>
"""


def school_part():
    f, x = by_school(), stacked()
    names = [*(b for b in NAMED), "没有限制"]
    zh = lambda b: "没有限制" if b == "没有限制" else boss_name(b)
    chart = columns([zh(b) for b in names], [("顺子", [f[b]["Straight"][0] for b in names], "--s7"), ("同花", [f[b]["Flush"][0] for b in names], "--s8")], 1, (0, 0.25, 0.5, 0.75, 1), pct, "两个流派打各种 Boss 的过关率")
    cards = columns(list(x), [(w, [v[w].mean() for v in x.values()], c) for w, c in (("顺子", "--s7"), ("葫芦", "--s3"), ("四条", "--s4"))], 0.4, (0, 0.1, 0.2, 0.3, 0.4), pct, "三种强牌配三种牌型的通关率")
    top = x["玻璃+多彩+红封"]
    return f"""
<h2 id="school">流派：同花为什么弱，葫芦和四条值不值得练</h2>
<p>大佬说同花的等级不够，遇到围墙和燧石就出问题。数据是这样的：</p>
{figure("同样的底注，两个流派打 Boss 的过关率", "第 4 到第 7 底注，单个策略。没有限制的是公牛和牙齿。", chart, table(["Boss", "顺子过", "场数", "平均几级", "同花过", "场数", "平均几级"], [[zh(b), *(v for h in ("Straight", "Flush") for v in (pct(f[b][h][0], 1), f"{f[b][h][1]:,}", f"{f[b][h][2]:.1f}"))] for b in names]), legend([("顺子", "--s7"), ("同花", "--s8")]))}
<p>等级差不多的时候，同花在燧石上少过 {100 * (f["bl_flint"]["Straight"][0] - f["bl_flint"]["Flush"][0]):.0f} 个百分点，围墙少过 {100 * (f["bl_wall"]["Straight"][0] - f["bl_wall"]["Flush"][0]):.0f} 个，没有限制的只少 {100 * (f["没有限制"]["Straight"][0] - f["没有限制"]["Flush"][0]):.0f} 个。原因在牌型本身：同花每升一级加 15 筹码、2 倍率，顺子加 30 筹码、3 倍率。算下来，12 级的顺子要 20 级的同花才追得上。</p>
<h3>有了超强的牌，葫芦和四条能不能打</h3>
<p>照大佬的说法造了一批开局：从第 5 底注开始，主力牌型 10 级，已经用掉 7 张塔罗牌。走顺子的，强牌留一张，其余加玻璃和钢铁；走葫芦、四条的，用死神把强牌抄成好几份。然后让现在的策略接着打，它从来没专门练过葫芦和四条。</p>
{figure("强牌叠得越满，葫芦和四条越接近顺子", "每组 768 局，通关率。", cards, table(["强牌", "顺子", "葫芦", "四条"], [[k, *(pct(v[w].mean(), 1) for w in ("顺子", "葫芦", "四条"))] for k, v in x.items()]), legend([("顺子", "--s7"), ("葫芦", "--s3"), ("四条", "--s4")]))}
<p>只有玻璃时，葫芦和四条几乎打不通；玻璃、多彩、红封都叠上，葫芦 {pct(top["葫芦"].mean())}、四条 {pct(top["四条"].mean())}，顺子 {pct(top["顺子"].mean())}。没练过就到这个水平，所以值得单独练。</p>
{star_part()}
"""


STAR_TITLE = "真实牌局里，超强的牌为什么少"


def star_part():
    """真实牌局里超强的牌有多少，漏在哪一步。stars.py 数的，starbranch.py 试的。"""
    f = LAB / "stars-main.json"
    if not f.exists():
        return ""
    x = json.loads(f.read_text())
    at, u = np.array(x["at"]), x["uses"]
    share = lambda k: [pct(at[a, k] / at[a, 0], 1) for a in ANTES[1:]]
    slot, pack = ({k: u[f"正义，{w}，{k}"] for k in ("牌组里有红封", "红封在手里", "放在红封上", "随便放会中")} for w in ("槽里", "包里"))
    both = {k: slot[k] + pack[k] for k in slot}
    return f"""
<h3>{STAR_TITLE}</h3>
<p>一张玻璃牌翻 2 倍，再有红封就触发两次，翻 4 倍。这种牌很少，但材料不缺：</p>
{table(["第几底注开头，占走到的局", *map(str, ANTES[1:])], [["牌组里有红封牌", *share(3)], ["牌组里有多彩牌", *share(4)], ["有一张打出去翻 4 倍以上的", *share(1)]])}
<ul>
<li><b>正义大多没放在红封牌上。</b>主力流派每局用 {u["正义"] / x["games"]:.1f} 张正义。用的时候牌组里已经有红封牌的，共 {both["牌组里有红封"]:,} 次，只有 {pct(both["放在红封上"] / both["牌组里有红封"])} 放在了红封牌上。包里开出来的只能当场用；存在槽里的 {slot["牌组里有红封"]:,} 次本来可以等红封牌来，{pct(1 - slot["红封在手里"] / slot["牌组里有红封"])} 没有等。红封牌就在手里的时候，也只有 {pct(both["放在红封上"] / both["红封在手里"])} 放对，随便放是 {pct(both["随便放会中"] / both["红封在手里"])}。</li>
<li><b>死神已经学会了。</b>手里有能翻倍的牌时，{pct(u["死神，抄的就是最强的"] / u["死神，手里有能翻倍的"])} 抄的就是最强的那张，随便抄是 {pct(u["死神，随便抄会中"] / u["死神，手里有能翻倍的"])}。所以大佬说的“死神复制超强的牌”，缺的不是复制，是先造出那张超强的牌。</li>
</ul>
{branch_part()}
"""


def branched():
    """正义改放红封牌，从那一步起两路打到底：(几个局面, 每路几遍, 照自己的通关率, 改放的通关率, 差的区间, 底注差的区间)。"""
    f = LAB / "starbranch.npz"
    if not f.exists():
        return None
    d = np.load(f)
    stage = [d[f"stage-{p}"] for p in test.PARTS]
    gap = lambda g: interval([(g(x[:, 1]) - g(x[:, 0])).mean() for x in stage], [(g(x[:, 1]) - g(x[:, 0])).mean(1).std(ddof=1) / len(x) ** 0.5 for x in stage])
    win, ante = gap(lambda v: (v == 24) * 100.0), gap(lambda v: v // 3 * 1.0)
    own, red = (np.mean([(x[:, i] == 24).mean() for x in stage]) for i in (0, 1))
    return sum(map(len, stage)), stage[0].shape[2], own, red, win, ante


def branch_part():
    x = branched()
    if not x:
        return ""
    n, reps, own, red, win, ante = x
    say = lambda v, k: minus(f"{v[0]:+.{k}f} [{v[1]:+.{k}f}, {v[2]:+.{k}f}]")
    end = "所以放错是真的亏。" if win[1] > 0 else "所以我一开始以为的这个漏洞，单独补上并不赚。我的理解是，后面接着打的是主力流派，它靠顺子，一张强牌帮不了多少；要赚，得再用死神抄几份、换同点数流来打。这一整条路还没有试过。"
    return f"""<p><b>放对值多少，直接试了。</b>手里有红封牌、它却把正义给了别的牌的 {n:,} 个局面，从那一步起分两路打到底，每路 {reps} 遍。照它自己的，通关 {pct(own, 1)}；改放红封牌，{pct(red, 1)}，差 {say(win, 1)} 个百分点，平均过的底注差 {say(ante, 2)}。{end}</p>"""


def source_part():
    """等级从哪里来，标准包漏了多少。blue_source.py、level_source.py 数的。"""
    f = [LAB / f"source-{k}.json" for k in ("level", "blue")]
    if not all(x.exists() for x in f):
        return ""
    level, blue = (json.loads(x.read_text()) for x in f)
    each = lambda d, k, a: d["count"].get(f"{k}|{a}", 0) / max(1, d["count"][f"局|{a}"])
    up = [("天体包", "主力 天体包"), ("货架上的星球牌", "主力 货架"), ("留在槽位里的星球牌（多半是蓝封给的）", "主力 槽位里的（蓝封或女祭司给的）"), ("标签等", "主力 别的（标签等）")]
    pack = lambda k: sum(blue["count"].get(f"{k}|{a}", 0) for a in ANTES)
    with_blue, share = pack("包里有蓝封") / pack("买了standard"), pack("买了standard") / pack("货架上的standard")
    return f"""
<h3>等级从哪里来</h3>
<p>把教出来的大网络打的 {level["games"]:,} 局重放一遍，数每个底注里主力牌型升了几级、是谁给的：</p>
{table(["第几底注", *map(str, ANTES)], [[zh, *(f"{each(level, k, a):.2f}" for a in ANTES)] for zh, k in up])}
<p>天文望远镜能让天体包必出主力牌型的星球牌，但只有 {pct(level["vouchers"]["v_telescope"][0])} 的局碰得到，碰到以后 {pct(level["vouchers"]["v_telescope"][1])} 会买。所以等级低，主要是星球牌的来源不够，能自己争取的是多拿蓝封。蓝封主要靠标准包：</p>
{table(["第几底注", *map(str, ANTES)], [["货架上有几个标准包", *(f"{each(blue, '货架上的standard', a):.2f}" for a in ANTES)], ["进店时买得起的", *(f"{each(blue, '标准包，进店时买得起', a):.2f}" for a in ANTES)], ["买了几个", *(f"{each(blue, '买了standard', a):.2f}" for a in ANTES)], ["里面有蓝封的", *(f"{each(blue, '包里有蓝封', a):.2f}" for a in ANTES)], ["拿了蓝封", *(f"{each(blue, '拿了蓝封', a):.2f}" for a in ANTES)]])}
<p>几乎都买得起，却只买了 {pct(share)}；拆开的每 {1 / with_blue:.0f} 个有一个带蓝封，见到基本都拿。所以漏掉的蓝封，大多在没买的标准包里。</p>
{rule_part()}
"""


def forced():
    """硬让它多开标准包，一句话。"""
    f = LAB / "packrule.npz"
    if not f.exists():
        return ""
    x = np.load(f)
    win = (x["stage"][x["names"].tolist().index("每个底注都开")] == 24) * 1.0 - (x["stage"][0] == 24)
    return f"但硬让它多开标准包去找，通关率 {minus(f'{100 * win.mean():+.1f} ±{196 * win.std(ddof=1) / len(win) ** 0.5:.1f}')} 个百分点，钱不够花。"


def rule_part():
    """离店前把没开的标准包开掉，比它自己打好不好。packrule.py 打的。"""
    f = LAB / "packrule.npz"
    if not f.exists():
        return ""
    x = np.load(f)
    stage, opened, names, n = x["stage"], x["opened"], x["names"].tolist(), x["stage"].shape[1]
    gap = lambda i, k: (lambda d: (d.mean(), 1.96 * d.std(ddof=1) / n**0.5))((stage[i] == 24) * 1.0 - (stage[0] == 24) if k == 0 else (stage[i] // 3 - stage[0] // 3) * 1.0)
    cells = lambda i: [f"{opened[i].mean():.1f}", pct((stage[i] == 24).mean(), 1), f"{(stage[i] // 3).mean():.2f}", *(("", "") if i == 0 else (minus(f"{100 * gap(i, 0)[0]:+.1f} ±{100 * gap(i, 0)[1]:.1f}"), minus(f"{gap(i, 1)[0]:+.2f} ±{gap(i, 1)[1]:.2f}")))]
    per = lambda i: minus(f"{100 * gap(i, 0)[0]:+.1f} ±{100 * gap(i, 0)[1]:.1f}")
    every, rich = names.index("每个底注都开"), names.index("每个底注都开，但要剩 25 元以上")
    return f"""
<h3>那就多买标准包，行不行</h3>
<p><b>按现在的打法，不行。</b>我让教出来的大网络离店之前把货架上的标准包都开掉，通关率 {per(every)} 个百分点。只在开完还能剩 25 元、利息一分不少的时候才开，差别是 {per(rich)}，不赚也不亏。所以多半输在钱上：标准包占了买星球牌和吃利息的钱。每条规则打同一批 {n:,} 个开局：</p>
{table(["规则", "每局开几个", "通关率", "平均过几个底注", "通关率比它自己", "底注比它自己"], [[k, *cells(i)] for i, k in enumerate(names)])}
<p>这只说明标准包在现在的打法手里不值更多。大佬说的价值，要等开出来的强牌被一层层加上去、再抄成几份；这条路它还没走过，见“{STAR_TITLE}”。</p>
"""


def seal_part():
    x, g = seals(), growth()
    n = len(x[0])
    line = [f"{k} 张" for k in x]
    return f"""
<h2 id="seal">牌型等级和蓝色蜡封</h2>
<p>大佬说得对，等级不高，而且来得晚。单个策略主力牌型的等级：</p>
{table(["第几底注开头", *(str(r[0]) for r in g)], [["主力牌型几级", *(f"{r[1]:.1f}" for r in g)], ["第二高的几级", *(f"{r[2]:.1f}" for r in g)], ["蓝封几张", *(f"{r[3]:.2f}" for r in g)], ["一张蓝封都没有的局", *(pct(r[4]) for r in g)], ["牌组几张", *(f"{r[5]:.1f}" for r in g)]])}
<p>你猜是“两张蓝封同时在手的样本不够，没学会用”。我直接在开局送它几张蓝封，看它会不会用：</p>
{table(["开局送", "通关率", "每个过了的盲注，最后留在手里几张"], [[a, "、".join(pct(p, 1) for p, _ in v), "、".join(f"{k:.2f}" for _, k in v)] for a, v in zip(line, x.values())])}
<p>{"三次训练都量了" if n == 3 else f"量了 {n} 次训练"}，每组 512 局。它会用：送得越多，留在手里的越多，通关率涨得也快。我还套过一条手写规则，过关前专门弃牌去找蓝封，没有比它自己打得更好。所以缺的不是用法，而是早点拿到：到第 8 底注还有 {pct(g[7][4])} 的局一张蓝封都没有。这次训练另外加了“牌组里已经有几张蓝封”的局面，让它知道蓝封值多少。</p>
{source_part()}
"""


def thin_part():
    out, buys = hanged()
    return f"""
<h2 id="thin">删牌</h2>
<p>牌组到最后还有 51 张，确实没有删小。但是单独一张倒吊人的好处，这次没量出来：货架上有倒吊人、买得起也放得下时，买和不买各打到底：</p>
{table(["什么时候", "多通关几个百分点", "平均多过几个底注"], [[k, span([w for _, w in v], ""), minus("{:+.2f} [{:+.2f}, {:+.2f}]".format(*interval([d for d, _ in v])))] for k, v in out.items()])}
<p>区间都含 0，它自己只有 {pct(buys, 1)} 会买。另一种算法是看第 7 底注的牌组：别的条件一样，少一张牌，通关率高 0.85 个百分点，一张倒吊人删两张，就是 1.7 个；升一级是 3.5 个。所以我的看法是：删牌有用，但一张一张删见效慢，一局里又只碰得到两三张倒吊人。大佬说的好处要成批删才看得出来。</p>
"""


def value_part():
    x = judged()
    chart = columns([f"第 {a} 底注" for a, *_ in x], [("价值头说的", [s for _, s, _, _ in x], "--s1"), ("实际通关", [w for _, _, w, _ in x], "--s0")], 0.8, (0, 0.2, 0.4, 0.6, 0.8), pct, "价值头说的通关机会和实际的通关率")
    return f"""
<h2 id="value">我怎么看价值头</h2>
<p>价值头回答的是：<b>从这个局面起，照现在的打法接着打，过第 1、2……8 底注的机会各有多大。</b>它有三个用处：</p>
<ol>
<li>训练时当基准。一步打得好不好，看打完以后估价涨了还是跌了，不用等到整局结束。</li>
<li>没打完的局，拿它的估价顶替结果。专项练习打完 Boss 就停，靠的也是它。</li>
<li>选塔罗牌的目标时往后看一步：把每种用法的结果都估一遍，挑最高的。这一步直接影响打法。</li>
</ol>
{figure("每个底注开头，价值头说的和实际的", "每次训练 1,800 局，三次合在一起。", chart, table(["", "价值头说的", "实际", "排得准不准（1 是全对，0.5 是乱猜）"], [[f"第 {a} 底注", pct(s, 1), pct(w, 1), f"{u:.2f}"] for a, s, w, u in x]), legend([("价值头说的", "--s1"), ("实际通关", "--s0")]))}
<ul>
<li><b>它总体偏低</b>，前几个底注低 7 到 9 个百分点。训练时出牌带着随机试探，打得比考试时差，它估的是那种打法。</li>
<li><b>它越到后面越准。</b>第 1 底注几乎分不出哪局会赢，第 4 底注以后分得比较清楚。牌局的运气大半在前面，这个改不了。</li>
<li><b>它只认识现在的打法，看不见潜力。</b>一副适合葫芦的牌，如果策略不会打葫芦，它就估得低；估得低，策略就更不会往那边走。所以光靠一起练，新流派出不来。这也是我同意你“先强行分开练，再合起来”的原因：每个流派有自己的价值头，各说各的机会，合起来时谁高听谁的。</li>
</ul>
"""


# ---------------------------------------------------------------- 第一步：三个策略教成一个


PAPERS = {
    "噪声有多大决定一批要多少": ("McCandlish 等，2018", "https://arxiv.org/abs/1812.06162"),
    "策略梯度估得很不准": ("Ilyas 等，2018", "https://arxiv.org/abs/1811.02553"),
    "强化学习里合算的网络偏小": ("Hilton 等，2023", "https://arxiv.org/abs/2301.13442"),
    "直接加参数往往没用": ("Obando-Ceron 等，2024", "https://arxiv.org/abs/2402.08609"),
    "几个策略投票更强": ("Wiering 和 van Hasselt，2008", "https://www.cs.utexas.edu/~shivaram/readings/b2hd-WieringVanHasselt2008.html"),
    "几个老师教成一个": ("Rusu 等，2015", "https://arxiv.org/abs/1511.06295"),
    "投票的好处可以教给一个网络": ("Allen-Zhu 和 Li，2020", "https://arxiv.org/abs/2012.09816"),
    "批次大小可以换成步子大小": ("Hilton 等，2021", "https://arxiv.org/abs/2110.00641"),
    "照估价最高的策略走": ("Barreto 等，2017", "https://arxiv.org/abs/1606.05312"),
    "拿往后看的选择当老师": ("Anthony 等，2017", "https://arxiv.org/abs/1705.08439"),
    "几份参数取平均": ("Wortsman 等，2022", "https://arxiv.org/abs/2203.05482"),
    "分头练再平均和一大批一样快": ("Stich，2018", "https://arxiv.org/abs/1805.09767"),
}
cite = lambda k: f'<a href="{PAPERS[k][1]}">{PAPERS[k][0]}</a>'


def noise():
    """两批各 400 局，算出来的改进方向有多像（1 是完全一样，0 是毫不相干）；要多少局才说得准一半。(出牌, 商店) 各一对数。"""
    x = [json.loads((LAB / f"noise-T8-T810{i}-s11{i}-steep-33.json").read_text()) for i in (1, 2, 3)]
    return {k: ([v[k]["same_direction_400"] for v in x], [v[k]["critical_games"] for v in x], [v[k]["same_direction_6400"] for v in x]) for k in ("play", "shop")}


def drifted():
    """同一个起点练了三遍，三次把网络推往的方向有多像，一句话。drift.py 算的。"""
    f = LAB / "drift.json"
    if not f.exists():
        return ""
    x = json.loads(f.read_text())
    net, shop = (np.mean(x[f"main {k}"]["cos"]) for k in ("net", "shop"))
    return f"练完再看也是一样：主力流派从同一个起点练了三遍，三次把网络推往的方向，两两只有 {net:.2f}（出牌）和 {shop:.2f}（商店）像，大半的路是噪声。"


def closeness():
    """两个学生练的时候离老师多远：{名字: [(第几次更新, 出牌的差距, 商店的差距)]}。"""
    out = {}
    for name in (teach.SMALL, teach.WIDE):
        f = DATA / teach.FIRST[name][0] / "metrics.jsonl"
        if f.exists():
            out[name] = [(r["update"], r["play"]["apart"], r["shop"]["apart"]) for r in map(json.loads, f.read_text().splitlines())]
    return out


def first_games(*names):
    """几个名目在同一批开局上的通关率：{名目: 三次训练各一个数}，还有每一对的差。只看它们都打过的那些局。"""
    x = {n: stages(n) for n in names}
    k = min(len(v) for some in x.values() for v in some)
    won = {n: [(v[:k] == 24) * 1.0 for v in some] for n, some in x.items()}
    gap = lambda a, b: interval([(u - v).mean() for u, v in zip(won[a], won[b])], [(u - v).std(ddof=1) / k**0.5 for u, v in zip(won[a], won[b])])
    return {n: [v.mean() for v in some] for n, some in won.items()}, gap, 3 * k


def blended():
    """取平均以后打法哪里变了：[(指标, 起点, 单个主力, 取平均, 投票, 取平均减起点)]。同一批开局，rows10.py 存的逐个盲注的表。"""
    names = ("base", "main", "main-mean", "vote")
    if not all((LAB / f"rows-c10-{n}-{p}.npz").exists() for n in names for p in test.PARTS):
        return []
    k = len(stages("vote")[0])
    x = {n: [(lambda v: v[v[:, C["game"]] < k])(np.load(LAB / f"rows-c10-{n}-{p}.npz")["x"]) for p in test.PARTS] for n in names}
    what = {
        "钢铁牌几张": lambda v: v[:, C["m_steel"]], "玻璃牌几张": lambda v: v[:, C["m_glass"]], "叠了两种以上强化的牌几张": lambda v: v[:, C["stacked"]], "蓝封几张": lambda v: v[:, C["nblue"]],
        "主力牌型几级": lambda v: v[:, [C["lv " + h] for h in LV]].max(1),
    }  # fmt: skip
    out = []
    for zh, g in what.items():
        v = {n: [g(opening(y, 5)) for y in some] for n, some in x.items()}
        luck = [(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** 0.5 for a, b in zip(v["main-mean"], v["base"])]
        out.append((zh, *(np.mean([y.mean() for y in v[n]]) for n in names), interval([a.mean() - b.mean() for a, b in zip(v["main-mean"], v["base"])], luck)))
    return out


def voted():
    """三次训练的主力流派投票、参数取平均，比单个强多少。这次最大的收获。"""
    if not (stages("vote") and stages("main-mean")):
        return ""
    won, gap, n = first_games("base", "main", "main-mean", "vote")
    say = lambda v: minus(f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]")
    note = {"base": "一个网络", "main": "三个网络，各打各的", "main-mean": "一个网络，参数是三个的平均", "vote": "三个网络，每步都要算三遍"}
    rows_ = [[NAMES[k][0], note[k], pct(np.mean(v), 1), "、".join(pct(p, 1) for p in v), "" if k == "base" else say(gap(k, "base"))] for k, v in won.items()]
    moved = blended()
    changed = f"""<p>平均以后，共同学到的打法也看得清了，主要是更会加强化。第 5 底注开头：</p>
{table(["", "起点", "单个主力", "取平均", "投票", "取平均减起点"], [[zh, *(f"{v:.2f}" for v in some), minus("{:+.2f} [{:+.2f}, {:+.2f}]".format(*d))] for zh, *some, d in moved])}""" if moved else ""
    return f"""
<h3 id="blend">分头练完，再合成一个</h3>
<p><b>这是这次最大的收获。</b>主力流派练了三次，单个看几乎没涨；把三份参数直接取平均，还是一个网络，不多花一局训练，通关率从起点的 {pct(np.mean(won["base"]), 1)} 到 {pct(np.mean(won["main-mean"]), 1)}；三个一起投票，{pct(np.mean(won["vote"]), 1)}。同一批 {n:,} 个开局：</p>
{table(["", "怎么用", "通关率", "三批开局各自的", "比起点多几个百分点"], rows_)}
<p>原因就是上面说的噪声。每次训练走的路大半是噪声，方向各不相同；真正学到的那一小份，三次大致一样。取平均，噪声互相抵消，学到的留了下来。图像识别里也这么做（{cite("几份参数取平均")}）。</p>
<p>所以“一批加大”和“分头练再取平均”其实是一件事，都是让噪声互相抵消。在简单的问题上，有人证明过两种办法一样快（{cite("分头练再平均和一大批一样快")}）。分头练的好处是，还能看出一次训练和另一次差多少。</p>
{changed}
"""


def teach_part():
    have = [n for n in (teach.TEACHER, teach.SMALL, teach.WIDE, teach.FROM) if teach.path("first", n).exists()]
    if teach.SMALL not in have:
        return ""
    got = {n: cleared(teach.load("first", n)) for n in have}
    color = {teach.TEACHER: "--s7", teach.SMALL: "--s1", teach.WIDE: "--s2", teach.FROM: "--s0"}
    chart = bars([(n, got[n][-2], color[n], [(pct(got[n][-2], 1), "通关率"), (f"{got[n][-1]:.2f}", "平均过几个底注")]) for n in have], 0.3, lambda v: pct(v) if round(v * 100, 6) % 10 == 0 else pct(v, 1), "通关率", left=170, tick=(0, 0.1, 0.2, 0.3))
    gap = lambda a, b: teach.paired(teach.load("first", a), teach.load("first", b))
    say = lambda a, b: "通关率 {} ±{:.1f} 个百分点，平均过的底注 {} ±{:.2f}".format(minus(f"{100 * gap(a, b)[0][0]:+.1f}"), 100 * gap(a, b)[0][1], minus(f"{gap(a, b)[1][0]:+.2f}"), gap(a, b)[1][1])
    pairs = [(a, b) for a, b in ((teach.SMALL, teach.TEACHER), (teach.WIDE, teach.TEACHER), (teach.WIDE, teach.SMALL), (teach.SMALL, teach.FROM)) if a in have and b in have]
    n, near_ = noise(), closeness()
    low, high = (min(n["play"][0]), max(n["play"][0])), (min(n["shop"][0]), max(n["shop"][0]))
    curve = ""
    if len(near_) == 2:
        size = min(map(len, near_.values()))
        xs = np.arange(1, size + 1)
        series = [(name.split("的")[0], [r[2] for r in v[:size]], color[name]) for name, v in near_.items()]
        curve = figure("两个学生离老师的打法有多远", "0 是和老师完全一样。老师和学生面对同样的局面，比整个选择的概率分布。这里画的是商店里的决定，出牌也一样。",
                       lines(xs, series, 0, 0.08, (0, 0.02, 0.04, 0.06, 0.08), xs[4::5], lambda v, tip=False: f"{v:.3f}" if tip else f"{v:.2f}", lambda v: f"{v}", "离老师多远", note="第几次更新"), key=legend([(name, color[name]) for name in near_]))  # fmt: skip
    win = {k: got[k][-2] for k in have}
    big = gap(teach.WIDE, teach.SMALL)[0] if teach.WIDE in have else (0, 0)
    return f"""
<h2 id="teach">一个大模型，还是几个小模型</h2>
<p>我的看法：<b>练的时候分头练几个，用的时候合成一个。</b>合的办法有两种，这次都试了：起点相同的，参数直接取平均（见下面的<a href="#blend">分头练完，再合成一个</a>）；起点不同的，像上一阶段的三个策略，平均会乱，要教给一个新网络。教的结果：三个老师投票通关 {pct(win[teach.TEACHER], 1)}，108 万参数的学生学完是 {pct(win[teach.WIDE], 1)}，一个网络抵三个；30 万参数的学生只到 {pct(win[teach.SMALL], 1)}，比大的少 {100 * big[0]:.1f} ±{100 * big[1]:.1f} 个百分点。所以后面的训练都从 108 万参数的学生接着练。</p>
{figure("老师和学生", f"同一批没用过的 {teach.N_FIRST:,} 个开局。" + ("学生的起点是投票的三个策略之一。" if teach.FROM in have else ""), chart, table(["", *(f"过第 {a} 底注" for a in ANTES), "平均过几个"], [[k, *(pct(v, 1) for v in got[k][:-1]), f"{got[k][-1]:.2f}"] for k in have]))}
<p>一步一步说：</p>
<ol>
<li><b>你说一批的样本不够，是对的。</b>我让两批各 400 局分别算改进方向，再比两个方向有多像（1 是一样，0 是毫不相干）：出牌 {low[0]:.2f} 到 {low[1]:.2f}，商店 {high[0]:.2f} 到 {high[1]:.2f}，几乎各走各的。要让方向大致可信，出牌要约 2 万局，商店要 3,000 到 5,000 局。论文里也量到过同样的事（{cite("策略梯度估得很不准")}）。{drifted()}</li>
<li><b>但不必把一批加到 2 万局。</b>只要一批还没大到方向可信，“一大步”和“很多小步”差不多，要紧的是总局数（{cite("噪声有多大决定一批要多少")}，{cite("批次大小可以换成步子大小")}）。所以这次接着练时，步子缩到原来的三分之一。</li>
<li><b>几个小的各错各的，投票能互相纠正。</b>上一阶段单个策略通关 15% 到 17%，三个投票 22%，一局训练都不用加。更早的研究也是这个结论（{cite("几个策略投票更强")}）。分头练还有一个好处：能算误差，知道哪些提高是真的。</li>
<li><b>投票的毛病是要算三遍，而且没法接着练。</b>所以把投票的打法教给一个网络（{cite("几个老师教成一个")}，{cite("投票的好处可以教给一个网络")}）。</li>
<li><b>参数什么时候有用。</b>自己练的时候，瓶颈是噪声：以前把参数加到 6 倍、换成 Transformer，都没有更好，别人的研究也常见（{cite("强化学习里合算的网络偏小")}，{cite("直接加参数往往没用")}）。跟老师学的时候，每一步都有干净的答案，瓶颈才换成装不装得下，这时大网络就有优势。</li>
</ol>
{table(["比较", "差多少（95% 误差，只含牌局的运气）"], [[f"{a} 减 {b}", say(a, b)] for a, b in pairs])}
{curve}
<p>要留意的是：每种大小只教了一次，换一次训练差别会不会变，还不知道。</p>
{voted()}
"""


# ---------------------------------------------------------------- 训练以后：没用过的开局、考场、换 Boss、打法


NAMES = {
    "base": ("起点", "--s0"), "main": ("主力流派", "--s1"), "flush": ("同花流", "--s8"), "same": ("同点数流", "--s4"), "join": ("三个流派合起来", "--s3"),
    "main-mean": ("主力流派，三次取平均", "--s1"), "vote": ("主力流派，三次投票", "--s1"), "join-mean": ("合起来，每个流派先取平均", "--s3"), "join-vote": ("合起来，三次投票", "--s3"),
}  # fmt: skip


BRIEF = {"base": "起点", "main": "主力流派", "flush": "同花流", "same": "同点数流", "join": "合起来", "main-mean": "主力取平均", "vote": "主力投票", "join-mean": "合起来取平均", "join-vote": "合起来投票"}  # 差值表里的短名字


def stages(name):
    """这个名目三次训练各自的成绩，没打完的返回 None。"""
    return [test.stage(name, p) for p in test.PARTS] if all(test.path(name, p).exists() for p in test.PARTS) else None


def against(a, b, k=0):
    """同一批开局，a 减 b，三次训练配对。k=0 是通关率，1 是平均过几个底注。返回 (平均, 下限, 上限, 三次各自的差)。"""
    pairs = test.versus(a, b)[k]
    return *interval([m for m, _ in pairs], [e for _, e in pairs]), [m for m, _ in pairs]


def told(a, b):
    """通关率之差，一句话。"""
    m, low, high, each = against(a, b)
    return minus(f"{100 * m:+.1f} 个百分点 [{100 * low:+.1f}, {100 * high:+.1f}]，三次各 {'、'.join(f'{100 * v:+.1f}' for v in each)}")


def scores_part():
    have = {n: x for n in NAMES if (x := stages(n))}
    if "main" not in have:
        return ""
    rows_, table_ = [], []
    for n, x in have.items():
        won = [(v == 24).mean() for v in x]
        m, low, high = interval(won, [(v == 24).std() / len(v) ** 0.5 for v in x])
        name, color = NAMES[n]
        rows_.append((name, [*((v, color, True) for v in won), (m, color, False)], (max(low, 0), high, color), [(pct(m, 1), "三次训练的平均"), (f"{pct(low, 1)} 到 {pct(high, 1)}", "95% 区间"), ("、".join(pct(v, 1) for v in won), "每次训练")]))
        c = np.mean([cleared(v) for v in x], 0)
        table_.append([name, *(pct(v, 1) for v in c[:-1]), f"{c[-1]:.2f}"])
    top = np.ceil(max(r[2][1] for r in rows_) * 20) / 20
    chart = dots(rows_, 0, top, np.arange(0, top + 0.001, 0.05), lambda v: pct(v), "通关率", left=230, step=36)
    pairs = [(a, b) for a, b in (("main", "base"), ("join", "main"), ("join", "flush"), ("join", "same"), ("join", "base"), ("main-mean", "main"), ("main-mean", "base"), ("vote", "main"), ("vote", "base"), ("join-mean", "main-mean"), ("join-mean", "base"), ("join-vote", "vote"), ("join-vote", "base")) if a in have and b in have]
    far = lambda a, b: minus("{:+.2f} [{:+.2f}, {:+.2f}]".format(*against(a, b, 1)[:3]))
    size = {n: len(x[0]) for n, x in have.items()}
    fewer = {}
    for n, k in size.items():
        if k < size["main"]:
            fewer.setdefault(k, []).append(BRIEF[n])
    games = f"每次训练 {size['main']:,} 局" + "".join(f"；{'、'.join(v)}各打其中 {k:,} 局" for k, v in fewer.items()) + "。"
    lead_ = "<b>三次训练取平均和投票明显更强；流派合起来只和主力流派打平。</b>" if {"main-mean", "vote", "join"} <= set(have) and against("main-mean", "base")[1] > 0 and against("vote", "base")[1] > 0 else ""
    dots_ = "空心点是每次训练，实心点是平均，横线是 95% 区间。" + ("取平均和投票的只有一个策略，三个空心点是三批开局。" if "main-mean" in have else "")
    return f"""
<h2 id="score">成绩</h2>
<p>{lead_}没用过的开局。{games}几个策略打的是同一批，比较时按开局配对。{dots_}</p>
{figure("通关率", "过第 8 底注 Boss 的局，占全部开局的比例。", chart, table(["", *(f"过第 {a} 底注" for a in ANTES), "平均过几个"], table_))}
{table(["比较", "通关率差多少", "平均多过几个底注"], [[f"{BRIEF[a]} 减 {BRIEF[b]}", told(a, b), far(a, b)] for a, b in pairs])}
"""


SHORT = ("适合同花", "有超强牌", "适合同点数", "多几张蓝封")  # 下面几张表的表头，次序和 KIND 一样
KIND = {"flush": "适合同花的", "strong": "有一张超强的牌，已经抄了几份", "same": "真实牌局里适合同点数的", "blue": "多了 1 到 4 张蓝封"}


def exam_more(name):
    """考场里整局打过几手顺子、同花、同点数的牌型，每类局面一行；合起来的策略另外有每一步听了谁的比例。没存就是空的。play3.py 存的。"""
    f = [test.OUT / f"more-{name}-{p}.npz" for p in test.PARTS]
    if not all(x.exists() for x in f):
        return None, None
    data, at = [np.load(x) for x in f], [[HANDS.index(h) for h in hs] for hs in (("Straight", "Straight Flush"), ("Flush",), SAME)]
    played_ = np.mean([[[d["hands"][k][:, a].sum(1).mean() for a in at] for k in range(len(KIND))] for d in data], 0)
    led = None
    if "turns" in data[0].files:
        led = np.mean([[[(x[kind == k, 3] == w).mean() for w in range(3)] for k in range(len(KIND))] for d in data for x in [d["turns"]] for kind in [x[:, 0] // d["hands"].shape[1]]], 0)
    return played_, led


def examined(names=("base", "main", "flush", "same", "join"), need="same"):
    """考场的成绩：{名目: [三次训练各一份，每类局面打过几个盲注]}，need 没打完就是空的。"""
    f = lambda n, p: test.OUT / f"exam-{n}-{p}.npz"
    have = [n for n in names if all(f(n, p).exists() for p in test.PARTS)]
    return {n: [np.load(f(n, p)) for p in test.PARTS] for n in have} if need in have else {}


def averaged_exam():
    """取平均以后，再考同样的四类局面。合起来取平均的没打完，就只列主力流派的。"""
    got = examined(("base", "main", "join", "main-mean", "join-mean"), "main-mean")
    if not got:
        return ""
    won = lambda n, k: np.mean([(x[k] == 24).mean() for x in got[n]])
    gap = lambda a, b, k: minus("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in beats(got, a, b, k))))
    both = "join-mean" in got
    tail = f"每个流派都先取平均、再合起来，通关 {pct(won('join-mean', 'strong'))}，比主力流派取平均多 {gap('join-mean', 'main-mean', 'strong')} 个，这一条可以确定。另外三类没有赚，多几张蓝封的局面里是 {gap('join-mean', 'main-mean', 'blue')} 个。" if both else ""
    pairs = [("main-mean", "base"), ("join", "main-mean")] + [("join-mean", "main-mean")] * both
    return f"""
<h3>取平均以后再考一遍</h3>
<p>有超强牌的局面里，主力流派取平均也只有 {pct(won("main-mean", "strong"))}，这一块要靠换流派：合起来的策略，单次训练就有 {pct(won("join", "strong"))}，比它多 {gap("join", "main-mean", "strong")} 个百分点。{tail}</p>
{table(["通关率", *SHORT], [[BRIEF[n], *(pct(won(n, k), 1) for k in KIND)] for n in got])}
{table(["通关率差几个百分点", *SHORT], [[f"{BRIEF[a]} 减 {BRIEF[b]}", *(gap(a, b, k) for k in KIND)] for a, b in pairs])}
"""


def beats(got, a, b, k, what=lambda s: (s == 24) * 1.0):
    """考场里同一批局面，a 的通关率减 b 的：(平均, 下限, 上限)。what 换成别的就比别的。"""
    d = [what(x[k]) - what(y[k]) for x, y in zip(got[a], got[b])]
    return interval([v.mean() for v in d], [v.std(ddof=1) / len(v) ** 0.5 for v in d])


def exam_part():
    got = examined()
    if not got:
        return ""
    have = list(got)
    won = lambda n, k: np.mean([(x[k] == 24).mean() for x in got[n]])
    top = np.ceil(max(won(n, k) for n in have for k in KIND) * 10) / 10
    chart = columns([KIND[k].split("，")[0] for k in KIND], [(NAMES[n][0], [won(n, k) for k in KIND], NAMES[n][1]) for n in have], top, np.arange(0, top + 0.01, 0.1), pct, "条件已经成立的局面里，各个策略的通关率")
    gap = lambda a, b, k: minus("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in beats(got, a, b, k))))
    each_ = lambda a, b, k: "、".join(f"{100 * ((x[k] == 24).mean() - (y[k] == 24).mean()):.1f}" for x, y in zip(got[a], got[b]))
    soup = examined(("main-mean", "join-mean"), "join-mean")
    firm = "每个流派先取平均再比，就稳了，多 {} 个百分点，见这一节最后。".format(minus("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in beats(soup, "join-mean", "main-mean", "strong"))))) if soup else ""
    n = len(got["base"][0]["flush"])
    more = {k: exam_more(k)[0] for k in have}
    hands_ = table(["整局平均打几手：顺子 / 同花 / 三条到五条", *SHORT], [[NAMES[k][0], *(" / ".join(f"{v:.1f}" for v in row) for row in more[k])] for k in have]) if all(v is not None for v in more.values()) else ""
    led = exam_more("join")[1] if "join" in have else None
    who = table(["合起来以后，每一步听了谁的", *SHORT], [[NAMES[t][0], *(pct(led[k][i]) for k in range(len(KIND)))] for i, t in enumerate(test.SCHOOL_TAGS)]) if led is not None else ""
    return f"""
<h2 id="exam">考场：条件已经成立时，流派练得怎么样</h2>
<p>你说过，四条要看开局条件，拿随机的开局去测不公平。所以另外准备了四类局面，都是从真实牌局的半路取出来、或者照真实牌局改的，每类每次训练 {n} 个，每个策略从同样的局面打到底。</p>
<p><b>手里有超强的牌时，合起来最强。</b>通关 {pct(won("join", "strong"))}，主力流派 {pct(won("main", "strong"))}，同点数流单独打 {pct(won("same", "strong"))}。三次训练都比主力流派高，分别高 {each_("join", "main", "strong")} 个百分点，平均多过 {minus("{:.2f} [{:+.2f}, {:+.2f}]".format(*beats(got, "join", "main", "strong", lambda s: s // 3 * 1.0)))} 个底注；三次之间差得大，单次训练说不准到底高多少；{firm}另外三类局面里，合起来和主力流派差不多。</p>
{figure("四类局面里的通关率", "三次训练的平均。", chart, table(["", *KIND.values()], [[NAMES[n][0], *(pct(won(n, k), 1) for k in KIND)] for n in have]), legend([NAMES[n] for n in have]))}
{table(["通关率差几个百分点", *SHORT], [[f"{NAMES[a][0]} 减 {NAMES[b][0]}", *(gap(a, b, k) for k in KIND)] for a, b in (("main", "base"), ("flush", "main"), ("same", "main"), ("join", "main")) if a in have])}
<p>训练日志里，练习局面的通关率从早到晚（前、中、后三分之一）：同花流在适合同花的局面里 {" → ".join(pct(a / n_, 1) for a, n_ in practised("flush", "flush"))}，同点数流在有超强牌的局面里 {" → ".join(pct(a / n_, 1) for a, n_ in practised("same", "strong"))}。</p>
{who}
{hands_}
{strong_how(got)}
{flush_why(got)}
{averaged_exam()}
"""


def strong_how(got):
    """有超强牌的局面里，通关的局靠哪种牌型：按整局打得最多的大牌型分，另外数一局一共打几手。"""
    f = lambda n, p: test.OUT / f"more-{n}-{p}.npz"
    some = [n for n in ("main", "same", "join") if all(f(n, p).exists() for p in test.PARTS)]
    if len(some) < 3:
        return ""
    k, at, rows_, share = list(KIND).index("strong"), [[HANDS.index(h) for h in hs] for hs in (("Straight", "Straight Flush"), ("Flush",), SAME)], [], {}
    for n in some:
        h = np.concatenate([np.load(f(n, p))["hands"][k] for p in test.PARTS])[np.concatenate([x["strong"] for x in got[n]]) == 24]
        top = np.stack([h[:, a].sum(1) for a in at], 1).argmax(1)
        share[n] = [(top == i).mean() for i in range(3)]
        rows_.append([NAMES[n][0], *map(pct, share[n]), f"{h[:, HANDS.index('Full House')].mean():.1f}", f"{h.sum(1).mean():.1f}"])
    return f"""<p><b>同点数流学会了靠葫芦赢。</b>有超强牌的局面里，它通关的局有 {pct(share["same"][2])} 靠三条、葫芦或四条，主力流派只有 {pct(share["main"][2])}。强牌一手全打出去，一局用的手数也少得多：</p>
{table(["有超强牌的局面，通关的局", "靠顺子", "靠同花", "靠三条到五条", "葫芦打几手", "一共打几手"], rows_)}"""


def flush_why(got):
    """适合同花的局面里，主力流派自己打什么：主要打同花的局、改打顺子的局，两边各通关多少。"""
    more = [test.OUT / f"more-main-{p}.npz" for p in test.PARTS]
    if not all(f.exists() for f in more):
        return ""
    rows_ = {True: [], False: []}
    for i, f in enumerate(more):
        h = np.load(f)["hands"][0]
        flush = h[:, HANDS.index("Flush")] > h[:, HANDS.index("Straight")]
        for k in rows_:
            on = flush == k
            rows_[k].append((on.mean(), (got["main"][i]["flush"][on] == 24).mean(), (got["flush"][i]["flush"][on] == 24).mean()))
    a, b = np.mean(rows_[True], 0), np.mean(rows_[False], 0)
    return f"""<p><b>同花流为什么没有练好：主力流派本来就会打同花。</b>适合同花的局面里，主力流派有 {pct(a[0])} 的局主要打同花，通关 {pct(a[1])}，同花流在同样的局面上也是 {pct(a[2])}。剩下 {pct(b[0])} 的局主力流派改打顺子，通关 {pct(b[1])}；同花流不给土星，没有这条退路，同样的局面只有 {pct(b[2])}。所以同花不用单独练一个流派。</p>"""


def practised(tag, kind, key=None):
    """练习局面从早到晚打得怎么样：三次训练合在一起，训练的前、中、后各三分之一，(赢了几场, 打了几场)。key 是只看哪种 Boss。"""
    out = np.zeros((3, 2))
    for p in test.PARTS:
        log = [json.loads(x) for x in (DATA / test.run_name(p, tag) / "metrics.jsonl").read_text().splitlines()]
        for i, r in enumerate(log):
            d = r["drill"].get(kind)
            got = [] if d is None else [(d[2], d[0])] if isinstance(d, list) else [v for b, v in d.items() if key in (None, b)]  # 打到底的存 [几局, 过几个底注, 通关几局]，打完 Boss 就停的按 Boss 存 [赢几场, 几场]
            for won, n in got:
                out[3 * i // len(log)] += (won, n)
    return out


def practice_part():
    """训练日志里的 Boss 练习：练了多少场，过关率动了没有。"""
    door, ante = practised("main", "door"), practised("main", "ante")
    boss = {b: practised("main", "door", b) for b in BOSS}
    some = sorted((b for b in boss if boss[b][:, 1].min() > 0), key=lambda b: -boss[b][:, 1].sum())[:12]
    rate = lambda v: [pct(a / n, 1) for a, n in v]
    err = lambda v: 196 * sum(a / n * (1 - a / n) / n for a, n in v[[0, 2]]) ** 0.5
    say = lambda v: " → ".join(rate(v))
    x = natural()
    whole = x.pop("全部", None)
    clear = [b for b in x if abs(x[b][2]) > x[b][3]]
    ordinary = "" if not whole else f"""<p>普通开局里也一样：全部 Boss 的过关率练之前 {pct(whole[0], 1)}，练之后 {pct(whole[1], 1)}。单看每种，超出误差的只有{"、".join(f"{boss_name(b)} {minus(f'{100 * x[b][2]:+.1f} ±{100 * x[b][3]:.1f}')}" for b in sorted(clear, key=lambda b: -x[b][2]))}；一共比了 {len(x)} 种，碰运气也会有一两种超出。</p>"""
    detail = table(["从门口开打", "三次训练共打几场", "前三分之一", "中间", "后三分之一", "后减前，几个百分点"], [[boss_name(b), f"{boss[b][:, 1].sum():,.0f}", *rate(boss[b]), minus(f"{100 * (boss[b][2, 0] / boss[b][2, 1] - boss[b][0, 0] / boss[b][0, 1]):+.1f} ±{err(boss[b]):.1f}")] for b in some])
    return f"""
<p>训练日志里也看得到同样的事。三次训练一共从门口打了 {door[:, 1].sum() / 1e4:.0f} 万场 Boss，过关率从早到晚是 {say(door)}；从底注开头打的 {ante[:, 1].sum() / 1e4:.1f} 万场是 {say(ante)}。</p>
{fold("训练日志里每种 Boss 的过关率，场次最多的 12 种", detail)}
{ordinary}
"""


def natural():
    """普通开局里每种 Boss 的过关率，起点和主力流派：{Boss: (起点, 主力, 差, 误差, 起点打了几场)}，"全部" 是所有 Boss 合在一起。rows10.py 存的表。"""
    f = lambda n, p: LAB / f"rows-c10-{n}-{p}.npz"
    if not all(f(n, p).exists() for n in ("base", "main") for p in test.PARTS):
        return {}
    old, new = (won_at(np.concatenate([np.load(f(n, p))["x"] for p in test.PARTS])) for n in ("base", "main"))
    out = {}
    for i, b in [(None, "全部"), *enumerate(BOSS)]:
        a, z = (x[:, C["won"]] if i is None else x[x[:, C["boss"]] == i, C["won"]] for x in (old, new))
        if min(len(a), len(z)) > 300:
            out[b] = (a.mean(), z.mean(), z.mean() - a.mean(), 1.96 * (a.var() / len(a) + z.var() / len(z)) ** 0.5, len(a))
    return out


def drilled(after="main"):
    """after 这个名目和起点比。专项练习前后，同样的家底换不同的 Boss：{Boss: {"door"|"ante": (练之前, 练之后, (差, 下限, 上限)), "held": (练之前, 练之后)}}，"全部" 是合起来。没打完就是空的。"""
    f = lambda n, p: test.OUT / f"bosses-{n}-{p}.npz"
    if not all(f(n, p).exists() for n in ("base", after) for p in test.PARTS):
        return {}
    old, new = ([np.load(f(n, p), allow_pickle=True) for p in test.PARTS] for n in ("base", after))
    kinds = old[0]["kinds"].tolist()
    rate = lambda some, k, j: np.mean([x[k][:, j].mean() for x in some])

    def gap(k, j):
        d = [x[k][:, j].reshape(len(x[k]), -1).mean(1) - y[k][:, j].reshape(len(y[k]), -1).mean(1) for x, y in zip(new, old)]
        return interval([v.mean() for v in d], [v.std(ddof=1) / len(v) ** 0.5 for v in d])

    row = lambda j: {k: (rate(old, k, j), rate(new, k, j), gap(k, j)) for k in ("door", "ante")} | {"held": tuple(rate(some, "ante-held", j) for some in (old, new)), "n": {k: old[0][k].shape[0] * old[0][k].shape[2] for k in ("door", "ante")}}
    return {b: row(j) for j, b in enumerate(kinds)} | {"全部": row(slice(None))}


def after_part():
    """专项练习前后，同样的家底换不同的 Boss。"""
    x = drilled()
    if not x:
        return ""
    whole = x.pop("全部")
    say = lambda v: minus("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * k for k in v)))
    order = sorted(x, key=lambda b: -x[b]["door"][2][0])
    better = [b for b in order if x[b]["door"][2][1] > 0]
    chart = columns([boss_name(b) for b in order], [("练之前", [x[b]["door"][0] for b in order], "--s0"), ("练之后", [x[b]["door"][1] for b in order], "--s1")], 1, (0, 0.25, 0.5, 0.75, 1), pct, "从 Boss 门口开打的过关率")
    lines_ = [[boss_name(b), pct(x[b]["door"][0], 1), pct(x[b]["door"][1], 1), say(x[b]["door"][2]), pct(x[b]["ante"][0], 1), pct(x[b]["ante"][1], 1), say(x[b]["ante"][2]), f"{x[b]['held'][0]:.2f} → {x[b]['held'][1]:.2f}"] for b in order]
    n, look = whole["n"], searched()
    return f"""
<h2 id="after">Boss 专项练习有没有用</h2>
<p><b>只对{"、".join(map(boss_name, better))}有用。</b>第 5 到第 7 底注，同样的家底换上 {len(x)} 种 Boss，练之前和练之后各打一遍。从门口开打只看手法；从底注的第一家店开始打，还看知道 Boss 是谁以后会不会提前准备。</p>
{figure("从门口开打的过关率", f"每种 Boss 每次训练 {n['door']} 场，按涨了多少排。", chart, table(["Boss", "门口，练之前", "练之后", "差几个百分点", "从底注开头，练之前", "练之后", "差几个百分点", "进门时手里几张消耗牌"], lines_), legend([("练之前", "--s0"), ("练之后", "--s1")]))}
<p>全部合起来：从门口开打 {say(whole["door"][2])} 个百分点，从底注开头 {say(whole["ante"][2])} 个。进门时手里的消耗牌没有变多，{whole["held"][0]:.2f} → {whole["held"][1]:.2f} 张，看不出它学会了提前囤牌。</p>
<p>巨蟒从 {pct(x["bl_serpent"]["door"][0], 1)} 到 {pct(x["bl_serpent"]["door"][1], 1)}，我的理解是它的窍门很单纯，一次少弃几张就行，试几次就看得出好坏。眼睛和燧石不一样：往后试打几遍再选，明明能多过 {100 * look["bl_eye"][2]:.0f} 和 {100 * look["bl_flint"][2]:.0f} 个百分点，自己练却只多了 {minus(f'{100 * x["bl_eye"]["door"][2][0]:.1f}')} 和 {minus(f'{100 * x["bl_flint"]["door"][2][0]:.1f}')} 个。余地是有的，但一场打完只知道过没过，分不清是哪一步的功劳；往后看是同一步试十几遍，差别才看得出来。</p>
{averaged_bosses()}
{practice_part()}
{alone_part()}
"""


def averaged_bosses():
    """三次训练取平均以后，同样的家底换不同的 Boss。"""
    x, one = drilled("main-mean"), drilled()
    if not x:
        return ""
    whole = x.pop("全部")
    say = lambda v: minus("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * k for k in v)))
    order = sorted(x, key=lambda b: -x[b]["door"][2][0])
    up = {k: [boss_name(b) for b in sorted(x, key=lambda b: -x[b][k][2][0]) if x[b][k][2][1] > 0] for k in ("door", "ante")}
    told_ = f"单看每种，涨得出误差的还是只有{'、'.join(up['door'])}" if up["door"] else "单看每种，都没有超出误差"

    def luck(k):
        """前后都是同一对网络，三批局面可以合在一起，只算牌局的运气。"""
        load = lambda n, p: (lambda v: v.reshape(len(v), -1).mean(1))(np.load(test.OUT / f"bosses-{n}-{p}.npz", allow_pickle=True)[k])
        d = np.concatenate([load("main-mean", p) - load("base", p) for p in test.PARTS])
        return minus(f"{100 * d.mean():+.1f} ±{196 * d.std(ddof=1) / len(d) ** 0.5:.1f}")

    rose = sum(x[b]["ante"][2][0] > 0 for b in x)
    rows_ = [[boss_name(b), pct(x[b]["door"][0], 1), pct(one[b]["door"][1], 1), pct(x[b]["door"][1], 1), say(x[b]["door"][2]), pct(x[b]["ante"][0], 1), pct(one[b]["ante"][1], 1), pct(x[b]["ante"][1], 1), say(x[b]["ante"][2])] for b in order]
    return f"""
<h3>三次取平均以后再看</h3>
<p>手法还是没怎么涨：从门口开打，全部合起来 {luck("door")} 个百分点；{told_}。从底注开头打，全部合起来 {luck("ante")} 个，{len(x)} 种 Boss 里有 {rose} 种是涨的。多出来的部分来自进 Boss 门以前，也就是这个底注的商店和前两个盲注；不过进门时囤的消耗牌还是没变多（{whole["held"][0]:.2f} → {whole["held"][1]:.2f} 张）。</p>
{table(["Boss", "门口，练之前", "单次", "取平均", "取平均减练之前", "底注开头，练之前", "单次", "取平均", "取平均减练之前"], rows_)}
"""


def alone():
    """只练眼睛的一份：{名目: 三次训练各自的过关率}，还有它比主力流派多过几个百分点的区间。没做就是空的。"""
    f = lambda n, p: test.OUT / f"eye-{n}-{p}.npz"
    if not all(f(n, p).exists() for n in ("base", "main", "eye") for p in test.PARTS):
        return {}, None
    x = {n: [np.load(f(n, p))["won"].mean(1) for p in test.PARTS] for n in ("base", "main", "eye")}  # 每个局面一个数
    d = [a - b for a, b in zip(x["eye"], x["main"])]
    return {n: np.array([v.mean() for v in some]) for n, some in x.items()}, interval([v.mean() for v in d], [v.std(ddof=1) / len(v) ** 0.5 for v in d])


def alone_part():
    x, gap = alone()
    if not x:
        return ""
    runs = [[json.loads(r) for r in (DATA / test.run_name(p, "main").replace("-s13", "-s16").replace("-main", "-eye") / "metrics.jsonl").read_text().splitlines()] for p in test.PARTS]
    many = np.mean([sum(v[1] for v in r["drill"]["door"].values()) for some in runs for r in some])
    return f"""
<h3>一种 Boss 单独练一个网络，会不会更好</h3>
<p>你提过别的 Boss 也可以分别训练。拿眼睛试了一次：从同一个起点，每次更新只打约 {many:,.0f} 场眼睛，练 {len(runs[0])} 次更新，重复三次。然后和主力流派从同样的 Boss 门口开打。</p>
{table(["第 5 到第 7 底注，从门口开打眼睛", "过关率", "三次训练各自的"], [[zh, pct(x[k].mean(), 1), "、".join(pct(v, 1) for v in x[k])] for k, zh in (("base", "起点"), ("main", "主力流派，各种 Boss 混着练"), ("eye", "只练眼睛"))])}
<p>只练眼睛减混着练：{minus("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in gap)))} 个百分点。</p>
"""


def played():
    """自然的开局里打法变了多少：{指标: {名目: 三次训练各一个数}}。rows10.py 存的逐个盲注的表。"""
    have = {n: [np.load(LAB / f"rows-c10-{n}-{p}.npz")["x"] for p in test.PARTS] for n in ("base", "main", "flush", "same", "join") if all((LAB / f"rows-c10-{n}-{p}.npz").exists() for p in test.PARTS)}
    serpent_ = list(BOSS).index("bl_serpent")
    top = lambda x: x[:, [C["lv " + h] for h in LV]].max(1)
    few = 30  # 平均每次训练不到这么多局的不列
    at = lambda a, f: lambda x: f(y).mean() if len(y := opening(x, a)) >= few else np.nan
    main_ = lambda *hs: lambda x: np.isin(x[:, C["main"]], [HANDS.index(h) for h in hs])
    won_by = lambda *hs: lambda x: main_(*hs)(y).mean() if len(y := x[(x[:, C["ante"]] == 8) & (x[:, C["slot"]] == 2) & (x[:, C["won"]] == 1)]) >= few else np.nan
    what = {
        "第 5 底注开头，主力牌型几级": at(5, top), "第 8 底注开头，主力牌型几级": at(8, top),
        "第 5 底注开头，蓝封几张": at(5, lambda x: x[:, C["nblue"]]), "第 8 底注开头，蓝封几张": at(8, lambda x: x[:, C["nblue"]]),
        "第 4 底注以后，每个过了的盲注留住几张蓝封": lambda x: x[(x[:, C["ante"]] >= 4) & (x[:, C["won"]] == 1), C["kept"]].mean(),
        "第 8 底注开头，牌组几张": at(8, lambda x: x[:, C["deck"]]),
        "第 4 底注以后，进 Boss 门时手里几张塔罗牌": lambda x: x[(x[:, C["ante"]] >= 4) & (x[:, C["slot"]] == 2), C["tarots"]].mean(),
        "打巨蟒时，一次只出或弃 1 张的占几成": lambda x: (lambda y: y[:, C["ones"]].sum() / (y[:, C["plays"]] + y[:, C["discards"]]).sum())(x[x[:, C["boss"]] == serpent_]),
        "打巨蟒时，手牌最多几张": lambda x: x[x[:, C["boss"]] == serpent_, C["peak"]].mean(),
        "第 6 底注开头，主力是顺子": at(6, main_("Straight")), "第 6 底注开头，主力是同花": at(6, main_("Flush")),
        "第 6 底注开头，主力是三条、葫芦、四条或五条": at(6, main_(*SAME)),
        "通关的局，主力是顺子": won_by("Straight"), "通关的局，主力是同花": won_by("Flush"), "通关的局，主力是三条、葫芦、四条或五条": won_by(*SAME),
        "第 8 底注开头，最多的花色占几成": at(8, lambda x: x[:, C["suit"]]), "第 8 底注开头，同一个点数最多几张": at(8, lambda x: x[:, C["rank"]]),
        "第 8 底注开头，玻璃牌几张": at(8, lambda x: x[:, C["m_glass"]]), "第 8 底注开头，钢铁牌几张": at(8, lambda x: x[:, C["m_steel"]]),
        "第 8 底注开头，叠了两种以上强化的牌几张": at(8, lambda x: x[:, C["stacked"]]),
    }  # fmt: skip
    return {k: {n: np.array([f(x) for x in xs]) for n, xs in have.items()} for k, f in what.items()}


def play_part():
    x = played()
    have = list(next(iter(x.values())))
    if "main" not in have:
        return ""
    form = lambda k, v: "—" if np.isnan(v) else pct(v, 1) if "主力是" in k or "几成" in k else f"{v:.2f}"
    span_ = lambda k, d: minus(("{:+.1f} [{:+.1f}, {:+.1f}]" if "主力是" in k or "几成" in k else "{:+.2f} [{:+.2f}, {:+.2f}]").format(*((100 if "主力是" in k or "几成" in k else 1) * v for v in interval(d))))
    own = lambda n, k: pct(x[f"第 6 底注开头，主力是{k}"][n].mean())
    forced_ = f"另外两个流派确实练成了别的打法：第 6 底注开头，同花流 {own('flush', '同花')} 的局主力是同花，同点数流 {own('same', '三条、葫芦、四条或五条')} 是三条、葫芦或四条。" if {"flush", "same"} <= set(have) else ""
    few = "同点数流走到第 8 底注的局太少，不列。" if any(np.isnan(v.get("same", [0])).any() for v in x.values()) else ""
    return f"""
<h2 id="play">打法变了多少</h2>
<p><b>主力流派的打法几乎没变。</b>等级、蓝封、牌组、玻璃和钢铁都在误差里；变得最多的是打巨蟒，手牌最多从 {x["打巨蟒时，手牌最多几张"]["base"].mean():.1f} 张到 {x["打巨蟒时，手牌最多几张"]["main"].mean():.1f} 张。{forced_}下面是上面成绩里的同一批牌局，逐个盲注拆开来数。{few}</p>
{table(["", *(NAMES[n][0].replace("三个流派", "") for n in have), "主力减起点"], [[k, *(form(k, v[n].mean()) for n in have), span_(k, v["main"] - v["base"])] for k, v in x.items()])}
"""


def claims_part():
    """大佬和用户的每个说法：数据怎么看，这次怎么做。"""
    l, t, f, x, g, b, u = searched(), stocked(), by_school(), stacked(), growth(), seals(), serpent()
    top, only = x["玻璃+多彩+红封"], x["玻璃"]
    out, _ = hanged()
    less = lambda b_: 100 * (f[b_]["Straight"][0] - f[b_]["Flush"][0])
    n, now = noise(), list(u.values())
    gave = lambda k, i: np.mean([v[i] for v in b[k]])
    d = played()
    seen = examined()
    at_ = lambda n, k: pct(np.mean([(x[k] == 24).mean() for x in seen[n]]))
    learned = f"。手里有超强的牌时，合起来通关 {at_('join', 'strong')}，只用主力流派 {at_('main', 'strong')}；普通开局里没有差别。" if seen else "。"
    flushed = f"：最适合同花的局面里通关 {at_('flush', 'flush')}，主力流派 {at_('main', 'flush')}" if seen else ""
    held = f"；送了蓝封的局面里，一局留住 {np.mean([x['blue-kept'].mean() for x in seen['base']]):.1f} → {np.mean([x['blue-kept'].mean() for x in seen['main']]):.1f} 张" if seen else ""
    z = drilled()
    moved = lambda b, k="door": f"{pct(z[b][k][0], 1)} → {pct(z[b][k][1], 1)}"
    stuck = "、".join(f"{boss_name(b)} {moved(b)}" for b in ("bl_eye", "bl_water", "bl_hook", "bl_fish")) if z else ""
    ready = f"结果囤的牌没变多，从底注开头打，{'、'.join(f'{boss_name(b)} {moved(b, "ante")}' for b in ("bl_flint", "bl_wall", "bl_water", "bl_needle"))}，只有针算是涨了。" if z else ""
    blended_ = f"；三份参数取平均，噪声抵消，通关 {pct(np.mean([(v == 24).mean() for v in stages('main-mean')]), 1)}" if stages("main-mean") else ""
    said = [
        ["顺子是主流，同花也能打", "对。上一阶段 12,540 局通关里，88% 靠顺子，12% 靠同花。", f"主力流派照旧，什么星球牌都给。它自己就会打同花，通关的局里 {pct(d['通关的局，主力是同花']['main'].mean())} 靠同花。"],
        ["葫芦、三条、四条没学到", "对。上面那些通关局里一局都没有。", f"单独练了一个同点数流{learned}"],
        ["超强的牌用死神复制，适合四条和葫芦", f"对，但要叠满。只有玻璃时葫芦通关 {pct(only['葫芦'].mean(), 1)}，玻璃、多彩、红封都有时 {pct(top['葫芦'].mean())}，顺子是 {pct(top['顺子'].mean())}。", f"同点数流从“有一张超强的牌、已经抄了几份”的局面练起。普通开局里这种牌太少，见“{STAR_TITLE}”。"],
        ["牌型等级不高", f"对。第 5 底注开头主力平均 {g[4][1]:.1f} 级，第 8 底注 {g[7][1]:.1f} 级。", f"靠下面的蓝封练习。结果没变：第 8 底注开头 {d['第 8 底注开头，主力牌型几级']['base'].mean():.1f} 级 → {d['第 8 底注开头，主力牌型几级']['main'].mean():.1f} 级。"],
        ["两张蓝封同时在手，没学到效果", f"一半对。开局送 4 张蓝封，它每个盲注能留住 {gave(4, 1):.1f} 张，通关率从 {pct(gave(0, 0))} 升到 {pct(gave(4, 0))}。它会用，缺的是早点拿到。", f"加练“牌组里已经有几张蓝封”的局面。结果没变：普通开局到第 8 底注，蓝封 {d['第 8 底注开头，蓝封几张']['base'].mean():.1f} → {d['第 8 底注开头，蓝封几张']['main'].mean():.1f} 张{held}。"],
        ["同花碰上围墙和燧石会出问题", f"对。等级差不多时，同花在燧石上比顺子少过 {less('bl_flint'):.0f} 个百分点，围墙少 {less('bl_wall'):.0f} 个，没有限制的只少 {less('没有限制'):.0f} 个。", f"同花流单独练了，没有练好{flushed}。"],
        ["删牌被低估，牌组太大", f"牌组确实没变小，到第 8 底注还有 {g[7][5]:.0f} 张。但单独一张倒吊人的好处没量出来。", "没有专门练，原因见“删牌”一节。"],
        ["燧石、围墙、水、针靠提前囤塔罗牌", f"大致对。进门时手里两张以上和一张没有比：燧石 {pct(t['bl_flint'][2][0])} 对 {pct(t['bl_flint'][0][0])}，水 {pct(t['bl_water'][2][0])} 对 {pct(t['bl_water'][0][0])}。这里面有一部分是因为富裕的局本来就强。", f"从底注开头练起，Boss 是谁一开始就告诉它，留时间准备。{ready}"],
        ["眼睛、水、钩子、鱼缺手法", f"眼睛对，往后看几步能多过 {100 * l['bl_eye'][2]:.0f} 个百分点；钩子和鱼没看到余地。你们归在“靠囤牌”里的燧石，手法上也能多过 {100 * l['bl_flint'][2]:.0f} 个。", f"从 Boss 门口练起，眼睛和燧石练得最多。结果没涨：{stuck}。"],
        ["巨蟒最容易，别用规则限制手牌", f"对。改掉弃法、放宽上限以后，过关率从 {pct(now[0].mean())} 到 {pct(now[2].mean())}。", f"手牌上限从 12 张放到 16 张，弃法让它自己学。过关率 {moved('bl_serpent') if z else ''}，专项练习里只有它明显涨了。"],
        ["别的 Boss 也可以分别训练", "Boss 和流派不一样：一局里八个 Boss 都要打，而且进门前就知道是谁，网络看得见 Boss 的名字，一个网络就能学会八种打法。", "没有每种 Boss 练一个网络，而是一个网络练全部 Boss，难的多练。"],
        ["三个策略差别大，是因为一批不够", f"对。两批各 400 局算出来的改进方向，出牌只有 {np.mean(n['play'][0]):.2f} 像，商店 {np.mean(n['shop'][0]):.2f}。", f"步子缩小，总局数加多。三次训练的主力流派通关 {'、'.join(pct((v == 24).mean(), 1) for v in stages('main') or [])}{blended_}。"],
    ]
    return f"""
<h2 id="claims">大佬和你说的，数据怎么看</h2>
{table(["说法", "数据", "这次怎么练，结果怎样"], said, text=True)}
"""


def lesson_part():
    """每个实验想教会什么，给在学强化学习的读者。"""
    return """
<h2 id="learn">从这些实验里能学到什么</h2>
<ul>
<li><b>比较之前先把别的条件固定住。</b>直接比各个 Boss 的过关率，会把“出现得晚”算成“难”。拿同样的家底换不同的 Boss，才知道难在 Boss 本身。</li>
<li><b>先分清输在家底还是输在打法。</b>从 Boss 门口开打，每一步往后试打几遍再选，多过的部分就是打法的余地。没有余地的 Boss，练手法是白费。</li>
<li><b>有余地，不等于自己练得到。</b>眼睛往后看能多过十几个百分点，三次训练一共练了三万多场，却没涨。一场只告诉它过没过，不告诉它哪一步错了。要么把每一步的好坏量出来当答案，要么场次再多很多倍。</li>
<li><b>看着像漏洞，先直接试一试值多少。</b>标准包只买了三成，正义多半没放在红封牌上，看着都像漏洞。硬让它改过来，前一样少通关 8 个百分点，后一样也没赚。单独一步对不对，要看后面怎么接着打。</li>
<li><b>流派要到它的条件下去考。</b>随机的开局很少适合四条，拿来考四条，考的是运气。</li>
<li><b>比大小之前，先看差距有没有误差大。</b>三个流派按估价选，理论上不会比任何一个差，前提是估得准。手里有超强牌时差距大，选得对；普通开局里只差 0.03，估价自己就偏了 0.05 到 0.10，选了等于没选。</li>
<li><b>价值头估的是“照现在的打法”。</b>没练过的打法，估出来一定偏低，策略也就不会去试。要出新流派，得先强迫它走几百局，等它的估价跟上来。</li>
<li><b>训练的噪声比想的大得多，但取平均就能抵消。</b>两批各 400 局，算出来的方向几乎不相干，所以一次训练的好坏说明不了问题，至少要三次。三次单看都没涨，参数一平均就涨了：学到的一直在，只是被噪声盖住了。</li>
<li><b>教一个网络比从头练便宜。</b>学生学的是每个选择的概率，每一步都有答案；自己练，一整局才有一个结果。</li>
</ul>
"""


def next_part():
    """下一步。数字都从结果里读，要不要做由用户定。"""
    l, got, f = searched(), examined(), LAB / "stars-main.json"
    if not (got and f.exists() and "join" in got):
        return ""
    looked = [b for b in l if b != "bl_tooth"]
    n = sum(l[b][4] for b in looked)
    mean = sum(l[b][2] * l[b][4] for b in looked) / n
    err = (sum((l[b][3] * l[b][4]) ** 2 for b in looked)) ** 0.5 / n
    x = json.loads(f.read_text())
    at = np.array(x["at"])
    x_ = branched()
    one = f"：单独把正义改放到红封牌上，通关率 {minus('{:+.1f} [{:+.1f}, {:+.1f}]'.format(*x_[4]))} 个百分点" if x_ else ""
    rate = lambda name: np.mean([(v["strong"] == 24).mean() for v in got[name]])
    last = lambda run: json.loads((DATA / run / "metrics.jsonl").read_text().splitlines()[-1])["seconds"] / 60
    taught, again = last(test.stem()), ""
    if stages("main-mean"):
        _, gap, _ = first_games("base", "main-mean")
        each = np.mean([last(test.run_name(p, "main")) for p in test.PARTS])
        again = f"<li><b>再走一轮“分头练、取平均”。</b>这一轮主力流派练三次，每次 {each:.0f} 分钟，取平均以后通关率多了 {100 * gap('main-mean', 'base')[0]:.1f} 个百分点。从取平均的网络出发，再练三次、再平均，花费一样。能不能每轮都涨这么多还不知道，但便宜，适合先做；下面几样也可以加进这一轮里练。</li>\n"
    return f"""
<h2 id="next">下一步，我的建议</h2>
<ol>
{again}<li><b>造强牌，要整条路一起试。</b>同点数流已经会用强牌，普通开局里却用不上，因为走到第 8 底注也只有 {pct(at[8, 1] / at[8, 0])} 的局有一张翻 4 倍的，而有红封牌的局是 {pct(at[8, 3] / at[8, 0])}。只补一步不管用{one}。所以要从“牌组里有红封或多彩牌、槽里有正义或死神”的真实局面出发，把“叠满、抄几份、换同点数流来打”整套走完，和它自己的打法比。哪些局面里整套更好，就拿那些局面当答案教给它。标准包值不值得多买，也要等这一步以后再量。</li>
<li><b>把“合起来”的策略教成一个网络，再从它接着练。</b>现在前几个底注的决定都是主力流派做的，它不知道后面有同点数流接手，所以看不出强牌值钱：同样的强牌，主力流派打到 {pct(rate("main"))}，合起来是 {pct(rate("join"))}。教成一个以后，价值头估的就是合起来的打法，这份好处才传得回前期。教一次要 {taught:.0f} 分钟。</li>
<li><b>Boss 的手法跟着“往后看”学，不再加场次。</b>从 Boss 门口开打，每一步往后试打几遍再选，{len(looked)} 种 Boss 平均多过 {100 * mean:.1f} ±{100 * err:.1f} 个百分点，燧石和眼睛多过 {100 * l["bl_flint"][2]:.0f} 到 {100 * l["bl_eye"][2]:.0f} 个；自己练了 21 万场，几乎没涨。把往后看选出来的打法当答案教给网络，每一步都有答案。下棋的程序就是这么练的（{cite("拿往后看的选择当老师")}）。</li>
<li><b>不再单独练同花流。</b>主力流派本来就会打同花，单独练的反而少一条退路。</li>
</ol>
"""


def how_part():
    return f"""
<h2 id="how">数字怎么来的</h2>
<ul>
<li>“成绩”和“老师和学生”里的开局都没有用过。选参数、定门槛只用专门的调试开局。最后封存的那批开局还没动。</li>
<li>考场和换 Boss 的局面，跟练习用的出自同一批牌局，每次训练约 1 万局。抽法不同，没看到的牌也都重抽，所以背不了答案，但不能算完全没见过。</li>
<li>区间是 95% 区间，按三次独立训练配对来算，取“三次训练之间的差别”和“牌局的运气”里宽的那个。写成 ± 的，只含牌局的运气，同样是 95%。</li>
<li>比哪几样，在训练结束之前就写进了确认实验的说明里，包括取平均和投票。标准包、正义放在哪、三把尺子的校准，是看到结果以后才加的。</li>
<li>训练前的分析用的是上一阶段练好的三个策略，它们的手牌上限是 12 张。</li>
<li>30 万参数的学生练到第 29 次更新时程序崩过一次，从第 20 次的存档接着练完。108 万参数的学生没有断过。</li>
<li>换 Boss、往后看、送蓝封这几个小测试，局数只有几十到几百，用来定练什么，不拿来下最后的结论。</li>
</ul>
{fold("重新跑一遍的命令", "<pre><code>python -m training.studies.confirm_teach first                          # 老师和两个学生" + chr(10) + "python -m training.studies.confirm_schools leads                        # 换流派的门槛，用调试开局定" + chr(10) + "python -m training.studies.confirm_schools play base main flush same join --games 3072" + chr(10) + "python -c 'from training.studies.confirm_schools import *; from training.vote import merge; [merge(mean_name(t), [run_name(p, t) for p in PARTS]) for t in SCHOOL_TAGS]'  # 三次训练取平均" + chr(10) + "python -m training.studies.confirm_schools play main-mean vote join-mean --games 1024" + chr(10) + "python -m training.studies.confirm_schools exam base main flush same join main-mean join-mean   # 考场" + chr(10) + "python -m training.studies.confirm_schools bosses base main main-mean   # 换 Boss" + chr(10) + "python -m training.reporting.report_schools                               # 重写这份报告</code></pre>")}
"""


def plan_part():
    """这次训练的三步，画成图。"""
    big = "108" if test.stem().endswith("wide") else "30"
    times = json.loads((DATA / test.run_name(1, "main") / "config.json").read_text())["updates"]
    learned = [json.loads(x) for x in (DATA / test.stem() / "metrics.jsonl").read_text().splitlines()][-1]
    three = [(10, "主力流派", ["什么星球牌都给", "加练 Boss 和蓝封", "一批 240 局 + 2,060 场练习"], "--s1"), (300, "同花流", ["不给升顺子的土星", "从适合同花的局面练起", "一批 160 局 + 220 场练习"], "--s8"), (590, "同点数流：三条、葫芦、四条", ["不给土星和升同花的木星", "从有一张超强的牌练起", "一批 120 局 + 280 场练习"], "--s4")]
    boxes = [(x, 34, 260, 52, f"上一阶段的策略{n}", ["30 万参数，各自单独练出来的"], "--s0") for x, n in ((10, "一"), (300, "二"), (590, "三"))]
    boxes += [(230, 154, 400, 70, "学生：一个网络", [f"{big} 万参数。自己打牌，每一步都学三个老师投票的概率", f"{learned['update']} 次更新，约 {learned['launched'] / 1e4:.1f} 万局"], "--s7")]
    boxes += [(x, 300, 260, 88, name, says, c) for x, name, says, c in three]
    boxes += [(160, 468, 540, 88, "合起来", ["每走一步，三个流派各估一次：照我的打法走下去，通关机会多大", "谁估得高就听谁的，路上可以再换", "换过去要多估多少，用调试开局定好再考试"], "--s3")]
    arrows = [[(140, 86), (140, 120), (330, 120), (330, 154)], [(430, 86), (430, 154)], [(720, 86), (720, 120), (530, 120), (530, 154)]]
    arrows += [[(330, 224), (330, 262), (140, 262), (140, 300)], [(430, 224), (430, 300)], [(530, 224), (530, 262), (720, 262), (720, 300)]]
    arrows += [[(140, 388), (140, 428), (330, 428), (330, 468)], [(430, 388), (430, 468)], [(720, 388), (720, 428), (530, 428), (530, 468)]]
    notes = [(10, 18, "第一步：教"), (10, 254, "第二步：分开练"), (10, 452, "第三步：合")]
    return f"""
<h2 id="plan">这次怎么练的</h2>
{figure("三步", f"每个网络分出牌和商店两部分，图上合画成一个。第二步每个流派练 {times} 次更新，整套重复三次，每次的牌局都不一样。", diagram(boxes, arrows, notes, 566, "教一个网络，分三个流派练，再合起来"))}
<p>练习场次从真实牌局的半路开始。主力流派一批里有 1,600 场从 Boss 门口开打，400 场从底注开头打到这个底注的 Boss，60 场是牌组里已经有几张蓝封的。Boss 是换上去的，越难的、手法越没学好的抽到得越多。每批的整局里，有 40 局（主力流派）或 60 局（另外两个）开局就送一副改过的牌组，和上一阶段一样。</p>
"""


def leaders(ante=5):
    """合起来的策略，按这个底注里谁拿主意最多，把局分成三堆：{流派: (几局, {家底: 平均})}。家底是这个底注开头的。"""
    out = {}
    for p in test.PARTS:
        f = LAB / f"rows-c10-join-{p}.npz"
        if not f.exists():
            return {}
        rows_, x = np.load(f)["x"], np.load(test.path("turns", p))["x"]
        home = {int(r[C["game"]]): r for r in opening(rows_, ante)}
        x = x[x[:, 2] == ante]
        votes = np.zeros((x[:, 0].max() + 1, 3), int)
        np.add.at(votes, (x[:, 0], x[:, 3]), 1)
        for g, r in home.items():
            if g < len(votes) and votes[g].any():
                out.setdefault(test.SCHOOL_TAGS[votes[g].argmax()], []).append(r)
    what = {"顺子几级": "lv Straight", "同花几级": "lv Flush", "葫芦几级": "lv Full House", "四条几级": "lv Four of a Kind", "最多的花色占几成": "suit", "同一个点数最多几张": "rank", "叠了两种以上强化的牌几张": "stacked", "蓝封几张": "nblue"}
    return {k: (len(v), {zh: np.mean([r[C[c]] for r in v]) for zh, c in what.items()}) for k, v in out.items()}


def scale_part(small):
    """有超强牌的局面里，差距才大过误差；校准三把尺子以后再选，也没有更好。scale2.py 算的。"""
    f = LAB / "scale-exam.json"
    if not f.exists():
        return ""
    x = json.loads(f.read_text())
    bias, pick = x["bias"], x["pick"]["合计"]
    main, same = bias["strong main"], bias["strong same"]
    return f"""<p>考场里手里有超强牌的局面就不一样：同点数流平均比主力流派多估 {same[0] - main[0]:.2f}，是普通开局里换人时的 {(same[0] - main[0]) / small:.0f} 倍多，换过去也真的赚到了。我还试过先按考场的成绩把三个流派的估价校准，再比大小：在考场的局面里一开始就选定一个流派，平均得 {pick["校准以后选"]:.3f}，不校准是 {pick["照估价选"]:.3f}，一直用主力流派是 {pick["一直主力"]:.3f}。所以问题不在尺子偏了多少，而在普通开局里很少有别的流派真的更强的局面。</p>"""


def switch_part():
    """换过流派的局，和主力流派打同一个开局比，再看换的那一刻各估多少。switch.py、weak.py 算的。"""
    f = [LAB / "switch.json", LAB / "weak.json"]
    if not all(k.exists() for k in f):
        return ""
    won, said = (json.loads(k.read_text()) for k in f)
    pairs = [("同花流", "flush"), ("同点数流", "same")]
    rows_ = []
    for zh, t in pairs:
        v, w = won[f"先换到{zh}"], said[f"换到{zh}"]
        rows_.append([f"先换到{zh}", f"{v['n']:,}", f"{w['main']:.2f}", f"{w[t]:.2f}", f"{w['real-main']:.2f}", f"{w['real-join']:.2f}", f"{pct(v['main'], 1)} → {pct(v['main'] + v['win'][0], 1)}", minus(f"{100 * v['win'][0]:+.1f} ±{100 * v['noise']:.1f}")])
    more = [said[f"换到{zh}"][t] - said[f"换到{zh}"]["main"] for zh, t in pairs]
    low = [said[f"换到{zh}"]["real-main"] - said[f"换到{zh}"]["main"] for zh, _ in pairs]
    between = lambda v: f"{min(v):.2f}" if f"{min(v):.2f}" == f"{max(v):.2f}" else f"{min(v):.2f} 到 {max(v):.2f}"
    return f"""
<h3>换得对不对</h3>
<p>合起来的策略和主力流派打的是同一批开局，第一次换人之前每一步都一样，所以差别只来自换人。{100 - 100 * sum(won[f"先换到{zh}"]["share"] for zh, _ in pairs):.0f}% 的局从头到尾没换过。估价满分是 1，按打过的底注加权，越后面的底注占得越多。</p>
{table(["", "几局", "换的那一刻，主力估", "它估", "不换，实际", "换了，实际", "通关率，不换 → 换", "差几个百分点"], rows_)}
<p><b>普通开局里，换人的理由比估价的误差还小。</b>换的那一刻，别的流派平均只多估 {between(more)}；可是主力流派给自己的估价，本来就比实际低 {between(low)}。这样换人差不多是碰运气，没赚也没怎么亏。换人要多估多少才算数，试过 0、0.02、0.05 三种，在调试开局上分不出高下。</p>
{scale_part(max(more))}
"""


def turns_part():
    """合起来以后，每一步听了哪个流派的，和成绩里的是同一批牌局。"""
    f = [test.path("turns", p) for p in test.PARTS]
    if not all(x.exists() for x in f):
        return ""
    data = [(d["x"], d["stage"]) for d in map(np.load, f)]
    names = [NAMES[t] for t in test.SCHOOL_TAGS]
    share = {a: np.mean([[(x[x[:, 2] == a, 3] == k).mean() for k in range(3)] for x, _ in data], 0) for a in ANTES}
    chart = stack([(f"第 {a} 底注", share[a].tolist(), []) for a in ANTES], [(n, f"var({c})", "#fff") for n, c in names], "每个底注里听了哪个流派的", left=90)

    def games(x, stage):
        """每局：别的流派各拿过几成主意，换过几次；分开看通关的和没通关的。"""
        out, x = [], x[np.argsort(x[:, 0], kind="stable")]  # 同一局里仍按先后排
        for g, who in enumerate(np.split(x[:, 3], np.searchsorted(x[:, 0], np.arange(1, len(stage))))):
            out.append([(who == 1).mean(), (who == 2).mean(), (np.diff(who) != 0).sum(), np.bincount(who, minlength=3).argmax(), stage[g] == 24])
        return np.array(out)

    y = np.concatenate([games(*d) for d in data])
    lead = [((y[:, 3] == k).mean(), y[y[:, 3] == k, 4].mean() if (y[:, 3] == k).any() else 0) for k in range(3)]
    at = leaders()
    who = [t for t in test.SCHOOL_TAGS if t in at]
    form = lambda k, v: pct(v) if "几成" in k else f"{v:.1f}"
    home = ("<h3>听谁的，跟手里的牌对不对得上</h3><p><b>对得上。</b>" + f"听同花流最多的局，同花平均 {at['flush'][1]['同花几级']:.1f} 级、顺子 {at['flush'][1]['顺子几级']:.1f} 级；听主力流派最多的，顺子 {at['main'][1]['顺子几级']:.1f} 级、同花 {at['main'][1]['同花几级']:.1f} 级。第 5 底注里谁拿主意最多，就归到谁那一列，下面是这些局在第 5 底注开头的家底：</p>" + table(["", *(NAMES[t][0] for t in who)], [["几局", *(f"{at[t][0]:,}" for t in who)], *([k, *(form(k, at[t][1][k]) for t in who)] for k in next(iter(at.values()))[1])])) if at else ""
    return f"""
<h2 id="turns">合起来以后，什么时候听谁的</h2>
{figure("每个底注里，每一步听了哪个流派的", f"上面成绩里的那 {len(y):,} 局，三次训练的平均。", chart, table(["", *(n for n, _ in names)], [[f"第 {a} 底注", *(pct(v) for v in share[a])] for a in ANTES]), legend(names))}
<p>一局里平均换 {y[:, 2].mean():.0f} 次。{pct(lead[0][0])} 的局里主力流派拿主意最多，{pct(lead[1][0])} 是同花流，同点数流不到 1%。</p>
{home}
{switch_part()}
"""


def verdict():
    """开头的几个大数字，和一句一条的结论。数字都从结果里读。"""
    have = {n: np.mean([(v == 24).mean() for v in x]) for n in NAMES if (x := stages(n))}
    if "main" not in have:
        return ""
    note = {"base": "三个老师教出来的一个网络", "main": "接着练，加上 Boss 和蓝封练习。单次训练", "join": "每一步听估价最高的流派。单次训练", "main-mean": "三次训练的参数取平均，还是一个网络", "vote": "三次训练一起投票，要算三遍", "join-mean": "每个流派先取平均，再合起来"}
    items = [(NAMES[n][0], pct(have[n], 1), note[n]) for n in note if n in have]
    grid = tiles([(name, value, f"通关率。{say}") for name, value, say in items]).replace('class="tiles"', 'class="tiles" style="grid-template-columns:repeat(auto-fit,minmax(250px,1fr))"', 1)
    return grid + fewer(have) + conclusion(have)


def fewer(have):
    """取平均和投票只打了一部分开局，同一批上起点是多少，说清楚。"""
    if not {"main-mean", "vote"} <= set(have):
        return ""
    won, _, n = first_games("base", "main", "main-mean")
    return f"<p>前三个各打 {3 * len(stages('main')[0]):,} 局，取平均和投票的打其中 {n:,} 局。同样这 {n:,} 局，起点是 {pct(np.mean(won['base']), 1)}，单次训练的主力流派是 {pct(np.mean(won['main']), 1)}。</p>"


def conclusion(have):
    """一句一条的结论。考场和换 Boss 没打完就先不写。"""
    got, boss, at = examined(), drilled(), LAB / "stars-main.json"
    if not (got and boss and "join" in got and "join" in have):
        return ""
    ci = lambda v, k=1: minus(f"{100 * v[0]:+.{k}f} [{100 * v[1]:+.{k}f}, {100 * v[2]:+.{k}f}]")
    first = {n: cleared(teach.load("first", n))[-2] for n in (teach.TEACHER, teach.WIDE)}
    rate = lambda n, k: np.mean([(x[k] == 24).mean() for x in got[n]])
    flush = beats(got, "flush", "main", "flush")
    grew, tie = against("main", "base"), against("join", "main")
    own = np.array(json.loads(at.read_text())["at"])
    g = seals()
    better = [b for b in boss if b != "全部" and boss[b]["door"][2][1] > 0]
    both = {"join-mean", "main-mean"} <= set(have)
    mean_tie = against("join-mean", "main-mean") if both else None
    soup = examined(("main-mean", "join-mean"), "join-mean")
    mean_strong = beats(soup, "join-mean", "main-mean", "strong") if soup else None
    averaged = "" if not both else f"每个流派先取平均再合，也高过了主力流派（{pct(have['join-mean'], 1)} 对 {pct(have['main-mean'], 1)}，{ci(mean_tie)}）。" if mean_tie[1] > 0 else f"每个流派先取平均再合，结果一样（{pct(have['join-mean'], 1)} 对 {pct(have['main-mean'], 1)}，{ci(mean_tie)}）。"
    held = "" if not soup else f"取平均以后再合，是 {pct(np.mean([(x['strong'] == 24).mean() for x in soup['join-mean']]))} 对 {pct(np.mean([(x['strong'] == 24).mean() for x in soup['main-mean']]))}（{ci(mean_strong)}）。"
    tried = branched()
    alone_ = f"单独让它把正义放到红封牌上也不管用（{minus('{:+.1f} [{:+.1f}, {:+.1f}]'.format(*tried[4]))}），要连着抄几份、换流派一起试。" if tried and tried[4][1] <= 0 else ""
    others = f"它比同花流多通关 {100 * against('join', 'flush')[0]:.0f} 个百分点，比同点数流多 {100 * against('join', 'same')[0]:.0f} 个，" if {"flush", "same"} <= set(have) else ""
    each = "、".join(f"{100 * ((x['strong'] == 24).mean() - (y['strong'] == 24).mean()):.1f}" for x, y in zip(got["join"], got["main"]))
    top = []
    if {"main-mean", "vote"} <= set(have):
        won, gap, n = first_games("base", "main", "main-mean", "vote")
        rate_ = lambda k: pct(np.mean(won[k]), 1)
        top = [f"<b>最大的收获：三次训练合成一个，比哪一次都强。</b>单次训练接着练，和起点分不出高下（{ci(grew)} 个百分点）。把三份参数直接取平均，还是一个网络，通关 {rate_('main-mean')}，同一批开局上起点是 {rate_('base')}，多 {ci(gap('main-mean', 'base'))}；三个投票是 {rate_('vote')}。"]
    says = [
        *top,
        f"<b>一个大网络能顶三个小的。</b>上一阶段单个策略通关 15% 到 17%，三个一起投票 {pct(first[teach.TEACHER], 1)}。把投票教给一个 108 万参数的网络，一个就有 {pct(first[teach.WIDE], 1)}。它就是这次的起点。",
        f"<b>同点数流练出来了，按局面选也有用。</b>手里有超强的牌、已经抄了几份时，合起来通关 {pct(rate('join', 'strong'))}，只用主力流派 {pct(rate('main', 'strong'))}，三次训练都更高（{each} 个百分点）。{held}",
        f"<b>但普通开局里，合起来只和主力流派打平</b>（{ci(tie)}）。{others}你要的“高过每个流派”只差主力流派这一个。{averaged}原因是这种强牌太少：走到第 8 底注的局，只有 {pct(own[8, 1] / own[8, 0])} 有一张翻 4 倍的。{alone_}",
        f"<b>同花流没有练好。</b>在最适合同花的局面里，它和主力流派比是 {ci(flush)} 个百分点。主力流派本来就会打同花，不用单独练。",
        f"<b>Boss 专项练习只对{'、'.join(map(boss_name, better))}有用</b>，过关率从 {pct(boss['bl_serpent']['door'][0])} 到 {pct(boss['bl_serpent']['door'][1])}。三次取平均以后再看，还是这样。眼睛和燧石的手法有余地，但各练了三万多场也没学到。",
        f"<b>等级低，是蓝封来得太少，不是不会用。</b>开局送 2 张、4 张，通关率从 {pct(np.mean([v[0] for v in g[0]]))} 升到 {pct(np.mean([v[0] for v in g[2]]))}、{pct(np.mean([v[0] for v in g[4]]))}。{forced()}",
    ]
    return "<h2>结论</h2>\n<ul>" + "".join(f"<li>{x}</li>" for x in says) + '</ul>\n<p>方括号里是 95% 区间，下同。下一步怎么做，见<a href="#next">最后的建议</a>。</p>'


PARTS = (
    ("claims", "大佬和你说的，数据怎么看", claims_part), ("plan", "这次怎么练的", plan_part), ("score", "成绩", scores_part), ("teach", "一个大模型，还是几个小模型", teach_part), ("exam", "条件已经成立时，流派练得怎么样", exam_part),
    ("turns", "合起来以后，什么时候听谁的", turns_part), ("after", "Boss 专项练习有没有用", after_part), ("play", "打法变了多少", play_part), ("boss", "Boss 难在哪", boss_part), ("", "", serpent_part), ("school", "同花为什么弱，葫芦和四条值不值得练", school_part),
    ("seal", "牌型等级和蓝色蜡封", seal_part), ("thin", "删牌", thin_part), ("value", "我怎么看价值头", value_part), ("next", "下一步，我的建议", next_part), ("learn", "从这些实验里能学到什么", lesson_part), ("how", "数字怎么来的", how_part),
)  # fmt: skip


def body():
    """各节，连同开头的目录。还没有数据的节是空的，目录里也不列。"""
    made = [(k, zh, part()) for k, zh, part in PARTS]
    toc = '<ol class="toc">' + "".join(f'<li><a href="#{k}">{zh}</a></li>' for k, zh, html in made if k and html) + "</ol>"
    return verdict() + toc + "".join(html for *_, html in made)


def main():
    print("写好", reports.save("schools", page(TITLE, f"<h1>{TITLE}</h1>\n{body()}")))


if __name__ == "__main__":
    main()
