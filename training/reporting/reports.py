"""所有报告的次序：编号、写好的时间、题目、想弄清什么、一句话结论。文件名、目录页、每页顶上的“上一份、下一份”都从这张表来。

    python -m training.reporting.reports        # 重写目录页，把第 1、2 份从 Markdown 排成网页，给每份换上新的导航条。不重算任何数

报告都在 data/training/reports/ 里，按编号排，从 00-目录.html 看起。报告脚本用 save(短名, 网页) 存，不自己写文件名。
要加一份：在 REPORTS 末尾加一行，编号就是它排第几。
"""

import re
from html import escape
from typing import NamedTuple

from ..ante_two import DATA
from .charts import bars, figure, fold, page, table

FOLDER, INDEX = DATA / "reports", "00-目录.html"


class Report(NamedTuple):
    key: str  # 脚本里用的短名
    title: str  # 文件名里的题目
    when: str  # 写好的时间
    asked: str
    found: str
    old: str  # 整理之前的文件名
    more: tuple = ()  # 附带的文件：(短名, 题目, 旧文件名)


REPORTS = (
    Report("one", "第一底注，只学打牌", "2026-12-25 22:43", "从零开始学打牌，学不学得会？", "先单独练第一个小盲，再练整个底注，过第一底注 87%，比手写规则高 17 个百分点。一上来就练整个底注，一局都赢不了。", "ante_one_report.md、ante_one_confirm.md"),
    Report("two", "第二底注，商店按固定规则", "2026-12-26 00:41", "商店按固定规则买星球，只练打牌，能过多少第二底注？", "过第二底注 58.5%，练之前是 49%。", "ante_two_confirm.md"),
    Report("joint", "出牌和商店一起训练", "2026-12-26 03:49", "商店也让它自己学，两个网络要不要一起练？", "过第二底注 58.6% → 72.7%，主要来自商店。冻结打牌、只练商店，只差 1.4 个百分点。", "joint_report.html"),
    Report("tarot", "加上塔罗牌", "2026-12-26 09:07", "塔罗牌能让它变强多少？会不会自己挑时机和目标？", "过第二底注 72.4% → 86.1%。同样多练、但不给塔罗牌，没有长进。", "tarot_report.html"),
    Report("full", "直接冲第八底注", "2026-12-26 19:11", "跳过一步步推进，直接练完整的八个底注，行不行？", "行，每过一个底注都给分就能学。平均过 2.33 → 3.14 个底注，学会了存钱。通关 0.3%。", "full_report.html"),
    Report("deck", "改造牌组和蓝色蜡封", "2026-12-27 05:50", "加上标准包、幻灵牌和蓝封，它会不会系统地改牌组？", "通关 0.3% → 5.1%。蓝封会用了，复制学会了一大半；持续改花色、改点数、删牌都没学到。", "deck_report.html", (("watch", "六局回放", "watch.html"),)),
    Report("plans", "持续改造和 Transformer", "2026-12-27 17:24", "规定它一路改牌组，划不划算？换成 Transformer 会不会更好？", "通关 5.2% → 13.0%，全部来自新放开的优惠券和跳盲。规定它改牌反而过得更少；Transformer 少过 0.23 个底注。", "plans_report.html"),
    Report("curve", "奖励曲线和三个策略投票", "2026-12-27 22:31", "多练、后期给分更重、三个策略投票，哪样涨得多？", "投票涨得最多：通关 14.4% → 20.7%，15.0% → 22.1%。多练、换曲线，通关率都看不出差别。", "curve_report.html"),
    Report("styles", "打法统计，两条曲线、投票、通关牌组", "2026-12-28 01:12", "两条奖励曲线各教会了什么打法？投票为什么变强？通关的牌组改成了什么样？", "没有新训练。1.5 倍曲线攒的家底更好，值 2.8 个百分点；投票能否决一个策略的怪主意；顺子会删两端，只是删得少。", "styles_report.html"),
    Report("schools", "三个流派分开练再合起来", "2026-12-28 13:03", "顺子、同花、同点数分开练，再合起来，会不会更强？Boss 专门练有没有用？", "同一件事练三次、参数取平均，通关 23.5% → 27.8%，投票 30.0%。合流派只在有超强牌的局面里多 7 个百分点。", "schools_report.html"),
    Report("answers", "逐条回答，流派、合并、Boss、奖励", "2026-12-28 15:18", "几种合并的区别在哪？Boss 为什么没练出来？奖励要不要全给 Boss？", "没有新训练。取平均能抵消单次训练的运气；价值头看低了手里拿着的牌；奖励本来就全在 Boss 上。", "answers_report.html"),
    Report("next", "先贴再抄、策略份数、接下来怎么迭代", "2026-12-28 21:22", "先贴玻璃再用死神抄，它会不会？拆包时用手里的牌加上以后，它学不学得会？按过关率的倒数给 Boss 加权好不好？5 个、7 个策略好不好？以后怎么迭代？", "没有新训练。拆包时用手里的牌已经加上：没练过就会用，通关率不变，但正义碰上死神时六成不会先贴，原因见第 13 份。Boss 的奖励不要按倒数加权，会教它不去重抽最难的 Boss；抽样上次已经偏过，没练出来。五个、七个策略只多 1 到 2 个百分点；商店里 86 类做法硬换一次，没有一类更好。文末有给第一次看的人的说明。", ""),
    Report("audit", "外部审计之后，逐条查过", "2026-12-29 00:48", "外部审计说的对不对？最后一家店还能不能多赢？先贴再抄为什么学不会？隔得远的功劳丢了多少？", "没有训练。最值钱的一条：槽满了又留着蓝封时，先用掉一张塔罗牌再出牌，这种局面多通关 5.3 个百分点，摊到每局 +0.63。最后一家店接着买、不卖，摊到每局 +0.26，是审计量到的三分之一。先贴再抄学不会，是因为估价只看一步；改成看两步，没有训练，第一步会变的局面就多通关 2.8。λ=0.9 没有弄丢多少塔罗牌的功劳，但起点的价值头低估了 3.7，让离店占便宜，开练前先校准。换 8,192 个没用过的开局，投票 28.2%，取平均 27.0%。", ""),
    Report("version", "第一版总结，通关率从哪来", "2026-12-29 10:22", "胜率提到现在，贡献最大的逻辑是什么？还输在哪，下一版从哪里找？", "第一版通关 28.5%，在没用过的开局上量的，比开练之前多 1.9 个百分点。现在靠主力牌型的等级得分，占七成；一路上涨的部分，近一半来自玻璃牌和钢铁牌；拿走一样再打，星球牌、塔罗牌最伤，单张里隐者最伤。训练上最管用的是放开更多动作、开头示范，和把几次训练合成一个。输得最多的是第 3 到第 5 底注。前期的钱最值钱，开局多 10 元就多通关 20 个百分点，但还没找到多挣的办法。", ""),
    Report("merge", "出牌和商店合成一个网络", "2026-12-29 17:00", "槽位由两个网络分着管，是不是在拖后腿？合成一个网络，会不会更强？", "会。通关 29.4% → 32.7%（+3.4 ±1.3），同样再练一轮、但还是两个网络的只有 28.3%。涨幅的四分之三在第 4 到第 8 底注的 Boss 战上，家底差不多，是同样的牌打得更好。同一张牌在店门两边的估价靠拢了，三次训练学到的东西也一致得多；没有压力时强牌更舍得留，幅度还不大。网络合并、整局连成一条线算功劳、盲注里的新动作是一起改的，分不出各占多少。", ""),
    Report("final", "最后一次训练，只奖励通关", "2026-12-29 22:05", "动作全部放开、只奖励通关、先教会天文台，最后再练一次，能到多少？", "没用过的 8,192 个开局，通关 32.4% → 37.7%（+5.4 ±1.3）。过前几个底注的反而少了，涨的在第 6 到第 8 底注的 Boss：只有通关给分，它学会了用前期换后期。先贴再抄自己回来了；先腾槽更像取舍，不像忘了；天文台会买，还不会占满槽位；通关的局 93% 靠顺子。几样是一起改的，分不出各占多少。", ""),
)  # fmt: skip
SCORES = (  # 目录页的图：哪份报告、名字、通关率、颜色
    ("full", "直接冲第八底注", 0.0033, "--s1"), ("deck", "改造牌组", 0.0506, "--s1"), ("plans", "优惠券和跳盲", 0.130, "--s1"), ("curve", "换奖励曲线", 0.152, "--s1"), ("curve", "三个策略投票", 0.221, "--s2"),
    ("schools", "三次训练取平均", 0.278, "--s1"), ("schools", "三次训练投票", 0.3001, "--s2"),
    ("audit", "取平均，换新开局", 0.2701, "--s1"), ("audit", "投票，换新开局", 0.2822, "--s2"),
    ("version", "第一版，取平均", 0.2854, "--s1"), ("version", "第一版，投票", 0.2909, "--s2"),
    ("merge", "合成一个，取平均", 0.3274, "--s1"),
    ("final", "最终版，换新开局", 0.3773, "--s1"),
)  # fmt: skip
TICKS = (0, 0.1, 0.2, 0.3, 0.4)
number = {r.key: i + 1 for i, r in enumerate(REPORTS)}


def name(key):
    """短名 → 文件名。附件跟着它那份报告的编号。"""
    for i, r in enumerate(REPORTS, 1):
        if r.key == key:
            return f"{i:02d}-{r.title}.html".replace(" ", "")  # 文件名里不留空格
        for k, title, _ in r.more:
            if k == key:
                return f"{i:02d}-附-{title}.html"
    raise KeyError(key)


def path(key):
    return FOLDER / name(key)


MARK = re.compile(r"<!--导航-->.*?<!--导航完-->\n?", re.S)
STYLE = "display:flex;flex-wrap:wrap;gap:4px 18px;align-items:baseline;font-size:14px;color:var(--soft,#777);border-bottom:1px solid var(--line,#ddd);padding:0 0 10px;margin:0 0 24px"


def bar(i, key):
    """第 i 份报告顶上的导航条。key 是附件的话，写明是谁的附件。"""
    link = lambda j, text: f'<a href="{escape(name(REPORTS[j - 1].key))}">{text}</a>' if 1 <= j <= len(REPORTS) and path(REPORTS[j - 1].key).exists() else ""
    r = REPORTS[i - 1]
    more = f'<a href="{escape(name(r.key))}">{r.title}</a>' if key != r.key else " ".join(f'<a href="{escape(name(k))}">附：{t}</a>' for k, t, _ in r.more)
    before, after = link(i - 1, f"← {i - 1:02d} {REPORTS[i - 2].title}"), link(i + 1, f"{i + 1:02d} {REPORTS[i].title} →" if i < len(REPORTS) else "")
    return f'<!--导航--><nav style="{STYLE}"><a href="{INDEX}">目录</a><b style="color:var(--ink,#222)">第 {i} 份{"的附件" * (key != r.key)}</b><span>{r.when}</span>{more}{before}{after}</nav><!--导航完-->\n'


def dressed(text, nav):
    """把导航条放到正文最前面，旧的先去掉。"""
    text = MARK.sub("", text)
    at = re.search(r'<main>\n?|<div class="all">\n?', text).end()
    return text[:at] + nav + text[at:]


def save(key, text):
    """报告脚本都用它存。返回存在哪里。"""
    FOLDER.mkdir(parents=True, exist_ok=True)
    path(key).write_text(text)
    refresh()
    return path(key)


def refresh():
    """每份换上新的导航条，重写目录页。"""
    for i, r in enumerate(REPORTS, 1):
        for key in (r.key, *(k for k, *_ in r.more)):
            if path(key).exists():
                path(key).write_text(dressed(path(key).read_text(), bar(i, key)))
    (FOLDER / INDEX).write_text(page("训练报告目录", contents()))


def contents():
    link = lambda i, r: f'<b>{i:02d}</b>&ensp;<a href="{escape(name(r.key))}">{r.title}</a>' + "".join(f'<br><a href="{escape(name(k))}">附：{t}</a>' for k, t, _ in r.more)
    done = [(i, r) for i, r in enumerate(REPORTS, 1) if path(r.key).exists()]
    chart = bars([(f"{number[k]:02d} {zh}", v, c, [(f"{v:.1%}", "通关率")]) for k, zh, v, c in SCORES], 0.42, lambda v: f"{v:.0%}" if v in TICKS else f"{v:.1%}", "通关率", left=190, tick=TICKS)
    old = [[f"{i:02d}", name(k), o] for i, r in done for k, o in ((r.key, r.old), *((k, o) for k, _, o in r.more)) if o]
    return f"""<h1>训练报告目录</h1>
<p class="sub">从上到下就是时间顺序，编号和文件名开头的数字一致。每份报告顶上都有“上一份、下一份”。</p>
{table(["报告", "写好的时间", "想弄清什么", "主要结论"], [[link(i, r), f'<span style="white-space:nowrap">{r.when[5:]}</span>', r.asked, r.found] for i, r in done], True)}
{figure("通关率是怎么涨上来的", "前四份只打到第二底注，没有通关率。蓝色是一个网络自己打，橙色是三个一起投票。不同报告用的开局不同，差一两个百分点不算数。第 13、14 份的几条用的是当时没用过的开局，最可信；第 15 份的是平时考试的开局，第一版在那里是 29.4%。", chart, table(["", "", "通关率"], [[f"{number[k]:02d}", zh, f"{v:.1%}"] for k, zh, v, _ in SCORES]))}
<h2>别的材料</h2>
<ul>
<li>训练更新记录：<code>docs/TRAINING_LOG.md</code>。每次遇到什么瓶颈、怎么解决、学到什么，按次序记，最后复盘看它。</li>
<li>六段回放视频：<code>data/training/replays/</code>，和第 6 份的“六局回放”是同样六局。</li>
<li><a href="../../../docs/report.html">模拟器的验证报告</a>，开始训练之前写的。</li>
</ul>
{fold("整理之前的文件名", table(["", "现在的文件名", "原来的文件名"], old, True))}
"""


# ---------------------------------------------------------------- 第 1、2 份原来是 Markdown，排成一样的网页


def plain(text):
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(text, quote=False))
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)


def from_markdown(text):
    """只认这两份里用到的：标题、表格、列表、段落。大标题去掉。"""
    out, lines = [], text.splitlines()
    while lines:
        x = lines.pop(0)
        if x.startswith("|"):
            rows = [x]
            while lines and lines[0].startswith("|"):
                rows.append(lines.pop(0))
            cells = [[plain(c.strip()) for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows if not re.fullmatch(r"[|:\- ]+", r)]
            out.append(table(cells[0], cells[1:]))
        elif x.startswith("- "):
            items = [x]
            while lines and lines[0].startswith("- "):
                items.append(lines.pop(0))
            out.append("<ul>" + "".join(f"<li>{plain(i[2:])}</li>" for i in items) + "</ul>")
        elif m := re.match(r"(#+) (.*)", x):
            if len(m[1]) > 1:
                out.append(f"<h{len(m[1])}>{plain(m[2])}</h{len(m[1])}>")
        elif x.strip():
            out.append(f"<p>{plain(x)}</p>")
    return "\n".join(out)


def early():
    """第 1、2 份：前面加几句说明，后面是当时的原文。"""
    read = lambda f: (DATA / f).read_text()
    lower = lambda x: re.sub(r"<(/?)h([23])>", lambda m: f"<{m[1]}h{int(m[2]) + 1}>", x)  # 原文的标题都降一级
    one = f"""<h1>第一底注，只学打牌</h1>
<p class="sub">2026-12-25。每局只打第一底注的三个盲注，不买东西。P1 是打过第一底注 Boss 的局数占全部开局的比例。</p>
<ul>
<li><b>学得会，前提是先练一个够得着的小目标。</b>先单独练第一个小盲，过了就给分，再换成整个第一底注：过第一底注 87.3%，手写规则是 69.9%，高 17 个百分点。先练小盲这一段叫“热身”。</li>
<li><b>不热身，一局都赢不了。</b>表里的 W 是先热身的；F 一上来就练整个底注，M 再加上大盲和 Boss 的练习入口，过第一底注都是 0%。乱打的策略从来没赢过，也就从来没收到过“这样打是对的”。</li>
<li><b>热身 2.5 万步还是 5 万步，成绩分不出高下</b>，差 1.4 个百分点，区间含 0。5 万步的训练过程更稳。</li>
</ul>
<p>表里的“初始化 1 到 11”是 11 次独立训练，互不相干，也不合并。下面是当时写的原文，先是确认实验，再是全部训练的汇总。</p>
<h2>确认实验</h2>
{lower(from_markdown(read("ante_one_confirm.md")))}
<h2>全部训练的汇总</h2>
{lower(from_markdown(read("ante_one_report.md")))}"""
    two = f"""<h1>第二底注，商店按固定规则</h1>
<p class="sub">2026-12-26。打到第二底注的 Boss 为止，商店按固定规则买星球牌。P1、P2 是打过第一、第二底注 Boss 的局数占全部开局的比例。</p>
<ul>
<li><b>过第二底注从 49% 涨到 58.5%</b>，四次独立训练都涨了。</li>
<li>第一底注也更稳了，过第一底注 97.8%，因为商店开始买星球牌。</li>
</ul>
<p>下面是当时写的原文。</p>
{from_markdown(read("ante_two_confirm.md"))}"""
    for key, text in (("one", one), ("two", two)):
        FOLDER.mkdir(parents=True, exist_ok=True)
        path(key).write_text(page(REPORTS[number[key] - 1].title, text))


def main():
    early()
    refresh()
    print(f"写好 {FOLDER / INDEX}")


if __name__ == "__main__":
    main()
