"""画策略的结构：三条训练的线、一个策略里的两个网络、每个网络里面、投票怎么接、投票的一步。全是 SVG，参数个数从真的网络里数。

    python -m training.reporting.sketch 输出.html   # 只画图，单独看一眼排版

尺寸都按 860 宽写死，字号 13，一个汉字约 13 宽。颜色：三个策略 --s3、--s4、--s5，投票用墨色，和 charts 的 CSS 配套。
"""

import sys
from html import escape

from .charts import _svg, page

W = 860
WHO = ("策略一", "策略二", "策略三")
TINT = ("--s3", "--s4", "--s5")
STAGES = (("第一个盲注", "热身"), ("前两个底注", "只练出牌"), ("加商店", "网络"), ("加塔罗牌", ""), ("目标改成", "第 8 底注"), ("加标准包", "幻灵包"), ("改造牌组", "蓝封"), ("加优惠券", "跳盲"), ("这一阶段", "多打普通局"))
HEAD = '<defs><marker id="end" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="var(--soft)"/></marker></defs>'


def text(x, y, s, at="start", kind="", size=0):
    style = f' style="font-size:{size}px"' if size else ""
    return f'<text x="{x}" y="{y}" text-anchor="{at}"{f" class={chr(34)}{kind}{chr(34)}" if kind else ""}{style}>{escape(s)}</text>'


def box(x, y, w, h, title, rows=(), color="--axis"):
    """带色条的方框，标题一行，说明几行。"""
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="var(--wash)" stroke="var(--line)"/><path d="M{x + 4},{y + 10}v{h - 20}" stroke="var({color})" stroke-width="3" stroke-linecap="round"/>'
    return out + text(x + 14, y + 22, title, kind="v") + "".join(text(x + 14, y + 42 + 18 * i, r) for i, r in enumerate(rows))


def arrow(*points, both=False):
    path = " ".join(f"{x},{y}" for x, y in points)
    return f'<polyline points="{path}" fill="none" stroke="var(--soft)" stroke-width="1.5" stroke-linejoin="round" marker-end="url(#end)"{" marker-start=" + chr(34) + "url(#end)" + chr(34) if both else ""}/>'


def lanes():
    """三个策略各是哪一路练出来的：三条不相交的线，只在评估时汇到一起。"""
    x, y, out = lambda i: 118 + 68 * i, (92, 134, 176), [HEAD]
    for i, (a, b) in enumerate(STAGES):
        out += [text(x(i), 26, a, "middle", size=12), text(x(i), 42, b, "middle", size=12), f'<line x1="{x(i)}" x2="{x(i)}" y1="56" y2="196" stroke="var(--grid)"/>']
    for k, (name, color) in enumerate(zip(WHO, TINT)):
        out.append(text(0, y[k] + 5, name, kind="v"))
        out.append(f'<line x1="{x(0)}" x2="{x(8)}" y1="{y[k]}" y2="{y[k]}" stroke="var({color})" stroke-width="2"/>')
        out += [f'<circle cx="{x(i)}" cy="{y[k]}" r="7" fill="var({color})" stroke="var(--card)" stroke-width="2"/>' for i in range(9)]
        out.append(arrow((x(8) + 12, y[k]), (x(8) + 26, y[k]), (x(8) + 40, 134 + (k - 1) * 14)))
    out.append(box(x(8) + 42, 92, 158, 84, "三个一起投票", ("只在打牌时才碰头", "不再改任何参数"), "--ink"))
    out.append(text(0, 222, "每个圆点是一次训练，接着左边那个圆点的参数往下练。三条线从各自的随机数开始，参数、样本、随机数从来没有交换过。"))
    return _svg(W, 232, "".join(out), "三个策略各自的训练过程")


def policy(n):
    """一个策略 = 两个网络。n 是各部分的参数个数，见 count。"""
    out = [HEAD, box(0, 96, 168, 122, "看得见的局面", ("手牌、牌库还剩什么", "牌型等级、钱、目标分", "Boss、跳盲标签", "货架、卡包、优惠券"))]
    out += [box(300, 10, 250, 104, f"出牌网络，{n['play'] / 1e4:.1f} 万个参数", ("在盲注里用", "出哪几张、弃哪几张、", "要不要用手里的塔罗牌")), box(300, 196, 250, 104, f"商店网络，{n['shop'] / 1e4:.1f} 万个参数", ("选盲注、逛店、拆包时用", "买、开包、刷新、卖、跳过、", "离店，一共 20 格里选 1 格"))]
    out += [box(682, 10, 178, 104, "做一个动作", ("出 218 种 + 弃 218 种", "+ 用掉两种塔罗牌", "取概率最大的")), box(682, 196, 178, 104, "做一个动作", ("能选的格子里", "取概率最大的"))]
    out += [arrow((170, 130), (236, 62), (298, 62)), arrow((170, 184), (236, 248), (298, 248)), arrow((552, 62), (680, 62)), arrow((552, 248), (680, 248)), arrow((426, 116), (426, 194))]
    out += [text(436, 150, "往后看一步：包里每张塔罗牌用在哪几张上最好，"), text(436, 168, "用完以后值多少，由出牌网络的价值头来估")]
    return _svg(W, 310, "".join(out), "一个策略里的两个网络")


def inside_play(n):
    """出牌网络里面。"""
    out = [HEAD]
    rows = [("每种选法，55 个数", "什么牌型、多少分、补到的机会……"), ("手里的牌，8 张（最多 12）", "每张 66 个数：花色、点数、强化……"), ("没见过的牌、弃牌堆", "每堆最多 90 张，每张 66 个数"), ("局面，197 个数", "等级、钱、目标分、Boss、优惠券……")]
    out += [box(0, y, 246, 58, a, (b,)) for y, (a, b) in zip((8, 96, 168, 256), rows)]
    out.append(box(286, 120, 176, 76, f"看牌，{n['play.card']:,}", ("每张牌变成 64 个数，", "所有牌共用同一套")))
    out.append(box(286, 238, 176, 94, f"看局面，{n['play.trunk']:,}", ("手牌、牌库、弃牌堆", "各加成一份，连同局面，", "压成 64 个数的摘要")))
    out.append(box(530, 8, 330, 96, f"给每种选法打分，{n['play.pick']:,}", ("选中的牌之和 + 留下的牌之和 + 摘要", "+ 这种选法的 55 个数 → 一个分数", "出牌、弃牌各 218 种，分别换算成概率")))
    out.append(box(530, 134, 330, 78, f"出牌、弃牌，还是用塔罗牌，{n['play.kind']:,}", ("看摘要，加上两类选法各自最好、平均的样子", "先定大类，再在大类里挑选法")))
    out.append(box(530, 242, 330, 78, f"价值头，{n['play.far']:,}", ("打过第 1 到第 8 底注 Boss 各有多大机会，", "乘上奖励曲线给每个底注的分，加起来")))
    out += [arrow((248, 37), (528, 37)), arrow((248, 125), (266, 125), (266, 148), (284, 148)), arrow((248, 197), (266, 197), (266, 170), (284, 170)), arrow((248, 285), (284, 285)), arrow((374, 198), (374, 236))]
    out += [arrow((464, 158), (488, 158), (488, 66), (528, 66)), arrow((464, 285), (508, 285), (508, 90), (528, 90)), arrow((508, 173), (528, 173)), arrow((464, 285), (528, 285)), arrow((695, 106), (695, 132))]
    return _svg(W, 338, "".join(out), "出牌网络里面")


def voting():
    """投票怎么接起来：同一个局面交给三个策略，各打各的分，平均以后做最高的那个。"""
    out = [HEAD, box(0, 86, 150, 78, "同一个局面", ("三个策略看到的", "一模一样"))]
    for k, name in enumerate(WHO):
        y = 8 + 82 * k
        out += [box(200, y, 262, 68, name, ("盲注里用它的出牌网络，", "别的时候用它的商店网络"), TINT[k]), arrow((152, 125), (176, 125), (176, y + 34), (198, y + 34)), arrow((464, y + 34), (490, y + 34), (490, 125), (514, 125))]
    out += [box(516, 68, 178, 114, "平均", ("每个做法有三个概率，", "取对数再平均", "只要有一个说绝不行，", "这个做法就很难当选")), box(738, 86, 122, 78, "做一件事", ("平均以后", "最高的那个"), "--ink"), arrow((696, 125), (736, 125))]
    out += [arrow((799, 166), (799, 276), (75, 276), (75, 166)), text(331, 268, "走到下一个局面，再来一遍", "middle")]
    return _svg(W, 284, "".join(out), "投票怎么接起来")


def inside_shop(n):
    """商店网络里面。"""
    out = [HEAD]
    rows = [("能选的东西，最多 20 格", "每格 170 个数：是什么、多少钱、等级……"), ("整副牌，最多 90 张", "每张 66 个数"), ("局面，300 个数", "钱、等级、Boss、标签、已有的券……")]
    out += [box(0, y, 270, 58, a, (b,)) for y, (a, b) in zip((8, 88, 168), rows)]
    out += [box(310, 8, 176, 58, f"看选项，{n['shop.item']:,}", ("每格变成 64 个数",)), box(310, 88, 176, 58, f"看牌，{n['shop.card']:,}", ("每张 64 个数，加起来",)), box(310, 168, 176, 76, f"看局面，{n['shop.trunk']:,}", ("连同上面两份，压成", "64 个数的摘要"))]
    out += [box(546, 8, 314, 78, f"给每一格打分，{n['shop.pick']:,}", ("这一格的 64 个数 + 摘要 → 一个分数，", "能选的格子之间换算成概率")), box(546, 166, 314, 78, f"价值头，{n['shop.far']:,}", ("打过第 1 到第 8 底注 Boss 各有多大机会，", "乘上奖励曲线的分。训练时用，打牌时不用"))]
    out += [arrow((272, 37), (308, 37)), arrow((272, 117), (308, 117)), arrow((272, 197), (308, 197)), arrow((488, 37), (544, 37)), arrow((398, 148), (398, 166)), arrow((488, 206), (544, 206)), arrow((488, 190), (520, 190), (520, 62), (544, 62))]
    out.append(arrow((488, 52), (500, 52), (500, 178), (488, 178)))
    return _svg(W, 254, "".join(out), "商店网络里面")


def ballot(rows, pick, heads=WHO):
    """投票的一步。rows: (选项, 三个策略各给多少概率, 平均以后)；pick 是选中的第几行。"""
    left, wide, step, out = 236, 142, 40, []
    x = lambda k: left + k * (wide + 14)
    for k, name in enumerate((*heads, "平均以后")):
        out.append(text(x(k), 16, name, kind="v"))
    for i, (name, odds, mean) in enumerate(rows):
        y = 30 + i * step
        if i == pick:
            out.append(f'<rect x="0" y="{y}" width="{W}" height="{step - 4}" rx="6" fill="var(--wash)"/>')
        out.append(text(10, y + 23, name, kind="v" if i == pick else "n"))
        for k, p in enumerate((*odds, mean)):
            long, color = max(p * (wide - 46), 1.5), (*TINT, "--ink")[k]
            best = p == max(r[1][k] if k < 3 else r[2] for r in rows)
            out.append(f'<rect x="{x(k)}" y="{y + 11}" width="{long:.1f}" height="14" rx="3" fill="var({color})"/>' + text(f"{x(k) + long + 7:.1f}", y + 23, f"{p:.0%}", kind="v" if best else ""))
    return _svg(W, 34 + step * len(rows), "".join(out), "投票的一步")


def count(play, shop):
    """两个网络各部分有几个参数。旧策略留下、现在不用的 value 头也算在总数里。"""
    part = lambda net, *names: sum(p.numel() for k, p in net.named_parameters() if k.split(".")[0] in names)
    whole = lambda net: sum(p.numel() for p in net.parameters())
    return {
        "play": whole(play), "shop": whole(shop), "play.card": part(play, "card"), "play.trunk": part(play, "trunk"), "play.far": part(play, "far"), "play.kind": part(play, "kind", "use"),
        "play.pick": part(play, "taken", "kept", "state", "feat", "action_type", "mid", "sub"), "shop.item": part(shop, "item"), "shop.card": part(shop, "card"), "shop.trunk": part(shop, "trunk"),
        "shop.far": part(shop, "far"), "shop.pick": part(shop, "score", "fresh", "novel", "start", "begin"),
    }  # fmt: skip


def main():
    from ..replay import network, store
    from ..studies.ballots import RUNS

    n = count(network(RUNS[111]), store(RUNS[111], raw=True))
    demo = ballot([("开天体包", (0.05, 0.96, 0.38), 0.85), ("开塔罗包", (0.37, 0.04, 0.0), 0.13), ("离店", (0.0, 0.0, 0.62), 0.02)], 0)
    body = "".join(f"<figure><div class='plot'>{x}</div></figure>" for x in (lanes(), policy(n), inside_play(n), inside_shop(n), voting(), demo))
    open(sys.argv[1], "w").write(page("结构图", body))
    print(n)


if __name__ == "__main__":
    main()
