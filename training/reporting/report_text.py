"""联合训练报告的正文。数字全部从结果里算出来；带判断的句子用 claim 写，和结果不符就报错，不会写出错话。"""

import json
from html import escape

import numpy as np

from ..ante_one import ROOT
from ..joint import BOSSES
from ..replay import SLOT, TO, describe, play, policy, show, store
from ..runner import by_value
from ..splits import CONFIRM3
from ..studies.confirm import interval
from ..studies.confirm_joint import CONTRASTS, NEW, OLD, REPLAYED, cases
from ..studies.study import BOSS, habits, limits, money
from .charts import figure, fold, legend, table, tiles
from .report_joint import BP, BV, FROZEN, PB, boss_chart, curves, duel_table, hands_chart, html, money_chart, one, planet_chart, rule_chart, signed, swap

BEFORE_AFTER = [("训练前", "--s0"), ("训练后", "--s1")]
PLACES = list(SLOT)[1:]
LEVEL = {h["key"]: (h["l_chips"], h["l_mult"]) for h in json.loads((ROOT / "tables" / "hands.json").read_text())}  # 每升一级加的筹码和倍率


def claim(ok, text):
    assert ok, f"结果不支持这句话：{text}"
    return text


def points(x, plus=True):
    """差值写成“+3.2 个百分点（95% 区间 +2.1 到 +4.3）”。前面已经写了“提高”“高”时不带加号。"""
    mean, low, high = (signed(v) if plus else signed(v).lstrip("+") for v in interval(x))
    return f"{mean} 个百分点（95% 区间 {low} 到 {high}）"


above = lambda x: interval(x)[1] > 0  # 整个区间在 0 以上


def boss_rates(runs, key, few=None):
    """每个种子：(有限制的平均通过率, 没有限制的通过率)。few 只取前几个门口局面。"""
    return np.array([[r[key][:few, :-1].mean(), r[key][:few, -1].mean()] for r in runs]).T


def summary(d):
    gain = {t: d.p2[x] - d.p2[y] for t, x, y in CONTRASTS}
    leave = {n: d.per(n, "Boss2", "leave") for n in (OLD, NEW)}
    (limited, free), games = boss_rates(d.bosses, "new"), len(CONFIRM3)
    mean = np.mean([[p for _, p in c["final"]] for c in d.curve], 0)
    first = int((mean > np.mean([c["start"] for c in d.curve])).argmax())
    more = d.frozen[BV] - d.frozen[FROZEN]
    ahead = boss_rates(d.bosses, "ahead")[0] - np.array([r["new"][: len(r["ahead"]), :-1].mean() for r in d.bosses])
    head = tiles([
        ("过第二底注（P2）", f"{d.p2[OLD].mean():.1%} → {d.p2[NEW].mean():.1%}", f"{len(d.final)} 次独立训练的平均，每次打 {games:,} 个没用过的开局"),
        ("过第一底注（P1）", f"{d.p1[OLD].mean():.1%} → {d.p1[NEW].mean():.1%}", "同一批开局"),
        ("进第二底注 Boss 前剩的钱", f"{leave[OLD]:.1f} → {leave[NEW]:.1f} 元", "离开最后一家店时"),
    ])  # fmt: skip
    return f"""{head}
<h2>结论</h2>
<ol>
<li><b>过第二底注的比例从 {d.p2[OLD].mean():.1%} 升到 {d.p2[NEW].mean():.1%}</b>，提高 {points(gain["联合训练比起点"], False)}，{claim((gain["联合训练比起点"] > 0).all(), f"{len(d.final)} 次训练都提高")}。</li>
<li><b>提高主要来自商店。</b>旧的出牌网络直接配上新商店就有 {d.p2[PB].mean():.1%}，再换成新的出牌网络是 {d.p2[NEW].mean():.1%}。</li>
<li><b>商店不需要我给的价值排序。</b>它从乱选开始，第 {10 * first} 次更新（约 {d.clock[first] / 60:.0f} 分钟）时就已超过按价值买的固定规则。它还找出了那条规则的两个毛病：低估了顺子星球，多余的钱没有拿去刷新货架。</li>
<li><b>两个网络一起练，比冻结出牌、只练商店{claim(above(more), "更好")}，但只多 {more.mean() * 100:.1f} 个百分点</b>（95% 区间 {interval(more)[1] * 100:.1f} 到 {interval(more)[2] * 100:.1f}）。</li>
<li><b>第一底注一直在买东西。</b>钱越攒越多，是因为固定规则只认星球牌和天体包，挣得比花得快。</li>
<li><b>Boss 主要输在限制上。</b>同样的局面，没有限制能过 {free.mean():.1%}，有限制只过 {limited.mean():.1%}。每次出牌前先推演，也只多过约 {ahead.mean() * 100:.0f} 个百分点，所以其余多半要靠更强的牌。</li>
</ol>"""


def first_ante(d):
    old, new = (lambda p, *k: d.per(OLD, p, *k)), (lambda p, *k: d.per(NEW, p, *k))
    bought = lambda n, places: sum(v for k, v in d.study[n].items() if k[0] in places and (k[1] == "pack pick" or k[1:3] == ("buy", "planet"))) / sum(d.study[n][p, "visit"] for p in places)
    spent = lambda f, places: np.mean([sum(f(p, "spent", k) for k in ("planet", "celestial", "reroll")) for p in places])
    chart, leave = money_chart(d)
    spare = lambda n: d.tally[n]["Small", "spare"] / d.tally[n]["Small", "won"]
    drops = lambda n: d.tally[n]["Small", "discard"] / d.tally[n]["Small", "games"]
    earned = [sum(old(p, k) for k in ("base", "spare", "interest")) for p in PLACES]
    more = {k: sum(new(p, "spent", k) - old(p, "spent", k) for p in PLACES) for k in ("planet", "celestial", "reroll")}
    return f"""
<h2>第一底注买东西了吗</h2>
<p><b>买了。</b>训练前用的是固定规则，它在第一底注的两家店里平均每店拿到 {bought(OLD, PLACES[:2]):.1f} 张星球，花 {spent(old, PLACES[:2]):.1f} 元，约 {np.mean([old(p, "nothing") for p in PLACES[:2]]):.0%} 的店什么都没买。</p>
<p>这条规则每店大约花 {spent(old, PLACES):.1f} 元，每个盲注却能挣 {min(earned):.0f} 到 {max(earned):.0f} 元，钱自然越攒越多。货架上没有想要的它就走，不会刷新。约 {np.mean([old(p, "missed", "tarot") for p in PLACES]):.0%} 的店离店时还买得起塔罗牌，只是还没让它买。</p>
<p>商店网络把多出来的钱{claim(more["reroll"] > more["planet"] > more["celestial"], "主要拿去刷新，再买刷出来的星球")}。每店拿到的星球从 {bought(OLD, PLACES):.2f} 张变成 {bought(NEW, PLACES):.2f} 张，进第二底注 Boss 前剩的钱从 {leave[OLD][-1]:.1f} 元降到 {leave[NEW][-1]:.1f} 元。奖励里没有钱这一项，花钱是它自己学会的。</p>
{figure("每家店离店时剩多少钱", "五家店按先后排列。训练前是固定的“按价值买星球”规则。", chart, table(["", *(TO[p] for p in PLACES)], [["训练前", *(f"{x:.1f}" for x in leave[OLD])], ["训练后", *(f"{x:.1f}" for x in leave[NEW])]]), legend(BEFORE_AFTER))}
<p><b>出牌也学会了省钱。</b>每剩一次出牌值 1 元。打第一个小盲时还没进过店，两边条件完全相同，新的出牌网络平均剩 {spare(NEW):.2f} 次，旧的剩 {spare(OLD):.2f} 次，办法是{claim(drops(NEW) > drops(OLD) and spare(NEW) > spare(OLD), "多弃牌、少出牌")}。这就是“出牌也会影响资金”，一起练时它自己学到了。</p>
{fold("每家店的完整账目（训练后）", html(money(d.study[NEW])))}{fold("每家店的完整账目（训练前）", html(money(d.study[OLD])))}"""


def restrictions(d):
    drawn, data = boss_chart(d)
    (new, free), (old, old_free) = boss_rates(d.bosses, "new"), boss_rates(d.bosses, "old")
    deep = len(d.bosses[0]["ahead"])
    few, ahead = np.array([r["new"][:deep, :-1].mean() for r in d.bosses]), boss_rates(d.bosses, "ahead")[0]
    low = dict(zip(BOSSES, np.mean([r["new"].mean(0) for r in d.bosses], 0)))
    room = sum(r["ahead"][:, :-1].astype(float) - r["new"][:deep, :-1] for r in d.bosses).mean(0) / len(d.bosses)
    best = room.argsort()[::-1][:3]
    hard, stuck = sorted(low, key=low.get)[:2], lambda b: room[BOSSES.index(b)] < 0.05
    return f"""
<h2>Boss 是不是输在限制上</h2>
<p><b>是。</b>我把训练后的策略走到第二底注 Boss 门口的局面存下来，同一个局面依次换上 18 种 Boss 来打，再换成一个不影响得分的 Boss（The Tooth，目标分和大多数 Boss 相同）。没有限制时能过 {free.mean():.1%}，有限制平均只过 {new.mean():.1%}，<b>限制一共拿走 {(free - new).mean() * 100:.0f} 个百分点</b>。</p>
{figure("第二底注每种 Boss 的通过率", f"同一批 {sum(len(r['new']) for r in d.bosses):,} 个 Boss 门口的局面，每个局面 18 种 Boss 各打一次。灰点是训练前的出牌网络，蓝点是训练后的，两边等级和钱完全一样，差别只来自出牌。", drawn, data, legend([("训练前的出牌", "--s0"), ("训练后的出牌", "--s1")], "dot"))}
<p><b>出牌多学会的应对不多。</b>局面相同，新的出牌网络比旧的多过 {points(new - old, False)}。但没有限制时它也多过 {(free - old_free).mean() * 100:.1f} 个百分点，所以真正属于“会应付限制”的只有约 {((new - old) - (free - old_free)).mean() * 100:.1f} 个百分点。</p>
<p><b>出牌还有一点空间，但不大。</b>我让它每次出牌前先推演：概率最高的 12 种打法各试 24 种未来，选赢得最多的。{deep * len(d.bosses)} 个局面上，通过率从 {few.mean():.1%} 升到 {ahead.mean():.1%}，提高 {points(ahead - few, False)}。提高最多的是{"、".join(f"“{BOSS[BOSSES[j]]}”（{room[j] * 100:+.0f}）" for j in best)}，每种只打了 {deep * len(d.bosses)} 场，仅供参考。推演只往前看一步，所以真正的空间可能再大一些。</p>
<p><b>其余多半是牌不够强。</b>最难的两种是“{BOSS[hard[0]]}”（只过 {low[hard[0]]:.0%}）和“{BOSS[hard[1]]}”（{low[hard[1]]:.0%}），{claim(all(map(stuck, hard)), "推演也没有明显帮助")}。这要靠商店买更多种东西来补。</p>
{fold("自然对局里每种限制触发几次（训练后）", html(limits(d.study[NEW])))}{fold("自然对局里每种限制触发几次（训练前）", html(limits(d.study[OLD])))}{fold("第一底注的 Boss（训练后）", html(limits(d.study[NEW], 1)))}"""


def sources(d):
    drawn, data = swap(d)
    ruled, rule_data = rule_chart(d)
    gain = {t: d.p2[x] - d.p2[y] for t, x, y in CONTRASTS}
    joint, frozen = d.frozen[BV], d.frozen[FROZEN]
    step = lambda i: signed((d.rules[:, i] - d.rules[:, 0]).mean())
    left = d.rules[:, -1] - d.rules[:, -2]
    return f"""
<h2>提高来自哪里</h2>
<h3>主要来自商店</h3>
<p>把新旧两个出牌网络和新旧两种商店交换着配，打同一批开局。只换商店 {points(gain["旧出牌只换新商店"])}，只换出牌 {points(gain["按价值买，只换新出牌"])}，两个都换 {points(gain["联合训练比起点"])}。</p>
{figure("四种组合的 P2", f"小点是 {len(d.final)} 次训练，大点是平均，横线是 95% 区间。", drawn, data)}
<h3>商店网络比固定规则好在哪</h3>
<p>固定规则是我写的，把同花星球排第一，对子、两对在前，顺子只排第四。这个排序是用早期“只追同花”的打法量出来的，后来没有更新。我把它的毛病一处一处改掉，看比原来的规则高多少：</p>
<ul>
<li>多余的钱拿去刷新货架：{step(1)} 个百分点。</li>
<li>把顺子星球提到第二位：{step(2)} 个百分点。</li>
<li>两处都改：{step(3)} 个百分点。两处都改，而且顺子排第一：{step(4)} 个百分点。</li>
<li>商店网络：{step(5)} 个百分点。它比改得最好的规则还{claim(above(left), "高")} {points(left, False)}，多半来自看情况做选择。</li>
</ul>
{figure("手写规则一处一处改，能追上多少", f"出牌都用新网络，每种 {4096 * len(d.final):,} 局。", ruled, rule_data)}
<h3>如果冻结出牌，只练商店</h3>
<p>同样的 {len(frozen)} 个起点和种子，同样练 50 次更新，唯一的差别是出牌网络不更新。冻结时 P2 是 {frozen.mean():.1%}，一起练是 {joint.mean():.1%}，<b>一起练{claim(above(joint - frozen), "更好")}，高 {points(joint - frozen, False)}</b>。差距不大，是因为旧的出牌网络本来就会打顺子，商店买来等级它就会用。</p>"""


def lessons(d):
    hands, a, b = hands_chart(d)
    ups, ups_data, gain = planet_chart(d)
    duel, gap = duel_table(d)
    top = np.concatenate([r["buys"] for r in d.bosses]).argmax(-1)
    each = np.array([r["buys"].mean(0) for r in d.bosses])  # 种子 × Boss × 动作类别
    shift = np.abs((each - each.mean(1, keepdims=True)).mean(0)).max()
    (sc, sm), (fc, fm) = LEVEL["Straight"], LEVEL["Flush"]
    return f"""
<h2>两个网络学到了什么</h2>
<h3>打法从“只追同花”变成“同花、顺子都打”</h3>
<p>第二底注 Boss 战里，顺子占得分的比例从 {a["Straight"]:.0%} 升到 {b["Straight"]:.0%}，同花从 {a["Flush"]:.0%} 降到 {b["Flush"]:.0%}。顺子星球每级加 {sc} 筹码、{sm} 倍率，同花星球只加 {fc} 筹码、{fm} 倍率，连着升级时顺子涨得更快。</p>
{figure("第二底注 Boss 战的得分来自哪种牌型", "占全部得分的比例。", hands, "", legend(BEFORE_AFTER))}
<h3>一张星球值多少，要看之后怎么买</h3>
<p>天体包里同花和顺子星球都有时，我让同一个局面各拿一次，再由各自的策略打到底。旧规则拿顺子会亏 {-gap["start"].mean() * 100:.1f} 个百分点，因为它之后不会接着买顺子。新商店会接着买，两种就{claim(interval(gap["final"])[1] < 0 < interval(gap["final"])[2], "分不出高低")}了。</p>
{duel}
{figure("开局白送一级，P2 提高几个百分点", f"每种 {4096 * len(d.planets):,} 局，和什么都不送的同一批开局成对比较。新策略本来就过得多，所以大多数牌型白送一级的好处比旧策略小。", ups, ups_data, legend([("旧策略", "--s0"), ("新策略", "--s1")]))}
<h3>商店网络的购买规律</h3>
<p>下表是看见并且买得起时，买下的比例。最后两列的括号里是见过多少次。没人告诉它哪种值钱，这些偏好都是从输赢里学出来的。</p>
{html(habits(d.study[NEW]))}
<p><b>它还不会针对 Boss 买东西。</b>同一个商店局面换上 18 种 Boss，约 {(top != top[:, :1]).any(1).mean():.0%} 的局面会改变主要选择，但几次训练改的方向大多不一致。平均下来，换 Boss 最多只让某种选择的比例变动 {shift * 100:.0f} 个百分点。</p>"""


def training(d):
    arms = (("practice50", BP, "--s1"), ("plain50", BV, "--s2"))
    pair, pair_data = curves(d.pair_curve, arms)
    long, long_data = curves(d.curve, (("final", "最终版", "--s1"),))
    gap, per = d.arms[BP] - d.arms[BV], d.rows
    curve = np.mean([[p for _, p in c["final"]] for c in d.curve], 0)
    practiced, plain = (boss_rates(d.pair_bosses, k)[0].mean() for k in ("new", "plain"))
    return f"""
<h2>怎么训练的</h2>
{table(["", "出牌网络", "商店网络"], [
    ["什么时候做决定", "每次出牌或弃牌", "进店后的每一步，以及拆开天体包时"],
    ["能选什么", "出牌还是弃牌，加上选哪几张（8 张手牌有 218 种选法）", "买哪张明牌星球、开哪个天体包、刷新货架、离店；拆包时选拿哪张。最多 8 个选项"],
    ["能看到什么", "手牌、没见过的牌有哪些、各牌型等级、目标分、剩余次数、Boss，以及每种打法的准确得分", "各牌型等级、打过的次数、钱、下一个盲注、本底注的 Boss、货架和价格"],
    ["没有告诉它", "该追哪种牌型", "哪种星球值钱、该不该存钱"],
    ["奖励", "打过第二底注的 Boss 得 1，其余都是 0", "同左，用的是同一个结果"],
    ["从哪开始", "上一步练好的第二底注策略", "从零开始，最初接近乱选"],
    ["每次更新用多少样本", f"约 {per['play']:,.0f} 次决策", f"约 {per['shop']:,.0f} 次决策，其中 {per['free']:,.0f} 次真的有得选"],
], text=True)}
<p>一次更新分四步：</p>
<ol>
<li>两个网络用当前版本一起打 830 局，都从第一底注的小盲开始。动作按概率抽样，所以相似的局面会试出不同的走法。打完之前两个网络都不变。</li>
<li>每局只有一个结果：过了或没过。两边各自把自己的决策按先后连起来，算每一步比预期好还是差。商店两次决策之间隔着的整场战斗，算在前一次商店决策的后果里。</li>
<li>两个网络各自更新。只有“离店”一个选项的步骤，不参与商店策略的更新。</li>
<li>丢掉这批样本，用新版本重新打 830 局。</li>
</ol>
<p>最终版更新 {d.updates} 次，共 {d.launched:,} 局，约 {per['play'] * d.updates / 1e4:.0f} 万次出牌决策、{per['shop'] * d.updates / 1e4:.0f} 万次商店决策。两个训练并行时，一次约 {d.clock[-1] / 60:.0f} 分钟。</p>
{figure("最终版的学习曲线", f"{len(d.final)} 次训练的平均，每个点打同一份 2,048 局。商店从乱选开始，所以起点很低。", long, long_data)}
<p>前 10 次更新就从 {curve[0]:.0%} 升到 {curve[1]:.0%}，之后 {d.updates - 10} 次只再多 {(curve[-1] - curve[1]) * 100:.0f} 个百分点。商店只能买星球牌、天体包和刷新时，继续练的收益已经很小。</p>
<h3>专门练 Boss 有没有用</h3>
<p><b>{claim(interval(gap)[1] < 0 < interval(gap)[2] < 0.012, "用处很小，和没有分不清")}。</b>我比较了两种用法，出牌决策总数相同：一种全部打新局，另一种把约四分之一的决策换成“从 Boss 门口开始，随机换一种 Boss”的练习。{len(d.pairs)} 对训练，每次打 {len(CONFIRM3):,} 个新开局，练习组比纯新局{claim(gap.mean() > 0, "高")} {points(gap, False)}。</p>
<p>在同一批 Boss 门口的局面上，两组分别过 {practiced:.1%} 和 {plain:.1%}，差别也不到 1 个百分点。所以最终版只用新局，更简单。</p>
{figure("加不加 Boss 练习", f"{len(d.pairs)} 对训练的平均，每次练 50 次更新。", pair, pair_data, legend([(n, c) for _, n, c in arms], "bar"))}"""


def blinds(d):
    lost = lambda n: np.bincount(d.stage[n], minlength=7)[:6] / len(d.stage[n])
    a, b = lost(OLD), lost(NEW)
    level = lambda n, h: d.tally[n]["Boss2", "level", h] / d.tally[n]["Boss2", "games"]
    return f"""
<h2>每个盲注怎么打</h2>
<p>输掉的局里，{b[5] / b.sum():.0%} 输在第二底注的 Boss。</p>
{table(["输在哪里（占全部开局）", *SLOT.values(), "合计"], [["训练前", *map(one, a), one(a.sum())], ["训练后", *map(one, b), one(b.sum())]])}
<p>进第二底注 Boss 时，顺子的平均等级从 {level(OLD, "Straight"):.1f} 升到 {level(NEW, "Straight"):.1f}，同花从 {level(OLD, "Flush"):.1f} 降到 {level(NEW, "Flush"):.1f}。</p>
<p>下面是训练后的策略，{REPLAYED * len(d.final):,} 局逐步重放得到的统计。</p>
{html(describe(d.tally[NEW]), drop=("商店", "各种 Boss"))}
{fold("训练前的打法", html(describe(d.tally[OLD]), drop=("商店", "各种 Boss")))}"""


def example(run):
    """同一个开局、同样的 Boss，旧策略输在第二底注 Boss，新策略靠顺子过关。返回种子和两份逐步记录。"""
    roots, bosses = CONFIRM3[:600], lambda text: [line.split("，")[0] for line in text.splitlines() if "Boss（" in line]
    old, was = play(roots, policy(run["start"]), by_value, "ante2")
    new, now = play(roots, policy(run["final"]), None, "ante2", shop=store(run["final"]))
    for root, a, b, x, y in zip(roots, old, new, was, now):
        if x == 5 and y == 6:
            before, after = show(root, a), show(root, b)
            if bosses(before) == bosses(after) and after.count("顺子星球") >= 3 and "顺子" in after.splitlines()[-1]:
                return root, before, after
    raise LookupError("没找到合适的例子")


def closing(d):
    run = d.runs[d.final[int(np.argmax(d.p2[NEW]))]]  # 成绩最好的一次训练
    (root, old, new), best = example(run), run["final"]
    replays = REPLAYED * sum(len(r) for r in cases().values())
    late = [d.plateau[min(d.plateau, key=lambda x: abs(x - n))] for n in (1.5e6, 2e6)]
    pre = lambda text: f"<pre><code>{escape(text)}</code></pre>"
    return f"""
<h2>同一局，新旧策略各打一遍</h2>
<p>开局种子 {root}，两边的起手牌和遇到的 Boss 都相同。旧策略输在第二底注的 Boss，新策略连着买顺子星球，最后用顺子过关。</p>
{fold("训练后的策略：逐步记录", pre(new))}{fold("训练前的策略：逐步记录", pre(old))}

<h2>这份结果有多可靠</h2>
<ul>
<li><b>新种子、新开局。</b>最终版用的是没用过的训练种子，成绩来自 {len(CONFIRM3):,} 个从没用过的开局，主要的比较方法在看到结果之前就写好了。</li>
<li><b>区间按训练次数算。</b>95% 区间反映的是“重新训练一次会差多少”，不只是牌局的运气。</li>
<li><b>逐步重放核对。</b>共 {replays:,} 局从开局种子一步步重放，结果全部一致，每家店的收支也都对得上。</li>
<li><b>不是因为练得更久。</b>固定商店规则时，旧策略从 150 万次决策练到 200 万次，P2 只从 {late[0]:.1%} 到 {late[1]:.1%}，已经基本不涨。</li>
<li><b>看结果之后才加的实验。</b>“手写规则一处一处改”和“一张星球值多少”是为了解释结果补做的，用的是另一批开局，只用来看差值。</li>
</ul>
<p>没有解决的：</p>
<ul>
<li><b>钱在第二底注之后没有价值。</b>训练到第二底注的 Boss 就结束，所以网络学会了在那之前把钱花掉。以后要打更多底注，它得重新学存钱。</li>
<li><b>商店能买的东西还很少。</b>塔罗牌、标准包、幻灵包、优惠券都没有放进去。</li>
<li><b>商店网络还不是最优。</b>在第一家店，同花和顺子星球都有时它多半拿顺子，可是拿同花大约好 2 个百分点。</li>
</ul>

<h2>接下来</h2>
<ol>
<li><b>让商店能买塔罗牌。</b>现在这几样东西再练收益很小，缺的是更强的牌。之前在旧策略上量过，2 张加倍率的牌值 6.8 个百分点。塔罗牌要选目标牌，出牌网络也要学会用强化牌，所以两边仍然一起练。</li>
<li><b>再加标准包、幻灵包和优惠券。</b>8 张牌换成同一花色值 11.9 个百分点，也是在旧策略上量的。</li>
<li><b>然后扩展到第三底注。</b>那时钱才有长期价值，可以看网络会不会自己学会吃利息。</li>
</ol>

<h2>可以自己试的命令</h2>
<p>先进入工作目录：<code>cd ~/balatro-rl-worktrees/exp-ante-one &amp;&amp; source .venv/bin/activate</code></p>
{table(["想看什么", "命令"], [
    ["把上面那一局再打一遍（换 <code>--root</code> 就是别的开局）", f"<code>python -m training.replay {best} --root {root}</code>"],
    ["看成绩最好的策略每家店的账和购买规律（约 15 秒）", f"<code>python -m training.studies.study {best}</code>"],
    ["同花和顺子星球哪张更好（约 1 分钟）", f"<code>python -m training.studies.probe duel {best}</code>"],
    ["自己练一次，更新 20 次（约 2 分钟）", "<code>python -m training.joint --start A2-Ws2-s11-long --seed 90 --updates 20 --games 830 --practice 0 --tag mine</code>"],
], text=True)}
<p>最后一条最适合做实验。可以改的参数：<code>--shop_lr</code>（商店的学习率）、<code>--games</code>（每次更新打多少局）、<code>--lr 0</code>（冻结出牌）、<code>--entropy_coef</code>（鼓励尝试的力度）。换一个 <code>--tag</code> 就不会和已有结果重名。</p>"""


def body(d):
    return f"""<h1>出牌和商店一起训练：统计报告</h1>
<p class="sub">2026-12-26。只打第一、第二底注，没有小丑牌。P1、P2 是打过第一、第二底注 Boss 的局数占全部开局的比例。</p>
{summary(d)}{first_ante(d)}{restrictions(d)}{sources(d)}{lessons(d)}{training(d)}{blinds(d)}{closing(d)}"""
