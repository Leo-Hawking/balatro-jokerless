"""整局训练报告的正文。数字全部从结果里算；带判断的句子用 claim 写，和结果不符就报错，不会写出错话。"""

import numpy as np

from ..encoding import SLOTS, H
from ..replay import HAND, boss_name
from ..rewards import worths
from ..splits import CONFIRM5
from ..studies.confirm import interval
from ..studies.confirm_full import BAN, FULL, GAMES, REPLAYED, START
from ..studies.full_evidence import MIXES, NOTHING, PLAY_TOLD, SHOP_TOLD
from ..studies.journey import ANTES, FORGED, INCOME, LEVELS, bosses, equal_levels, fights, homes, journey, ledger, overview, reached, supply, tale, tarots, wealth
from ..studies.study import full_name
from ..studies.whatif import SHOP, amounts
from .charts import columns, figure, fold, legend, table, tiles
from .report_full import ANTE, GAP, NEVER, TWO, against, antes_chart, boss_rates, by_ante, count, curve_chart, curve_table, ends, luck, next_chart, pilot_table
from .report_joint import html, one, pct
from .report_text import LEVEL, above, claim, points

more = lambda x: "{:.2f} 个底注（95% 区间 {:.2f} 到 {:.2f}）".format(*interval(x)).replace("-", "−")
about = lambda x: f"{round(x, -2):,.0f}"
BASE = {"Flush": (35, 4, 45), "Straight": (30, 4, 45)}  # 一级时的筹码、倍率，和 5 张牌大约的点数


OLD, LATE_NEW, EARLY_NEW = MIXES  # 全程旧策略；只有第 3 底注起是新的；只有前两个底注是新的


def grown(hand, level):
    """这种牌型升到某一级，打一手大约多少分（5 张普通牌）。"""
    (chips, mult, cards), (up, times) = BASE[hand], LEVEL[hand]
    return (chips + up * (level - 1) + cards) * (mult + times * (level - 1))


def far(d, name=FULL, least=200):
    """走到的局够多的最后一个底注，正文拿它当“后期”。"""
    return max(reached(d.trip[name], least))


def goods(d):
    """商店里各类东西平均每家店出现几样、出现的有多大比例买下，以及天体包里拿到主牌型的比例。"""
    n = d.trip[FULL]
    total = lambda *k: sum(v for key, v in n.items() if key[1:] == k)
    offer = lambda k: total("offer", k) / total("visits")
    taken = lambda k: total("take", k) / max(total("offer", k), 1)
    return offer, taken, total("drawn", "main") / max(total("drawn", "main") + total("drawn", "other"), 1)


def summary(d):
    late, gain = far(d), d.p[FULL] - d.p[START]
    top = int(np.argmax(gain.mean(0)[:8]))
    mean = {n: x.mean(0) for n, x in d.p.items()}
    glass, bonus = d.per(FULL, late, ("deck", "m_glass")), {a: equal_levels(d.trip[FULL], a)[0][0] for a in (4, 7)}
    left, interest = ({k: d.per(k, 3, key, "visits") for k in (START, FULL)} for key in ("leave", ("income", "interest")))
    first, last = d.hands(FULL, 1), d.hands(FULL, late)
    value = next_chart(d)[2]
    best = max((n for n in value if n.startswith("优惠券")), key=lambda n: value[n][0])
    early, paid, shop = gain[:, 1], -d.gain[LATE_NEW], misled(d)[1]
    return tiles([
        ("平均每局打过几个底注", f"{mean[START][8]:.2f} → {mean[FULL][8]:.2f}", f"{len(d.seeds)} 次独立训练的平均，每次打 {GAMES:,} 个没用过的开局"),
        (f"打过第 {top + 1} 底注", f"{one(mean[START][top])} → {one(mean[FULL][top])}", "提高最多的一个底注"),
        ("打过第 8 底注", f"{mean[START][7]:.2%} → {mean[FULL][7]:.2%}", "最终目标，占全部开局"),
    ]) + f"""
<h2>结论</h2>
<ol>
<li><b>直接冲第八底注，没有成功样本可学。</b>让四个起点策略不经训练往下打 {d.tried:,} 局，打过第六底注的{claim(d.direct[5] == 0, "一局也没有")}。所以按你说的第二种办法，每打过一个底注都给分，越往后给得越多。</li>
<li><b>这样练有效。</b>平均每局多打过 {claim(above(gain[:, 8]), more(gain[:, 8]))}，{(gain[:, 8] > 0).sum()}/{len(d.seeds)} 次训练都提高。提高主要在第 3 底注以后：{"，".join(f"第 {a} 底注 {pct(mean[START][a - 1])} → {pct(mean[FULL][a - 1])}" for a in (3, 4, 5))}。</li>
<li><b>它学会了先存钱。</b>第 3 底注离店时平均留 {claim(left[FULL] > 2 * left[START], f"{left[FULL]:.0f}")} 元，训练前只留 {left[START]:.0f} 元；每个盲注的利息从 {interest[START]:.1f} 元涨到 {interest[FULL]:.1f} 元。存钱要隔几个盲注才有回报，目标只到第 2 底注时一直没学会。这和你的判断一致：目标太近，中期的投资得不到奖励。</li>
<li><b>前期让出一点稳妥，后期赚了回来。</b>过第二底注的比例从 {one(mean[START][1])} 变成 {one(mean[FULL][1])}，差 {claim(early.mean() < 0, points(early))}。可是把前两个底注换回旧的打法，平均反而少打过 {claim(above(paid), f"{paid.mean():.2f}")} 个底注：旧打法过前两个底注更稳，但是不存钱，后面没有家底。</li>
<li><b>后期的打法和前期确实不同。</b>第 1 底注同花占出牌的 {pct(first["Flush"])}，到第 {late} 底注只剩 {pct(last["Flush"])}；顺子从 {pct(first["Straight"])} {claim(last["Straight"] > first["Straight"] + 0.05, "升到")} {pct(last["Straight"])}。原因是顺子每升一级涨得更多。</li>
<li><b>玻璃牌确实有用，但是攒不起来。</b>牌型等级相同的局里，多一张玻璃牌在第 4 底注相当于多升 {bonus[4]:.1f} 级，第 7 底注相当于 {claim(bonus[7] > bonus[4], f"{bonus[7]:.1f}")} 级。可是走到第 {late} 底注时，牌组里平均只有 {glass:.1f} 张，因为塔罗牌是唯一的来源。钢铁牌还常常做在顺子要用的点数上，没发挥出作用。</li>
<li><b>网络分得清底注。</b>它不是百万级，也不是 transformer，而是两个合计 {sum(d.size["main"]):.0f} 万个参数的 MLP。一直骗商店网络现在是别的底注，平均最多少打过 {claim(shop > 0.2, f"{shop:.2f}")} 个底注，说明它确实按底注换打法。{claim(all(gap < half for gap, half in (against(d, "wide"), against(d, "attn"))), "试过把网络加宽、加注意力，都没有更好")}。</li>
<li><b>下一步建议先加优惠券，再加标准包。</b>开局白送一张“{best.split("：")[-1]}”，平均多打过 {value[best][0]:.2f} 个底注，而且每个底注固定卖一张，它存的钱也够买。标准包是玻璃牌、钢铁牌的另一个来源。</li>
</ol>"""


def trained(d):
    chart, data, runs = curve_chart(d)
    cfg, logs = d.cfg[d.seeds[0]], d.logs
    rows = {k: np.mean([r[k]["rows"] for run in logs for r in run]) for k in ("play", "shop")}
    free, updates = np.mean([r["shop"]["free"] for run in logs for r in run]), len(logs[0])
    w, clock = worths(cfg["curve"], 8), np.mean([run[-1]["seconds"] for run in logs]) / 60
    late = runs[:, 3:5].sum(1)
    return f"""
<h2>怎么训练的</h2>
<p>从塔罗牌阶段的 {len(d.seeds)} 个策略出发，各自独立地练一次，互不影响。两个网络一起更新，都不冻结，每局都从第 1 底注的小盲开始，一直打到输或者通关。</p>
{table(["", "出牌网络", "商店网络"], [
    ["什么时候做决定", "每次出牌、弃牌之前", "进店后的每一步，以及拆开卡包时"],
    ["能做什么", "出牌或弃牌，加上选哪几张（8 张手牌有 218 种选法）；先用掉手里的一张塔罗牌", "买星球牌、塔罗牌，开天体包、塔罗包，刷新货架，用掉或卖掉手里的塔罗牌，离店"],
    ["能看到什么", "手牌、没见过的牌、牌型等级、目标分、剩余次数、Boss 的限制、每种打法的得分、<b>现在是第几底注</b>", "牌型等级、钱、下一个盲注、Boss、货架和价格、手里的塔罗牌、整副牌的构成、<b>现在是第几底注</b>"],
    ["没有告诉它", "哪种牌型后期更好，玻璃牌什么时候用", "该攒什么牌，该存多少钱"],
    ["网络", *(f"多层感知机（MLP），约 {x:.1f} 万个参数" for x in d.size["main"])],
    ["每次更新用多少样本", f"{cfg['games']} 局，约 {about(rows['play'])} 次决策", f"同一批对局，约 {about(rows['shop'])} 次决策，其中 {about(free)} 次真的有得选"],
    ["一次训练合计", f"{updates} 次更新，{updates * cfg['games']:,} 局，约 {rows['play'] * updates / 1e4:.0f} 万次决策，{clock:.0f} 分钟（两个训练并行）", f"约 {rows['shop'] * updates / 1e4:.0f} 万次决策"],
], text=True)}
<p><b>奖励。</b>每打过一个底注的 Boss 给一次分，打过全部 8 个底注正好得 1 分：</p>
{table(["打过", *ANTE], [["得分", *(f"{x:.3f}" for x in w)], ["是第 1 底注的几倍", *(f"{x / w[0]:.0f}" if cfg["curve"].startswith("line") else f"{x / w[0]:.1f}" for x in w)]])}
<p>两个网络拿同样的奖励。存钱、买东西、凑牌本身都不给分。</p>
<p><b>中期的操作怎么得到奖励？</b>网络除了选动作，还要分别估计“打过第 1、第 2……第 8 底注的机会各有多大”。买下一张正义、做出一张玻璃牌之后，如果后面几个底注的机会变大了，这一步马上就得到正的反馈，不用等到第 8 底注真的打过。</p>
<p><b>怎么采样。</b>每次更新，两个网络用当前版本一起打 {cfg['games']} 局新开局，动作按概率抽，不固定局面。打完后更新两个网络，丢掉这批样本，再打下一批。</p>
{figure("训练过程中打过各底注的比例", f"{len(d.seeds)} 次训练的平均，每个点打同一份 2,048 局。", chart, data, legend([(f"过第 {k} 底注", c) for k, c in zip((3, 4, 5), ("--s1", "--s2", "--s3"))], "bar"))}
<p>第 4、第 5 底注的线到最后{"还在往上走，再多练可能还有提高" if late[-1] > late[-3] + 0.01 else "已经基本走平，再多练的好处不大"}。</p>
{fold("四次训练分开看", table(["训练", "起点", *(f"过第 {a} 底注" for a in ANTES), "平均打过几个"], [[f"{i + 1}（编号 {s}）", d.starts[s], *map(one, d.p[FULL][i, :8]), f"{d.p[START][i, 8]:.2f} → {d.p[FULL][i, 8]:.2f}"] for i, s in enumerate(d.seeds)]))}"""


def verdict(gap, half):
    """差值和区间说成一句话。"""
    size = f"{abs(gap):.2f} 个底注（±{half:.2f}）"
    return f"多打过 {size}" if gap > half else f"少打过 {size}" if gap < -half else f"看不出差别（{GAP(gap, half)}）"


def tried(d):
    say, cfg, near = lambda tag: verdict(*against(d, tag)), d.cfg[d.seeds[0]], against(d, "lam90")
    assert (cfg["curve"], cfg["lam"], cfg["width"], cfg["easy"], cfg["deep"]) == ("line2", 0.9, 0, 0, 0)  # 下面那句“正式训练用的设置”照着写的
    flat, attn, deep = against(d, "flat"), against(d, "attn"), (d.pilots["line2"]["T43"] >= 15).mean()
    return f"""
<h2>正式训练前试过的做法</h2>
<p>每种做法都从同一个起点练 60 次更新，除了特别写明的，每次 600 局，最后打同一批 6,144 局来比较。</p>
<p>± 包含两种运气：牌局的运气，和重新训练的运气。同样的设置再练一次，结果也会变，两次之间可能差到 {luck(d):.2f} 个底注（用四次正式训练和下面奖励曲线的成对试验估出来的）。所以只练一次的小差别不能当结论。</p>
{pilot_table(d)}
<ul>
<li><b>奖励陡不陡，{claim(abs(flat[0]) < flat[1], "还看不出差别")}。</b>这是最要紧的设置，所以换了起点再比（下表）：每个底注给一样多的，{len(d.pilots["flat"])} 个起点平均，{say("flat")}，就算真有差别，大约也不超过 {abs(flat[0]) + flat[1]:.2f} 个底注；1.5 倍指数{say("exp15")}。能确定的是每个底注都要给分：只在第 8 底注给分，一开始没有成功样本可学。不过小试验练完时，过第 5 底注的只有 {pct(deep)}；练得更久、常打到后期时，陡一点有没有用，还没有测过。</li>
<li><b>专门多给后期的样本，看不出帮助。</b>把目标分调低、让一部分对局能走到最后，{say("easy")}；从后面底注的开头接着打，{say("deep")}。</li>
<li><b>加大网络，看不出好处。</b>加宽到 {sum(d.size["wide"]):.0f} 万个参数，{say("wide")}；加上两层注意力（transformer 的核心部件，共 {sum(d.size["attn"]):.0f} 万个参数），结果{claim(attn[0] < 0, "没有更好")}（{GAP(*attn)}）。</li>
<li><b>怎么更新。</b>减少随机，{say("lowent")}；奖励往前传得更远，{say("lam")}；传得更近，{say("lam90")}；一次更新用两倍的对局、次数减半，{say("big")}。</li>
</ul>
<p>奖励曲线换起点再比，平均打过几个底注，括号里是和线性奖励的差值：</p>
{curve_table(d)}
<p><b>正式训练用的设置：</b>线性奖励，λ 0.9，每次 {cfg["games"]} 局，小网络，不另加后期样本。λ 0.9 的差别{claim(abs(near[0]) <= near[1], "没有超过误差")}，选它只是因为数字略高。</p>"""


def results(d):
    chart, data = antes_chart(d)
    ban = d.p[FULL] - d.p[BAN]
    out = {n: ends(d, n) for n in (START, FULL)}
    where = lambda n: [one(out[n][3 * (a - 1) : 3 * a].sum()) for a in ANTES] + [f"{out[n][24]:.2%}"]
    boss = sum(out[FULL][2:24:3]) / (1 - out[FULL][24])
    return f"""
<h2>打到了哪里</h2>
{figure("打过每个底注的局占全部开局的比例", f"{len(CONFIRM5):,} 个没用过的开局，{len(d.seeds)} 次训练各打自己的 {GAMES:,} 个。", chart, data, legend(TWO))}
{table(["输在哪个底注（占全部开局）", *ANTE, "通关"], [[label, *where(n)] for n, (label, _) in zip((START, FULL), TWO)])}
<p>练完以后，输掉的局里有 {pct(boss)} 输在 Boss 盲注，其余输在小盲和大盲。</p>
<p><b>塔罗牌值多少。</b>同一个策略，但是商店里看不到塔罗牌和塔罗包，平均少打过 {claim(above(ban[:, 8]), more(ban[:, 8]))}，过第四底注的比例从 {pct(d.p[FULL][:, 3].mean())} 掉到 {pct(d.p[BAN][:, 3].mean())}。这里面不只是改造牌组，还包括隐者给的钱、愚者和女祭司给的星球牌。</p>
{relays(d)}"""


def relays(d):
    """新旧策略按底注拼起来打，看进步来自哪一段。"""
    rows = [(OLD, "旧", "旧"), (EARLY_NEW, "新", "旧"), (LATE_NEW, "旧", "新"), (NOTHING, "新", "新")]
    mean = {k: x[8] for k, x in d.mix.items()}
    paid = -d.gain[LATE_NEW]  # 后期都用新策略时，前两个底注从旧换成新，平均多打过几个底注
    low, high = interval(paid)[1:]
    alone, both = [mean[k] - mean[OLD] for k in (EARLY_NEW, LATE_NEW)], mean[NOTHING] - mean[OLD]
    say = "所以前期让出的那点通过率是投资，后期赚了回来" if low > 0 else "所以保留旧的前期打法会更好，新策略在前期让得太多" if high < 0 else "看不出差别：前期让出的通过率和后期多出的机会大致抵消"
    return f"""
<h3>进步来自哪一段</h3>
<p>把训练前后的策略拼起来打：前两个底注用一个，第 3 底注起用另一个。每种 {d.gifted * len(d.seeds):,} 局，开局相同。</p>
{table(["前两个底注", "第 3 底注起", *(f"过第 {a} 底注" for a in (2, 3, 4, 5)), "平均打过几个"], [[a, b, *(one(d.mix[k][x - 1]) for x in (2, 3, 4, 5)), f"{mean[k]:.2f}"] for k, a, b in rows])}
<p>只换后面的打法，平均从 {mean[OLD]:.2f} 变成 {mean[LATE_NEW]:.2f}；再把前两个底注也换成新的，变成 {mean[NOTHING]:.2f}，差 {"{:+.2f}（95% 区间 {:+.2f} 到 {:+.2f}）".format(*interval(paid)).replace("-", "−")}。{say}。</p>
<p>只换前面的打法，平均多打过 {alone[0]:.2f} 个底注；只换后面的，多 {alone[1]:.2f} 个；两段都换，多 {both:.2f} 个，{claim(both > 1.3 * sum(alone), "比两个数加起来还多")}。前期攒下的家底，要配上后期的打法才用得上。</p>"""


def stages(d):
    late, n = far(d), d.trip[FULL]
    chart, rows, antes = by_ante(d, FULL, [(HAND[h], lambda a, h=h: d.hands(FULL, a).get(h, 0), c) for h, c in (("Straight", "--s1"), ("Flush", "--s2"), ("High Card", "--s3"))], None, 0.1, lambda v, exact=False: pct(v), "各种牌型占出牌的比例")
    kinds = sorted({h for a in antes for h, x in d.hands(FULL, a).items() if x > 0.01}, key=lambda h: list(HAND).index(h))
    levels = (1, 5, 10, 15)
    fight = lambda a, kind: sum(n[a, s, kind] for s in SLOTS) / sum(n[a, s, "games"] for s in SLOTS)
    ups = lambda a: sum(d.per(FULL, a, ("level", h)) - 1 for h in HAND)
    focus = (d.per(FULL, late, "top level") - 1) / ups(late)
    offer, taken, drawn = goods(d)
    high = lambda what: sum(n[a, "high", what] for a in ANTES if a >= 4) / sum(n[a, "hand", "High Card"] for a in ANTES if a >= 4)
    return f"""
<h2>前期、中期、后期怎么打</h2>
{figure("打出的牌型怎么随底注变", f"{REPLAYED * len(d.seeds):,} 局逐步重放。只画了三种，其余在数据表里。走到后面底注的局越来越少，最右边的点误差较大。", chart, table(["牌型", *(f"第 {a} 底注" for a in antes)], [[HAND[h], *(pct(d.hands(FULL, a).get(h, 0)) for a in antes)] for h in kinds]), legend([(name, c) for name, _, c in rows], "bar"))}
<p><b>为什么后期转向顺子？</b>一级的时候两种牌型分数差不多，但顺子每升一级涨得更多。同样 5 张普通牌，大约能打：</p>
{table(["升到", *(f"{k} 级" for k in levels)], [[HAND[h], *(f"{grown(h, k):,.0f} 分" for k in levels)] for h in ("Flush", "Straight")])}
<p>没有人告诉它这一点，是它自己从输赢里学出来的。</p>
<p><b>高牌变多不是打得差。</b>第 4 底注以后打出的高牌，{claim(high("no discards") > 0.8, pct(high("no discards")))} 是在弃牌用完以后，平均一次打掉 {high("cards"):.1f} 张，而且 {claim(high("spare") > 0.6, pct(high("spare")))} 后面还有出牌机会。也就是拿一次出牌当弃牌用，换几张新牌，再等一手大的。</p>
{table(["", *(f"第 {a} 底注" for a in antes)], [
    ["进来几局", *(f"{n[a, 'start']:,}" for a in antes)],
    *([f"{name}通过率", *(pct(d.rate(FULL, a, slot)) for a in antes)] for slot, name in (("Small", "小盲"), ("Big", "大盲"), ("Boss", "Boss "))),
    ["每个盲注出牌几次", *(count(fight(a, "play")) for a in antes)],
    ["每个盲注弃牌几次", *(count(fight(a, "discard")) for a in antes)],
    ["开打时最高的牌型等级", *(count(d.per(FULL, a, "top level")) for a in antes)],
    ["到这时一共升级几次，所有牌型", *(count(ups(a)) for a in antes)],
    ["其中升在最高的那种牌型上", *(pct((d.per(FULL, a, "top level") - 1) / ups(a)) if a > 1 else "" for a in antes)],
])}
<p><b>升级比较分散。</b>开打第 {late} 底注时平均升过 {count(ups(late))} 次，只有 {pct(focus)} 升在最高的那种牌型上，{claim(focus < 0.65, "其余分给了别的牌型")}。主要原因是{claim(taken("main") > 0.8 and taken("celestial") > 0.7, "买不到，不是不想买")}：主牌型的星球每家店平均只出现 {offer("main"):.2f} 张，出现的有 {pct(taken("main"))} 买下；天体包出现 {offer("celestial"):.2f} 个，{pct(taken("celestial"))} 买下，但是只有 {pct(drawn)} 拿得到主牌型。</p>
{fold("小盲、大盲、Boss 分别打什么牌，出牌、弃牌几次", html(fights(n)))}
{fold("每个底注的完整统计", html(overview(n, REPLAYED * len(d.seeds))))}
<p>第 {late} 底注的 Boss 战里，最高的一手平均只有目标分的 {pct(d.per(FULL, late, ("Boss", "best"), ("Boss", "games")))}，第 1 底注是 {pct(d.per(FULL, 1, ("Boss", "best"), ("Boss", "games")))}。</p>"""


def farthest(d):
    root, log, stage = d.best
    rows, n = tale(root, log), journey([root], [log])[0]
    used = lambda t: sum(v for k, v in n.items() if k[1:3] == ("used", t))
    wins = int((d.stage[FULL] == 24).sum())
    which = f"{len(CONFIRM5):,} 局里通关了 {wins} 局，这是其中一局" if wins else f"{len(CONFIRM5):,} 局里没有通关的，这一局打过的盲注最多，有 {stage} 个"
    return f"""
<h2>{"通关的一局" if wins else "走得最远的一局"}</h2>
<p>{which}（开局种子 {root}），从头到尾用掉 {used("c_justice")} 张正义（做玻璃牌）、{used("c_chariot")} 张战车（做钢铁牌）。只看一局不能说明平均水平，但能看出它想怎么赢。</p>
{table(["底注和盲注", "目标分", "打出的牌和得分", "弃牌", "总分", "开打前在商店里"], rows, text=True)}"""


def forged(d):
    n = d.trip[FULL]
    chart, rows, antes = by_ante(d, FULL, [(name, lambda a, m=m: d.per(FULL, a, ("deck", m)), c) for name, m, c in (("玻璃牌", "m_glass", "--s1"), ("钢铁牌", "m_steel", "--s2"), ("加倍率的牌", "m_mult", "--s3"))], None, 0.5, count, "牌组里各种强化牌的张数")
    part = lambda k, antes, slots, up, down: np.divide(*(sum(d.trip[k][a, s, *key] for a in antes for s in slots) for key in (up, down)))
    line = lambda k, antes, slots, way: part(k, antes, slots, ("line", way), ("line", "in"))  # 打顺子和同花时，手里的玻璃牌打出去、漏用的比例
    easy, hard = ({k: line(k, (2, 3), slots, "out") for k in (START, FULL)} for slots in (("Small", "Big"), ("Boss",)))
    spent = part(FULL, range(5, 9), SLOTS, ("real out", "m_steel"), ("real in", "m_steel"))
    steel = [(k[3], v) for k, v in n.items() if k[1:3] == ("rank", "m_steel") and k[0] >= 5]  # 后期牌组里的钢铁牌：点数和张数
    middle = sum(v for r, v in steel if 5 <= r <= 10) / sum(v for _, v in steel)
    total = lambda what, t: sum(n[a, what, t] for a in ANTES)
    seen, got = lambda t: total("seen", t) / n[1, "start"], lambda t: total("got", t) / max(total("seen", t), 1)
    none, many = (FORGED[k] for k in ("没有", "2 张以上"))
    rate = lambda inside: (lambda x: x[0] / x[1])(homes(n, 4, {"": inside})[""])
    begun = [(k[2], v) for k, v in n.items() if k[:2] == (4, "home") and k[3] == "games"]
    level = lambda inside: sum(home[0] * v for home, v in begun if inside(*home)) / sum(v for home, v in begun if inside(*home))  # 进第 4 底注时最高的牌型平均几级
    worth = {a: equal_levels(n, a) for a in range(4, 9)}
    write = lambda x: "{:.1f} 级 ±{:.1f}".format(*x).replace("-", "−")
    return f"""
<h2>玻璃牌和钢铁牌</h2>
<p>你手打的经验是中期攒玻璃牌和钢铁牌，后期主要靠玻璃牌。数据支持这一点，但是它现在攒不到几张。</p>
{figure("开打每个底注时，牌组里平均有几张强化牌", "玻璃牌打出去倍率乘 2，有四分之一的机会碎掉；钢铁牌留在手里倍率乘 1.5。", chart, table(["", *(f"第 {a} 底注" for a in antes)], [[name, *(f"{x:.2f}" for x in v)] for name, v, _ in rows]), legend([(name, c) for name, _, c in rows], "bar"))}
<ul>
<li><b>来源太少。</b>玻璃牌只能靠正义，钢铁牌只能靠战车，而塔罗牌有 22 种。正义平均每局只出现 {seen("c_justice"):.1f} 次，{claim(got("c_justice") > 0.5, f"出现时 {pct(got('c_justice'))} 都拿下")}；战车出现 {seen("c_chariot"):.1f} 次，拿下 {pct(got("c_chariot"))}。</li>
<li><b>它学会了省着用。</b>玻璃牌会碎。第 2、第 3 底注的小盲和大盲，打顺子和同花时手里的玻璃牌只打出去 {claim(easy[FULL] < easy[START] - 0.05, pct(easy[FULL]))}（训练前 {pct(easy[START])}），到 Boss 战打出去 {claim(hard[FULL] > easy[FULL] + 0.05, pct(hard[FULL]))}。</li>
<li><b>需要的时候基本没有漏用。</b>第 5 底注以后的 Boss 战，打顺子和同花时手里的玻璃牌 {pct(line(FULL, range(5, 9), ("Boss",), "out"))} 打了出去，本来能换进去却没打的只有 {claim(line(FULL, range(5, 9), ("Boss",), "missed") < 0.1, pct(line(FULL, range(5, 9), ("Boss",), "missed")))}，其余是点数或花色对不上。</li>
<li><b>钢铁牌做得还不好。</b>钢铁牌留在手里才有用，最好做在顺子用不到的点数上，比如 2、3、K、A。可是第 5 底注以后，它的钢铁牌有 {claim(middle > 0.5, pct(middle))} 是 5 到 10，正好是顺子最常用的点数（随便选也只有 {pct(6 / 13)}），结果打正经牌型时有 {pct(spent)} 被当普通牌打了出去。</li>
</ul>
<h3>有没有帮上忙</h3>
<p>直接把两类局放在一起比，看不出好处：进第 4 底注时没有这两种牌的局过了 {pct(rate(none))}，有 2 张以上的过了 {claim(rate(many) < rate(none) + 0.02, pct(rate(many)))}。但这样比不公平，有 2 张以上的局，最高的牌型平均低 {claim(level(many) < level(none), f"{level(none) - level(many):.1f}")} 级。只在牌型等级相同的局之间比，多一张牌相当于多升几级：</p>
{table(["", *(f"第 {a} 底注" for a in worth)], [[name, *(write(x[j]) for x in worth.values())] for j, name in enumerate(("1 张玻璃牌", "1 张钢铁牌"))])}
<p>{claim(all(x[0][0] > x[0][1] for x in worth.values()) and worth[7][0][0] > worth[4][0][0], "玻璃牌在每个底注都有用，而且越往后越值钱")}；{claim(worth[4][1][0] < worth[4][1][1] and worth[7][1][0] > worth[7][1][1], "钢铁牌要到后期才看得出作用")}。这里只扣掉了等级的影响，没有扣掉钱和别的差别，所以是参考值。± 是 95% 区间的一半。</p>
{fold("开打时的家底和过关比例", html(wealth(n)))}
<p>牌型等级的影响很明显：进第 5 底注时，最高的牌型{"，".join(f" {name}的局过 {pct(x[0] / x[1])}" for name, x in homes(n, 5, LEVELS).items() if x[1] >= 50)}。</p>"""


def shops(d):
    n, shown = d.trip[FULL], {k: reached(d.trip[k], 100) for k in (START, FULL)}
    antes, names = shown[FULL], [f"第 {a} 底注" for a in shown[FULL]]
    each = lambda k, key: [d.per(k, a, key, "visits") if a in shown[k] else None for a in antes]
    left, interest, hermit, rolls = ({k: each(k, key) for k in shown} for key in ("leave", ("income", "interest"), ("income", "hermit"), ("buy", "reroll")))
    earned = {k: [sum(d.per(k, a, ("income", x), "visits") for x in INCOME) if a in shown[k] else None for a in antes] for k in shown}
    top = np.ceil(max(left[FULL]) / 5) * 5
    chart = columns(names, [(label, left[k], c) for k, (label, c) in zip(shown, TWO)], top, np.arange(0, top + 1, 5), lambda x, *_: count(x), "每家店离店时留下的钱", unit="元")
    later = lambda v: [x for x in v[1:] if x is not None]  # 第 2 底注以后
    show = lambda v: ["" if x is None else count(x) for x in v]
    most = int(np.argmax(rolls[FULL]))
    offer = goods(d)[0]
    return f"""
<h2>商店和钱</h2>
<p><b>它学会了先存钱。</b>从第 2 底注起，训练前离店时平均只留 {min(later(left[START])):.0f} 到 {max(later(left[START])):.0f} 元，练完留 {claim(min(later(left[FULL])) > 2 * max(later(left[START])), f"{min(later(left[FULL])):.0f} 到 {max(later(left[FULL])):.0f}")} 元。</p>
{figure("每家店离店时留下多少钱", "同一个底注里三家店的平均。打过 Boss 以后的那家店算下一个底注。训练前走到第 6 底注以后的局太少，没有画。", chart, "", legend(TWO))}
{table(["每家店平均", *names], [[f"{what}，{label}", *show(x[k])] for what, x in (("利息（元）", interest), ("隐者翻倍（元）", hermit), ("总收入（元）", earned), ("刷新几次", rolls)) for k, (label, _) in zip(shown, TWO)])}
<p><b>存钱带来两笔收入。</b>一笔是利息，满 25 元时每个盲注 5 元；另一笔是隐者，它把手里的钱翻倍，最多加 20 元，手里没钱就没用。第 4 底注每家店的总收入从 {earned[START][3]:.1f} 元涨到 {claim(earned[FULL][3] > 1.5 * earned[START][3], f"{earned[FULL][3]:.1f}")} 元，其中利息多了 {interest[FULL][3] - interest[START][3]:.1f} 元，隐者多了 {hermit[FULL][3] - hermit[START][3]:.1f} 元。多出来的钱主要用来刷新货架，好多见到一些塔罗牌和主牌型的星球：第 {antes[most]} 底注每家店刷新 {rolls[FULL][most]:.1f} 次，训练前 {rolls[START][most]:.1f} 次。</p>
<p>存钱要隔几个盲注才有回报。起点策略的目标只到第 2 底注，一直没学会；目标放到第 8 底注以后才学会。这和你的判断一致：目标太近，中期的投资得不到奖励。</p>
{fold("每个底注的账：收入、花费、留下的钱", html(ledger(n)))}
<h3>货架上有什么，买了什么</h3>
<p>标准包每家店出现 {offer("standard"):.2f} 个，幻灵包 {offer("spectral"):.2f} 个，目前都不给买。</p>
{html(supply(n))}
{fold("每种塔罗牌出现几次、拿下多少、每个底注用掉几张", html(tarots(n)))}"""


def misled(d):
    """一直告诉它错的底注，掉了多少：{名目: 每次训练的变化}，和两个网络各自最多掉多少（区间不含 0 的才算）。"""
    lied = {f"{who}一直以为是第 {a} 底注": d.gain[f"{who}一直以为是第 {a} 底注"] for who, told in (("商店", SHOP_TOLD), ("出牌", PLAY_TOLD)) for a in told}
    worst = lambda who: max([-x.mean() for name, x in lied.items() if name.startswith(who) and interval(x)[2] < 0], default=0)
    return lied, worst("商店"), worst("出牌")


def telling(d):
    mean = lambda key, k: np.mean([[row[k] for row in t[key]] for t in d.told], 0)
    lied, shop, play = misled(d)
    hurt = sum(interval(x)[2] < 0 for name, x in lied.items() if name.startswith("商店"))
    kinds = SHOP[: len(d.told[0]["shop"][0])]  # 早先存的结果没有最后一类（标准包、幻灵包）
    choice = {name: mean("shop", k) for k, name in enumerate(kinds)}  # 商店里各类选择占多少：{名目: 当成第 1 到第 8 底注时的比例}
    go, roll, tarot = choice["离店"], choice["刷新"], choice["买塔罗牌、开塔罗包"]
    return f"""
<h2>网络分得清底注吗</h2>
<p>你担心网络看不出不同底注该用不同打法。现在的网络不是百万级，也不是 transformer：两个小的 MLP 合计约 {sum(d.size["main"]):.0f} 万个参数，“第几底注”是一个直接的输入。我用两种办法检查它有没有用上。</p>
<h3>同一个局面，只换底注</h3>
<p>牌组、钱、等级、货架、手牌都不动，只把底注编号和对应的目标分换掉。</p>
{table(["商店里，当成第几底注", *ANTES], [[name, *(pct(x) for x in mean("shop", k))] for k, name in enumerate(kinds)] + [["选择和原来不同的比例", *(pct(x) for x in mean("gap", 0))]])}
<p>同样的局面，当成第 1 底注时它有 {pct(go[0])} 选离店、{pct(roll[0])} 选刷新；当成第 8 底注时是 {pct(go[7])} 和 {pct(roll[7])}，买塔罗牌也从 {pct(tarot[0])} 变成 {pct(tarot[7])}。{claim(go[7] < go[0] - 0.1 and roll[7] > roll[0] + 0.03 and tarot[7] > tarot[0], "也就是前期先存钱，后期舍得花")}。</p>
{table(["战斗中，当成第几底注", *ANTES], [[name, *(pct(x) for x in mean("play", k))] for k, name in enumerate(("出牌", "弃牌", "用塔罗牌"))] + [["选择和原来不同的比例", *(pct(x) for x in mean("gap", 1))]])}
<h3>一直告诉它错的底注</h3>
<p>选择会变，不等于变得有用。所以再试一次：牌局不变，只骗网络，一直打到底，看平均少打过几个底注。骗商店网络时，底注编号和目标分一起换；骗出牌网络时只换编号，不然它连一手能不能过关都会看错。</p>
{table(["", "平均打过的底注变化"], [[name, "{:+.2f} [{:+.2f}, {:+.2f}]".format(*interval(x)).replace("-", "−")] for name, x in lied.items()])}
<p><b>商店网络分得清，而且换打法换得有用。</b>{len(SHOP_TOLD)} 种骗法里有 {claim(hurt > len(SHOP_TOLD) / 2, hurt)} 种明显变差，最多少打过 {shop:.2f} 个底注。</p>
<p><b>出牌网络受影响很小，</b>{claim(play < shop / 3, f"最多 {play:.2f} 个底注" if play else "看不出变差")}。可能是因为目标分和牌型等级已经告诉它该怎么打，底注编号只是多余的提示。</p>"""


def restrictions(d):
    n, rates, before = d.trip[FULL], boss_rates(d), boss_rates(d, START)
    share = lambda b, a, of=rates: of[b][a][0] / of[b][a][1]
    hard = sorted((b for b in rates if min(x[b].get(3, (0, 0))[1] if b in x else 0 for x in (rates, before)) >= 50), key=lambda b: share(b, 3))[:6]
    at4 = sorted((b for b in rates if rates[b].get(4, (0, 0))[1] >= 50), key=lambda b: share(b, 4))
    return f"""
<h2>Boss 的限制</h2>
<p>第 4 底注最难的是{"、".join(f"{full_name(b)}过 {pct(share(b, 4))}" for b in at4[:4])}；最容易的是{"、".join(f"{boss_name(b)}过 {pct(share(b, 4))}" for b in at4[:-3:-1])}。</p>
{html(bosses(n, 50, False))}
<p>不到 50 场的格子空着。</p>
<h3>第 3 底注最难的几个，训练前后</h3>
{table(["Boss（限制）", "起点", "练到第八底注"], [[full_name(b), pct(share(b, 3, before)), pct(share(b, 3))] for b in hard])}"""


def short(d):
    """只靠升级够不够打第八底注：按计分公式算每个底注需要顺子几级。"""
    n, base, late, final = d.trip[FULL], amounts(), far(d), (6, 7, 8)
    need = lambda a, hands, times=1: next(k for k in range(1, 99) if hands * grown("Straight", k) * times >= 2 * base[a])
    top = 1 + sum(n[a, "grown"] / n[a, "visits"] * (2 if a == 1 else 3) for a in ANTES)  # 走到第 8 底注的 Boss 之前，第 1 底注有 2 家店，后面每个底注 3 家
    big = lambda antes: sum(n[a, "Boss", "hand", h] for a in antes for h in HAND if H[h] <= H["Straight"]) / sum(n[a, "Boss", "games"] for a in antes)
    ideas = [(4, 1, "4 手全是顺子"), (2, 1, "2 手顺子"), (1, 1, "1 手顺子"), (2, 2, "2 手，各带 1 张玻璃牌"), (2, 4, "2 手，各带 2 张玻璃牌")]
    return f"""
<h2>离第八底注还差多少</h2>
<p>一般的 Boss 要在 4 次出牌里打满目标分。用 5 张普通牌打顺子，需要升到几级：</p>
{table(["", *ANTE], [
    ["Boss 的目标分", *(f"{2 * base[a]:,.0f}" for a in ANTES)],
    *([name, *(need(a, hands, times) for a in ANTES)] for hands, times, name in ideas),
    ["它实际的最高等级", *(count(d.per(FULL, a, "top level")) if a <= late else "" for a in ANTES)],
])}
<ul>
<li><b>等级不够。</b>按它现在升级的速度，走到第 8 底注的 Boss 时大约 {top:.0f} 级。上表最后一行更高，是因为能走到后面的局本来就升得快。</li>
<li><b>大牌打得太少。</b>第 6 到第 8 底注的 Boss 战里，顺子、同花或更大的牌型平均每场只打出 {big(final):.1f} 手，其余大多是拿去换牌的小牌。就算每场有 2 手顺子，也要 {claim(top < need(8, 2) - 2, need(8, 2))} 级才够。</li>
<li><b>缺直接乘倍率的牌。</b>2 手顺子每手带 1 张玻璃牌，要求从 {need(8, 2)} 级降到 {need(8, 2, 2)} 级，带 2 张降到 {need(8, 2, 4)} 级。这和你手打的经验一致：后期要靠玻璃牌、钢铁牌，光升级不够。</li>
</ul>"""


def ahead(d):
    chart, data, value = next_chart(d)
    of = lambda kind: sorted((n for n in value if n.startswith(kind)), key=lambda n: -value[n][0])
    write = lambda x: f"{x:+.2f}".replace("-", "−")
    say = lambda n: f"“{n.split('：')[-1]}”（{write(value[n][0])}）"
    clear, bad, offer = [n for n in of("优惠券") if value[n][1] > 0], [n for n in of("优惠券") if value[n][2] < 0], goods(d)[0]
    plain, red = (f"标准包：多一张{x} A" for x in ("普通", "红封玻璃"))
    left = min(d.per(FULL, a, "leave", "visits") for a in reached(d.trip[FULL], 100)[1:])
    return f"""
<h2>下一步加什么</h2>
<p>策略不变，开局白送一样东西，看平均多打过几个底注。策略没有练过怎么用它们，所以数字偏保守。白送有用也不等于买得到，还要看多久能遇到一次。</p>
{figure("开局白送一样东西值多少", f"每样 {d.gifted * len(d.seeds):,} 局，横线是 95% 区间。", chart, data, legend([("标准包里能开出的牌", "--s1"), ("幻灵牌的效果", "--s2"), ("优惠券", "--s3"), ("钱、强化牌", "--s0")], "dot"))}
<p>按“值多少”和“遇到几次”一起看，我建议的顺序：</p>
<ol>
<li><b>优惠券。</b>量过的 {len(of("优惠券"))} 种里有 {claim(len(clear) > 3, len(clear))} 种明显有用，前三名是{"、".join(map(say, clear[:3]))}。每个底注固定卖一张，10 元，从 16 种里随机。它从第 2 底注起离店平均留 {claim(left > 10, f"{left:.0f}")} 元以上，买得起；商店网络也只多了“买不买”这一个选择。{f"但是不能见到就买：{'、'.join(map(say, bad))}反而有害，因为挤掉了货架上的星球牌。" if bad else ""}</li>
<li><b>标准包。</b>多一张普通 A 值 {write(value[plain][0])}，多一张红封玻璃 A 值 {claim(value[red][0] > value[plain][0] + 0.1, write(value[red][0]))}，所以要学会挑。每家店平均有 {offer("standard"):.2f} 个标准包，里面每张牌有 10% 的机会是玻璃牌或钢铁牌，大约三包里有一包开得出来。这是塔罗牌之外最主要的来源。</li>
<li><b>幻灵包。</b>每家店只有 {offer("spectral"):.2f} 个，量过的效果也不大：{"、".join(map(say, of("幻灵")))}。</li>
</ol>
<p>黑洞（所有牌型各升一级）白送时值 {write(interval(d.gain[NEVER])[0])}，但是这个挑战禁掉了“灵魂”，黑洞跟着也不会出现，所以没有画。</p>"""


def closing(d):
    best = d.runs[d.seeds[int(np.argmax(d.p[FULL][:, 8]))]]
    cfg, spent = d.cfg[d.seeds[0]], np.mean([run[19]["seconds"] for run in d.logs]) / 60
    return f"""
<h2>这份结果有多可靠</h2>
<ul>
<li><b>开局都没用过。</b>成绩来自 {len(CONFIRM5):,} 个训练和调试都没碰过的开局，每次训练各打自己的 {GAMES:,} 个。主判据在正式训练结束之前就写好了。</li>
<li><b>区间包含两种运气。</b>95% 区间按 {len(d.seeds)} 次训练之间的差别算，开局又互不重复，所以重新训练的运气和牌局的运气都在里面。</li>
<li><b>逐步重放核对。</b>每个组合的前 {REPLAYED:,} 局从开局种子一步步重放，结果全部一致，商店里的每一笔收支也都对得上。</li>
<li><b>后面底注的局少。</b>走到第 7、第 8 底注的局不多，那两列的数字误差很大，只能看个大概。</li>
</ul>

<h2>可以自己试的命令</h2>
<p>先进入工作目录：<code>cd ~/balatro-rl-worktrees/exp-ante-one &amp;&amp; source .venv/bin/activate</code>。训练命令重复跑时要换一个 <code>--tag</code>，已有同名结果会报错，不会覆盖。</p>
{table(["想看什么", "命令"], [
    ["每个底注的完整统计（约 1 分钟）", f"<code>python -m training.studies.journey {best}</code>"],
    ["同一个局面只换底注，选择怎么变（约 1 分钟）", f"<code>python -m training.studies.whatif {best}</code>"],
    ["白送玻璃牌、钢铁牌值多少（约 1 分钟）", f"<code>python -m training.studies.full_evidence {best} --games 1000 --only 玻璃 钢铁</code>"],
    [f"自己练一次，更新 20 次（约 {spent:.0f} 分钟）", f"<code>python -m training.joint --start T-J33-s43-main --tarot 1 --goal 8 --curve {cfg['curve']} --lam {cfg['lam']} --warm 3 --practice 0 --games 600 --updates 20 --seed 92 --dev pilot --tag mine</code>"],
], text=True)}
<p>最后一条里，把 <code>--curve</code> 后面换成 flat 或 exp1.5，再换一个 <code>--tag</code>，就能自己比较奖励曲线。</p>"""


def body(d):
    return f"""<h1>整局训练：统计报告</h1>
<p class="sub">2026-12-26。目标是第八底注，没有小丑牌。“打过第几底注”都是指打过那个底注的 Boss，比例的分母是全部开局。</p>
{summary(d)}{trained(d)}{tried(d)}{results(d)}{stages(d)}{farthest(d)}{forged(d)}{shops(d)}{telling(d)}{restrictions(d)}{short(d)}{ahead(d)}{closing(d)}"""



