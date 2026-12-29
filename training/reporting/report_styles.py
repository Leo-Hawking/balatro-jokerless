"""两条奖励曲线各学到什么打法、三个策略怎么投票、通关的牌组改成了什么样，一个网页文件：python -m training.reporting.report_styles

没有新的训练，只读存好的对局，约 1 分钟写出 data/training/reports/ 里的第 9 份。要先跑完：

    python -m training.studies.remade trace；glance                             # 约 7 万局逐步重放，记下牌组的每一次改动；塔罗牌见到了拿几成
    python -m training.studies.ballots play shop | fight | cross；note          # 只投商店、只投出牌、三个策略打同一批开局、逐个局面记票
    python -m training.studies.relay play … --by plain | steep | vote          # 第 5 底注换人接着打
    python -m training.reporting.report_styles apart                             # 投票的对局也拆成家底和各种动作，约半分钟
"""

import gzip
import json
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS

from .. import vote
from ..replay import GHOST_NAME, HAND, TAROT_NAME
from ..rewards import worths
from ..studies import ballots, confirm_curve, relay, remade
from ..studies.confirm import interval
from ..studies.confirm_curve import PLAIN, STEEP
from ..studies.confirm_full import cleared, luck
from ..studies.confirm_plans import FIGHT, HOME, take_apart
from ..studies.journey import ANTES
from . import reports, sketch
from .charts import _hot, _svg, columns, dots, figure, fold, legend, lines, page, stack, table, tiles

TITLE = "奖励曲线、三个策略投票、通关牌组：打法统计"
S, F = HANDS.index("Straight"), HANDS.index("Flush")
SCHOOL = {"顺子": S, "同花": F}
TINT = {"顺子": "--s7", "同花": "--s8", PLAIN: "--s1", STEEP: "--s2"}
RANK = [*map(str, range(2, 11)), "J", "Q", "K", "A"]
hc, fc = {k: i for i, k in enumerate(HOME)}, {k: i for i, k in enumerate(FIGHT)}
minus = lambda s: s.replace("-", "−")
pct = lambda v, k=0: f"{100 * v:.{k}f}%"
head = ["", *(f"第 {a} 底注" for a in ANTES)]


# ---------------------------------------------------------------- 打法指标


ACTS = {
    "开塔罗包": ("pack", "arcana"), "开天体包": ("pack", "celestial"), "开标准包": ("pack", "standard"), "开幻灵包": ("pack", "spectral"), "从标准包拿牌": ("added", None), "买单张塔罗牌": ("tarot", None), "买单张星球牌": ("planet", None),
    "刷新货架": ("reroll", None), "买优惠券": ("voucher", None), "跳过盲注": ("skip", None), "卖掉消耗牌": ("sold", None), "用正义": ("used", "c_justice"), "用死神": ("used", "c_death"), "用倒吊人": ("used", "c_hanged_man"), "用战车": ("used", "c_chariot"), "用隐者": ("used", "c_hermit"), "用愚者": ("used", "c_fool"),
}  # fmt: skip
HAVE = {
    "最高的牌型几级": "top", "玻璃牌": "m_glass", "钢铁牌": "m_steel", "蓝封": "Blue", "红封": "Red", "金封": "Gold", "紫封": "Purple", "闪箔": "foil", "镭射": "holo", "多彩": "polychrome", "牌组张数": "size",
    "最多的点数几张": "rank", "最多的花色占几成": "suit", "手牌上限": "room",
}  # fmt: skip


def measures(x, stage):
    """一批对局 → {(指标, 底注): 数}。分母是走到那个底注的局数。x 是 take_apart 的结果。"""
    out, homes, fights, by = {}, x["homes"], x["fights"], defaultdict(float)
    n = {a: max((stage >= 3 * (a - 1)).sum(), 1) for a in ANTES}
    for k, v in x["did"].items():
        a = min(max(k[0], 1), 8)
        by[a, k[1], k[2]] += v
        by[a, k[1], None] += v
    for a in ANTES:
        out |= {(zh, a): by[a, *k] / n[a] for zh, k in ACTS.items()}
        out["离店时剩几元", a] = by[a, "money", ""] / max(by[a, "leave", ""], 1)
        home, fight = homes[homes[:, 1] == a], fights[fights[:, 1] == a]
        out |= {(zh, a): home[:, hc[k]].mean() for zh, k in HAVE.items()}
        out |= {(zh, a): fight[:, fc[k]].mean() for zh, k in {"每个盲注出几手": "plays", "每个盲注弃几次": "discards"}.items()}
        out["一手就过关", a] = (fight[fight[:, fc["won"]] == 1, fc["plays"]] == 1).mean()
        out["过这个底注的机会", a] = (stage >= 3 * a).sum() / n[a]
    return out


read = lambda f: pickle.loads(f.read_bytes())


def apart():
    """投票、只投一半、三个策略互打的对局，都拆成家底、每个盲注和各种动作，存在动作记录旁边。拆过的跳过。自己那批开局只拆投票也打过的前 2,048 局。"""
    unzip = lambda f: pickle.loads(gzip.decompress(f.read_bytes()))
    for s in ballots.RUNS:
        if not (out := ballots.OUT / f"own-{s}.pkl").exists():
            out.write_bytes(pickle.dumps(take_apart(ballots.openings(s), unzip(confirm_curve.path(s, PLAIN, "-logs.pkl.gz"))[: ballots.GAMES], workers=8)))
            print(f"拆好 {out}", flush=True)
    for f in [*(x for who in ("start", "plain", "steep") for x in sorted((vote.OUT / who).glob("*.npz"))), *sorted(ballots.OUT.glob("*.npz"))]:
        if f.stem != "note" and not (out := f.with_suffix(".pkl")).exists():
            out.write_bytes(pickle.dumps(take_apart(np.load(f)["root"].tolist(), unzip(f.with_name(f"{f.stem}-logs.pkl.gz")), workers=8)))
            print(f"拆好 {f}", flush=True)


def lump(files):
    """几批对局合成一批：(take_apart 的结果, 每局打过几个盲注)。files：[(npz, pkl)]。"""
    got = [(np.load(a)["stage"], read(b)) for a, b in files]
    did = Counter()
    for _, x in got:
        did.update(x["did"])
    return {"did": did, "homes": np.concatenate([x["homes"] for _, x in got]), "fights": np.concatenate([x["fights"] for _, x in got])}, np.concatenate([s for s, _ in got])


class Curves:
    """两条曲线：三次训练各一对，再加一对投票。"""

    def __init__(self):
        self.pairs = {}
        for s in confirm_curve.RUNS:
            self.pairs[s] = [measures(read(confirm_curve.path(s, n, ".pkl")), confirm_curve.load(s, n)) for n in (PLAIN, STEEP)]
        self.pairs["投票"] = [measures(*lump([(f, f.with_suffix(".pkl")) for f in sorted((vote.OUT / who).glob("*.npz"))])) for who in ("plain", "steep")]
        self.p = {n: confirm_curve.gather(n) for n in (PLAIN, STEEP)}

    def mean(self, zh, a, which):
        """三次训练的平均。which：0 现在的曲线，1 是 1.5 倍。"""
        return np.mean([self.pairs[s][which][zh, a] for s in confirm_curve.RUNS])

    def gaps(self, zh, a):
        """1.5 倍减现在，三次训练和投票各一个数。"""
        return np.array([steep[zh, a] - plain[zh, a] for plain, steep in self.pairs.values()])

    def same(self, zh, a):
        d = self.gaps(zh, a)
        return (d > 0).all() or (d < 0).all()

    def row(self, zh, form="{:.2f}"):
        """现在 → 1.5 倍，四组方向都一致的加粗。"""
        cells = []
        for a in ANTES:
            text = f"{form.format(self.mean(zh, a, 0))} → {form.format(self.mean(zh, a, 1))}"
            cells.append(f"<b>{text}</b>" if self.same(zh, a) else text)
        return [zh, *cells]


def curves(c, grid):
    """第一节：1.5 倍曲线学到的打法。"""
    xs = np.array(ANTES)
    pack, cash = ([np.array([c.mean(zh, a, k) for a in ANTES]) for k in (0, 1)] for zh in ("开标准包", "离店时剩几元"))
    two = lambda ys, top, step, form, what: lines(xs, [(PLAIN, ys[0], "--s1"), (STEEP, ys[1], "--s2")], 0, top, np.arange(0, top + step / 2, step), ANTES, lambda v, tip=False: form.format(v), lambda v: f"{v:.0f}", what, note="第几底注", height=280)
    key = legend([(PLAIN, "--s1"), (STEEP, "--s2")])
    gap = [100 * np.array([c.gaps("过这个底注的机会", a)[k] for a in ANTES]) for k in (slice(0, 3), 3)]
    single, voted = gap[0].mean(1), gap[1]
    most = np.ceil(max(np.abs(single).max(), np.abs(voted).max()))
    say = lambda v, tip=False: minus(f"{v:+.1f}" if tip else f"{v:+.0f}" if v else "0")
    pass_gap = lines(xs, [("三次训练平均", single, "--s2"), ("三个投票", voted, "--ink")], -most, most, np.arange(-most, most + 0.1, 1), ANTES, say, lambda v: f"{v:.0f}", "过这个底注的机会差几个百分点", mark=(0, "一样"), note="第几底注", height=280)
    late = ("蓝封", "红封", "金封", "紫封", "闪箔", "镭射", "多彩")
    stock = columns(late, [(PLAIN, [c.mean(z, 8, 0) for z in late], "--s1"), (STEEP, [c.mean(z, 8, 1) for z in late], "--s2")], 1.5, (0, 0.5, 1, 1.5), lambda v: f"{v:.1f}" if v in (0, 0.5, 1, 1.5) else f"{v:.2f}", "走到第 8 底注时每样几张", unit="张")
    rows = [c.row(z, f) for z, f in (("开标准包", "{:.2f}"), ("从标准包拿牌", "{:.2f}"), ("离店时剩几元", "{:.0f}"), ("买单张塔罗牌", "{:.2f}"), ("刷新货架", "{:.1f}"), ("开塔罗包", "{:.2f}"), ("开天体包", "{:.2f}"), ("用死神", "{:.2f}"), ("卖掉消耗牌", "{:.2f}"))]
    keep = [c.row(z, f) for z, f in (("蓝封", "{:.2f}"), ("红封", "{:.2f}"), ("金封", "{:.2f}"), ("镭射", "{:.2f}"), ("多彩", "{:.2f}"), ("玻璃牌", "{:.2f}"), ("钢铁牌", "{:.2f}"), ("牌组张数", "{:.1f}"), ("最多的点数几张", "{:.1f}"), ("最高的牌型几级", "{:.1f}"))]
    chance = [["现在 → 1.5 倍", *(f"{pct(c.mean('过这个底注的机会', a, 0))} → {pct(c.mean('过这个底注的机会', a, 1))}" for a in ANTES)], *([f"差，{'训练 ' + str(s) if s != '投票' else s}", *(minus(f"{100 * c.gaps('过这个底注的机会', a)[i]:+.1f}") for a in ANTES)] for i, s in enumerate(c.pairs))]
    names = (*ACTS, "离店时剩几元", *HAVE)
    three = np.array([[c.gaps(z, a)[:3] for a in ANTES] for z in names])  # 指标 × 底注 × 训练。投票由这三次训练组成，不能再当成独立的一对来数
    agree = lambda x: int(((x > 0).all(-1) | (x < 0).all(-1)).sum())
    swapped = sorted(agree(three * f) for f in ((1, 1, -1), (1, -1, 1), (-1, 1, 1)))
    return f"""<h2 id="curve">1.5 倍曲线学到了什么</h2>
<p>三次训练各有一对（现在的曲线、1.5 倍曲线），打同样的开局。比了 {len(names)} 样指标、8 个底注，一共 {len(names) * 8} 格，三次训练方向全都一致的有 {agree(three)} 格。作为对照，把其中一次训练的两条曲线对调，一致的只剩 {swapped[0]} 到 {swapped[-1]} 格，所以两条曲线的打法确实不一样。下面表里加粗的，是连两组投票在内，方向也都一致的。</p>
{figure("标准包：每个底注都开得更多，越往后差得越多", "走到这个底注的局，平均在这个底注开几个。", two(pack, 1.2, 0.2, "{:.1f}", "每个底注开几个标准包"), "", key)}
{figure("钱：每个底注离店时都多留几块", "平均剩几元。5 元一档利息，25 元封顶。", two(cash, 35, 5, "{:.0f}", "离店时剩几元"), "", key)}
{fold("各种动作，每个底注平均几次（现在 → 1.5 倍）", table(head, rows))}
{figure("走到第 8 底注时，牌组里的蜡封和版本", "三次训练的平均。", stock, table(head, keep), key)}
{figure("代价和收获", "走到这个底注的局里，有几成能打过它的 Boss。1.5 倍减现在，百分点。", pass_gap, table(head, chance), legend([("三次训练平均", "--s2"), ("三个投票", "--ink")]))}
<h3>攒下的家底值多少</h3>
<p>前 4 个底注由一个策略打，第 5 底注开始换另一个接着打，没看到的牌重新抽，每个局面打两遍。横着看是家底不变、换人打，竖着看是同一个人接不同的家底：</p>
{grid}
{handed()}
<h3>1.5 倍、1.4 倍，还是 1.3 倍</h3>
{weights()}
<p>1.3 倍和现在的曲线，前 4 个、后 2 个底注的分量几乎一样，换过去等于没换。1.4 倍在中间，前期给的分比 1.5 倍多四分之一。</p>"""


def weights():
    """各条曲线给每个底注多少分。"""
    names = {"现在的曲线": "line2", "1.3 倍": "exp1.3", "1.4 倍": "exp1.4", "1.5 倍": "exp1.5"}
    rows = [[zh, *(f"{100 * v:.1f}" for v in w), f"{100 * w[:4].sum():.0f}", f"{100 * w[6:].sum():.0f}"] for zh, w in ((zh, worths(k, 8)) for zh, k in names.items())]
    return table(["一局 100 分，第几底注给几分", *map(str, ANTES), "前 4 个", "后 2 个"], rows)


# ---------------------------------------------------------------- 接力


def relays():
    """前 4 个底注一个策略打，第 5 底注起换另一个。"""
    got = {(w, by): np.array([[(x == 24).mean(), (x // 3).mean()] for x in (relay.load(s, w, by)[1] for s in confirm_curve.RUNS)]) for by, takes in relay.TAKES.values() for w in takes}
    n = sum(relay.load(s, w, by)[1].size for by, takes in relay.TAKES.values() for w in takes for s in confirm_curve.RUNS)
    cell = lambda w, by: f"{pct(got[w, by][:, 0].mean(), 1)}，过 {got[w, by][:, 1].mean():.2f} 个" if (w, by) in got else ""
    rows = [[f"{w}攒的家底", *(cell(w, by) for by in (PLAIN, STEEP, relay.VOTE))] for w in (PLAIN, STEEP, relay.VOTE)]
    return table(["第 5 底注开始时接手", f"{PLAIN}接着打", f"{STEEP}接着打", "三个投票接着打"], rows), n


def span(x, error):
    """三次训练各一个数、各自的标准误 → 平均和区间，带正负号。"""
    return minus("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(round(float(v), 1) + 0.0 for v in interval(x, error))))


def more(x, error):
    """同上，写在“多”“少”后面：不带正号。"""
    return minus("{:.1f} 个百分点 [{:.1f}, {:.1f}]".format(*interval(x, error)))


def handed():
    """接力说明了什么：家底值多少，后期的打法值多少。"""
    pairs = [(f"{STEEP} 减 {PLAIN}", PLAIN, relay.paired(STEEP, PLAIN, PLAIN)), (f"{STEEP} 减 {PLAIN}", STEEP, relay.paired(STEEP, PLAIN, STEEP)), ("三个投票 减 单个策略", "三个投票", relay.paired(relay.VOTE, PLAIN, relay.VOTE))]
    rows = [[name, by, *(span(x[:, k], e[:, k]) for k in range(3))] for name, by, (x, e) in pairs]
    (mine, e1), (other, e2) = pairs[0][2], pairs[1][2]
    late, play = relay.swapped(relay.VOTE, PLAIN, PLAIN), relay.swapped(STEEP, PLAIN, PLAIN)
    return f"""<p>走到第 5 底注的局两边不一样多，直接比会把“弱的局早就输了”算成家底好。所以再看两边都走到第 5 底注的那些开局，单位是百分点，方括号是 95% 区间：</p>
{table(["谁的家底", "谁接着打", "走到第 5 底注的", "两边都走到的开局，通关", "全部开局，通关"], rows)}
<ul><li><b>1.5 倍曲线攒的家底更好。</b>同样的开局、同一个策略接手，现在的曲线接手多通关 {more(mine[:, 1], e1[:, 1])}，1.5 倍曲线接手多 {more(other[:, 1], e2[:, 1])}。三次训练、两种接手，一共比了六次，{side(np.r_[mine[:, 1], other[:, 1]])}。</li>
<li><b>前期的代价把它抵消了。</b>走到第 5 底注的少 {more(-mine[:, 0], e1[:, 0])}，摊到全部开局，通关只差 {span(mine[:, 2], e1[:, 2])} 和 {span(other[:, 2], e2[:, 2])}。通关率拉不开，看来是这个原因。</li>
<li><b>后期怎么打，还分不出谁好。</b>接同样的家底，1.5 倍曲线接手比现在的曲线接手差 {span(*play)}，方向偏向 1.5 倍。</li>
<li><b>投票的好处主要在后期。</b>接同样的家底，投票接手比单个策略接手多通关 {more(*late)}。</li></ul>"""


def side(x):
    """几次比较里有几次是正的。"""
    return "全是正的" if (x > 0).all() else f"{(x > 0).sum()} 次是正的"


def gain(a, b, k):
    """两组各三批开局，一行是过各底注的比例和平均过几个，第 k 列差多少：平均和区间。"""
    error = np.hypot(luck(a, ballots.GAMES), luck(b, ballots.GAMES))[:, k]
    if k == 8:
        return minus("{:+.2f} [{:+.2f}, {:+.2f}]".format(*interval(a[:, k] - b[:, k], error)))
    return span(100 * (a[:, k] - b[:, k]), 100 * error)


# ---------------------------------------------------------------- 三个策略


NAMES = dict(zip(ballots.RUNS, sketch.WHO))
VOTED = "三个投票"


def whole(x, stage):
    """一批对局 → {指标: 数}，不分底注。次数的分母是一共走进了几个底注。"""
    n, by, f = sum((stage >= 3 * (a - 1)).sum() for a in ANTES), defaultdict(float), x["fights"]
    for k, v in x["did"].items():
        by[k[1], k[2]] += v
        by[k[1], None] += v
    won, plays = f[:, fc["won"]] == 1, f[:, fc["plays"]]
    weak = sum(by["voucher", k] for k in WEAK)
    return {zh: by[k] / n for zh, k in ACTS.items()} | {
        "离店时剩几元": by["money", ""] / by["leave", ""], "每个盲注出几手": plays.mean(), "每个盲注弃几次": f[:, fc["discards"]].mean(), "每次弃几张": f[:, fc["thrown"]].sum() / f[:, fc["discards"]].sum(), "一手就过关": (plays[won] == 1).mean(),
        "打顺子占出牌": f[:, fc["打Straight"]].sum() / plays.sum(), "打同花占出牌": f[:, fc["打Flush"]].sum() / plays.sum(), "打高牌占出牌": f[:, fc["打High Card"]].sum() / plays.sum(), "买没用的优惠券": weak / n,
    }  # fmt: skip


WEAK = ("v_hone", "v_directors_cut", "v_tarot_merchant", "v_planet_merchant", "v_seed_money", "v_magic_trick", "v_blank")


class Trio:
    """三个策略打同样的 6,144 个开局，和三个一起投票的比。"""

    def __init__(self):
        runs = list(ballots.RUNS)
        self.blocks = np.array([[ballots.alone(s, t) for t in runs] for s in runs])  # 策略 × 哪批开局 × 局
        self.pool = np.array([ballots.pooled(t) for t in runs])
        file = lambda s, t: ballots.OUT / (f"own-{s}.pkl" if s == t else f"cross-{s}-{t}.pkl")
        self.rate = [[whole(read(file(s, t)), ballots.alone(s, t)) for t in runs] for s in runs]
        self.voted = [whole(read(vote.OUT / "plain" / f"{t}.pkl"), ballots.pooled(t)) for t in runs]
        self.half = {m: [whole(read(ballots.OUT / f"{m}-{t}.pkl"), ballots.load(f"{m}-{t}")) for t in runs] for m in ("shop", "fight")}
        x = np.load(ballots.OUT / "note.npz")
        self.shop, self.play, self.games = x["shop"], x["play"], len(x["stage"])
        self.cases = json.loads((ballots.OUT / "examples.json").read_text())

    def of(self, i, zh):
        """第 i 个策略的一个指标，三批开局的平均。i = 3 是投票。"""
        return np.mean([x[zh] for x in (self.voted if i == 3 else self.rate[i])])


def structure(t):
    """三个策略的结构。"""
    from ..replay import network, store

    run = ballots.RUNS[111]
    n = sketch.count(network(run), store(run, raw=True))
    one = n["play"] + n["shop"]
    shot = []
    for x, title, say in zip(t.cases, (
        "例一：三个各想各的", "例二：一个想跳盲，另外两个不肯", "例三：手里已经是同花，要不要拆"), (
        "第 2 底注的商店，手里 14 元。策略一想买优惠券，策略二想开天体包，策略三想离店。平均以后开天体包：只有它没被谁排除，给得最少的也有 5%。",
        "第 5 底注选盲注。策略二想跳过去拿经济标签，另外两个几乎不考虑，它被否决。",
        "第 2 底注小盲注，手里 {hand}，还要 800 分，剩 4 次出牌、1 次弃牌。策略一想把这副黑桃同花拆掉再弃一次，策略三想直接打，平均以后直接打。")):  # fmt: skip
        rows = [(name, odds, mean) for name, odds, mean in x["rows"]]
        shot.append(figure(title, say.format(hand=" ".join(x["hand"])), sketch.ballot(rows, 0)))
    return f"""<h2 id="shape">三个策略的结构</h2>
<p>三个策略是三次独立训练各自的结果。结构一模一样，参数完全不同：从随机的初始参数开始就分开练，中间没有交换过任何东西，只有打牌的时候才放到一起。</p>
{figure("三条线，各练各的", "从左到右是训练的先后。", sketch.lanes())}
<p>每个策略里有两个网络，合起来 {one:,} 个参数，三个策略一共 {3 * one / 1e4:.0f} 万个。</p>
{figure("一个策略：两个网络，各管一段", "在盲注里由出牌网络决定，别的时候由商店网络决定。", sketch.policy(n))}
{figure("出牌网络里面", "数字是参数个数。每张牌先各自变成 64 个数再相加，牌的先后不影响结果。", sketch.inside_play(n))}
{figure("商店网络里面", "能选的东西每格单独打分，所以货架上有几样都能处理。", sketch.inside_shop(n))}
<h3>投票怎么接起来</h3>
{figure("每走一步，三个策略各打一次分", "投票不需要训练，也不改参数，代价是每一步要算三遍。", sketch.voting())}
<p>先对概率取对数再平均，等于把三个概率相乘。所以一个做法要当选，得三个都不反对；只有一个策略喜欢、另外两个给 1% 以下的，基本选不上。下面是同一局里的三个真实局面，条长是每个策略给这个做法的概率：</p>
{"".join(shot)}"""


def dotted(t):
    """各种动作，每个策略和投票比三个的平均多几成。"""
    rows = []
    for zh in ("卖掉消耗牌", "用战车", "买单张星球牌", "刷新货架", "用死神", "用愚者", "跳过盲注", "打同花占出牌", "离店时剩几元", "开塔罗包"):
        v = [t.of(i, zh) for i in range(4)]
        mean = np.mean(v[:3])
        show = (lambda x: pct(x)) if "占" in zh else (lambda x: f"{x:.0f} 元") if "元" in zh else (lambda x: f"{x:.2f}")
        off = [100 * (x / mean - 1) for x in v]
        rows.append((zh, [(off[3], "--ink", "bar"), *((d, c, False) for d, c in zip(off, sketch.TINT))], (min(off), max(off), "--grid"), [[show(x), name, c] for x, name, c in zip(v, (*sketch.WHO, VOTED), (*sketch.TINT, "--ink"))]))
    return rows


def differ(t, d_):
    """三个策略差在哪。"""
    each = [np.array([cleared(x) for x in t.blocks[i]]).mean(0) for i in range(3)] + [np.array([cleared(x) for x in t.pool]).mean(0)]
    rows = [[f"<b>{name}</b>" if i == 3 else name, *(pct(v, 1) for v in x[:-1]), f"{x[-1]:.2f}"] for i, (name, x) in enumerate(zip((*sketch.WHO, VOTED), each))]
    kinds = {name: ballots.kinds(t.shop[t.shop[:, 2] == i, 3:6]) for i, name in enumerate(ballots.SITUATIONS)}
    loose = ballots.kinds(ballots.chosen(t.play, True)[:, :3])
    strict = ballots.kinds(ballots.chosen(t.play)[:, :3])
    ink = lambda k: f"color-mix(in srgb, var(--ink) {k}%, var(--card))"
    parts = [("三个一样", ink(14), "var(--ink)"), ("2 比 1", ink(45), "var(--ink)"), ("各想各的", ink(80), "var(--card)")]
    split = lambda k: [(k == j).mean() for j in (1, 2, 3)]
    order = ["选盲注", "幻灵包", "天体包", "塔罗包", "标准包", "货架前"]
    bar = [({"选盲注": "选盲注，打还是跳", "货架前": "货架前"}.get(o, f"拆{o}"), split(kinds[o]), [[f"{len(kinds[o]) / t.games:.0f} 次", "平均每局"]]) for o in order] + [("出牌、弃牌", split(loose), [[f"{len(loose) / t.games:.0f} 次", "平均每局"], [pct((strict == 1).mean()), "连同点数的哪一张也算，三个一样的"]])]
    keys = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for n, c, _ in parts)
    acts, top = dotted(t), 30
    best = max(x[7] for x in each[:3])
    many = (t.blocks == 24).sum(0).reshape(-1)
    d = {zh: [t.of(i, zh) for i in range(4)] for zh in ("刷新货架", "离店时剩几元", "每次弃几张", "打同花占出牌")}
    school = [np.mean(d_.school[d_.won & (d_.group == k)] == S) for k in range(3)]
    steady = sum(len(lean(t, zh)) > 0 for zh in t.voted[0])
    data = [[zh, *(tip[0] for tip in tips), "、".join(f"{name}最{'多' if d > 0 else '少'}" for name, d in lean(t, zh))] for zh, _, _, tips in acts]
    return f"""<h2 id="differ">三个策略差在哪</h2>
<p>让三个策略打同样的 {t.pool.size:,} 个开局：</p>
{table(["过第几底注", *map(str, ANTES), "平均过几个"], rows)}
<p>策略一明显弱一些，三批开局里都是最低；策略二、三差不多。投票比最好的那个还高 {100 * (each[3][7] - best):.1f} 个点。</p>
<p>开局相同，结果却很少相同：三个都通关的开局只有 {pct((many == 3).mean())}，一个都没通关的有 {pct((many == 0).mean())}，和互不相干时差不多。动作只要有一步不同，后面抽到的牌就全变了，所以单看哪几局赢了，看不出策略的长短，得看习惯和每一步的分歧。</p>
{figure("同一个局面，三个策略想的一样吗", f"由投票来打 {t.games} 局，走过 {len(t.shop):,} 个商店局面、{len(t.play):,} 个战斗局面，每个都问三个策略各最想做什么。出牌、弃牌只看选了哪些点数，同点数的牌换一张不算不同。", stack(bar, parts, "三个策略意见一致的比例"), table(["", "平均每局几次", *(p[0] for p in parts)], [[n, tip[0][0], *map(pct, s)] for n, s, tip in bar]), f'<div class="legend">{keys}</div>')}
{figure("各有各的习惯", "每个底注平均几次，比三个策略的平均多几成。悬停看次数。", dots(acts, -top, top, range(-top, top + 1, 10), lambda v: minus(f"{v:+.0f}%") if v else "平均", "各种动作比平均多几成", left=150, step=32), table(["每个底注平均", *sketch.WHO, VOTED, "三批开局都是"], data), f'<div class="legend">{"".join(f'<span><i class="dot" style="background:var({c})"></i>{n}</span>' for n, c in zip(sketch.WHO, sketch.TINT))}<span><i style="background:var(--ink);width:5px"></i>{VOTED}</span></div>')}
<p>大方向一样：通关都主要靠顺子，三个策略各占 {pct(school[0])}、{pct(school[1])}、{pct(school[2])}。差的是习惯，而且很稳定：查了 {len(t.voted[0])} 项，有 {steady} 项在三批开局里都是同一个策略最多或最少，光凭运气大约只会有 {len(t.voted[0]) * 7 / 36:.0f} 项。</p>
<ul><li><b>策略一</b>：刷新最少，每个底注 {d['刷新货架'][0]:.1f} 次；弃牌一次弃得最多，平均 {d['每次弃几张'][0]:.1f} 张；出同花最多，占出牌的 {pct(d['打同花占出牌'][0])}。</li>
<li><b>策略二</b>：刷新最多，每个底注 {d['刷新货架'][1]:.1f} 次；最爱卖消耗牌；最偏顺子，同花只占出牌的 {pct(d['打同花占出牌'][1])}。</li>
<li><b>策略三</b>：最会存钱，离店平均剩 {d['离店时剩几元'][2]:.1f} 元，另外两个是 {d['离店时剩几元'][0]:.1f} 和 {d['离店时剩几元'][1]:.1f} 元；直接买单张星球牌、塔罗牌最多，战车、死神、倒吊人用得最多。</li></ul>"""


def overruled(acts, odds):
    """三个策略和投票各选了什么（行 × 4）、三个策略给这四个选择的概率（行 × 3 × 4）→ 投票听谁的。"""
    mine, vote_ = acts[:, :3], acts[:, 3]
    n, out = ballots.kinds(mine), mine != vote_[:, None]
    two, major = n == 2, np.median(mine, 1)  # 三个数里有两个一样，中位数就是多数那个
    own, his = odds[:, range(3), range(3)], odds[:, :, 3]
    return {"split": (n > 1).mean(), "two": two.mean(), "three": (n == 3).mean(), "major": (major == vote_)[two].mean(), "minor": ((major != vote_) & ~out.all(1))[two].mean(), "out": out.mean(), "own": np.median(own[out]), "his": np.median(his[out]), "sure": np.median(own[(two & (major != vote_))[:, None] & ~out])}


def stronger(t, d_):
    """投票为什么变强。"""
    voted_school = np.mean(d_.school[d_.won & (d_.group == 3)] == S)
    got = ballots.gather()
    base = got["都不投"]
    rows = [[k, *(pct(v, 1) for v in x.mean(0)[:-1]), f"{x[:, -1].mean():.2f}"] for k, x in got.items()]
    more = [[f"{k}，多几个百分点", *(gain(x, base, i) for i in (0, 3, 7, 8))] for k, x in list(got.items())[1:]]
    shop, play = overruled(t.shop[:, 3:7], t.shop[:, 11:23].reshape(-1, 3, 4)), overruled(ballots.chosen(t.play, True), t.play[:, 21:33].reshape(-1, 3, 4))
    p8 = {k: 100 * x[:, 7].mean() for k, x in got.items()}
    each = lambda m, zh: np.mean([x[zh] for x in m])
    span = {zh: [t.of(i, zh) for i in range(3)] for zh in CHANGED}
    solo = {zh: np.mean(v) for zh, v in span.items()}
    less = lambda zh: pct(1 - each(t.half["shop"], zh) / solo[zh])
    table2 = []
    for zh, v in solo.items():
        form, low, high = CHANGED[zh], min(span[zh]), max(span[zh])
        cells = [f"{v:{form}}", f"{low:{form}} 到 {high:{form}}"]
        for group in (t.half["shop"], t.half["fight"], t.voted):
            now = each(group, zh)
            cells.append(f"<b>{now:{form}}</b>" if not low <= now <= high and abs(now / v - 1) > 0.02 else f"{now:{form}}")
        table2.append([zh, *cells])
    return f"""<h2 id="stronger">投票为什么变强</h2>
<p>让投票只管一半，另一半还用原来那个策略。只有商店投票，通关率从 {p8["都不投"]:.1f}% 到 {p8["只有商店投票"]:.1f}%；只有出牌投票到 {p8["只有出牌投票"]:.1f}%；两边都投到 {p8["都投"]:.1f}%，接近两份加起来。两边都有份，谁也不是多余的。</p>
{table(["过第几底注", *map(str, ANTES), "平均过几个"], rows)}
{fold("差距和区间", table(["", "过第 1 底注", "过第 4 底注", "通关", "平均过几个"], more))}
<h3>分歧多半是一个对两个</h3>
{table(["", "意见不一致", "2 比 1 时听多数", "听少数", "每个策略被否决", "它给自己想做的", "它给投票选的"], [[n, pct(x["split"]), pct(x["major"]), pct(x["minor"]), pct(x["out"]), pct(x["own"]), pct(x["his"])] for n, x in (("商店、拆包、选盲注", shop), ("出牌、弃牌", play))])}
<p>商店里每 10 个局面，有 {10 * shop["split"]:.0f} 个三个策略想的不一样，其中 {pct(shop["two"] / shop["split"])} 是一个策略自己一个想法、另外两个想的相同。这种时候 {pct(shop["major"])} 听多数的；剩下的多半是少数那个特别有把握，给自己的做法 {pct(shop["sure"])}，另外两个也没有完全反对。被否决的策略自己并不犹豫：想做的那件事它给了 {pct(shop["own"])}，投票选的它只给 {pct(shop["his"])}。出牌、弃牌的分歧轻一些，常常是几种做法本来就差不多。</p>
<h3>打法上变了什么</h3>
{table(["每个底注平均", "单个策略", "三个策略的范围", "只有商店投票", "只有出牌投票", "都投"], table2)}
<p>加粗的是超出了三个策略的范围，比谁都多或者比谁都少。两半各管各的：</p>
<ul><li>商店投票以后，卖消耗牌少了 {less("卖掉消耗牌")}，跳盲少了 {less("跳过盲注")}，没用的优惠券不买了。这些事平时就少见，往往只有一个策略想做，正好被否决。刷新和塔罗包多了。</li>
<li>出牌投票以后，每个盲注少出几手，一手就过关的多了，剩下的出牌次数结算成钱。</li></ul>
<p>流派没有变，投票通关的 {pct(voted_school)} 还是顺子。所以投票没有学到新打法，它是把三个策略各自的失误去掉了。</p>"""


CHANGED = {"卖掉消耗牌": ".2f", "跳过盲注": ".2f", "买没用的优惠券": ".3f", "刷新货架": ".2f", "开塔罗包": ".2f", "用隐者": ".2f", "每个盲注出几手": ".2f", "一手就过关": ".1%", "每次弃几张": ".2f", "打高牌占出牌": ".1%", "离店时剩几元": ".1f"}


def lean(t, zh):
    """三批开局里都是最多或最少的策略。"""
    x = np.array([[t.rate[i][b][zh] for b in range(3)] for i in range(3)])
    out = []
    for i in range(3):
        rest = np.delete(x, i, 0)
        if (x[i] > rest.max(0)).all():
            out.append((sketch.WHO[i], 1))
        elif (x[i] < rest.min(0)).all():
            out.append((sketch.WHO[i], -1))
    return out


# ---------------------------------------------------------------- 牌组


class Decks:
    """全部追踪过的对局。school 是最后两个底注靠什么牌型得分，main 是每个底注靠什么得分。"""

    def __init__(self):
        got, shift = defaultdict(list), 0
        for key in remade.cases():
            x = np.load(remade.path(key))
            for k in ("decks", "hands", "stage"):
                got[k].append(x[k])
            who = {(PLAIN, s): i for i, s in enumerate(ballots.RUNS)} | {("vote-plain", s): 3 for s in ballots.RUNS}
            got["group"].append(np.full(len(x["stage"]), who.get(key, -1)))
            for k in ("moves", "aims", "offers"):
                y = x[k].copy()
                y[:, 0] += shift
                got[k].append(y)
            shift += len(x["stage"])
        self.decks, self.hands, self.stage, self.moves, self.aims, self.offers = (np.concatenate(got[k]) for k in ("decks", "hands", "stage", "moves", "aims", "offers"))
        self.group = np.concatenate(got["group"])  # 0、1、2 是现在的曲线练出来的三个策略，3 是它们投票，-1 是别的
        self.won = self.stage == 24
        late = self.hands[:, 7:9].sum(1)
        self.school = np.where(late.sum(1) > 0, late.argmax(1), -1)
        self.main = np.where(self.hands.sum(2) > 0, self.hands.argmax(2), -1)
        self.win = {zh: self.won & (self.school == h) for zh, h in SCHOOL.items()}
        self.path = {zh: [shape(self.decks[on, a][self.decks[on, a, 0] != remade.NONE]) for a in range(9)] for zh, on in self.win.items()}

    def rate(self, zh, who, clean=False, source=False):
        """通关局里，这张牌挑中各个点数的次数 ÷ 从当时手里随便挑会挑中的次数。source 是看死神照着抄的那张。返回 (13 个倍数, 用了几次)。"""
        a = self.aims[(self.aims[:, 2] == remade.WHO[who]) & self.win[zh][self.aims[:, 0]]]
        hand = a[:, 5:]
        rank, _, enhancement, edition, seal = remade.parts(np.where(hand != remade.NONE, hand, 0))
        real = (hand != remade.NONE) & (enhancement != remade.STONE)
        if clean:
            real &= (enhancement == 0) & (edition == 0) & (seal == 0)
        at = np.arange(12)[None]
        chosen = real & ((at == a[:, 4:5]) if source else (a[:, 3:4] >> at & 1 == 1))
        share = chosen.sum(1, keepdims=True) / real.sum(1, keepdims=True).clip(1)
        return np.array([(chosen & (rank == r)).sum() / max(((rank == r) * real * share).sum(), 1e-9) for r in range(2, 15)]), len(a)


def shape(decks):
    """一批牌组 → 每副的几个数。"""
    on = decks != remade.NONE
    rank, suit, enhancement, edition, seal = remade.parts(np.where(on, decks, 0))
    real, size, who = on & (enhancement != remade.STONE), on.sum(1), np.arange(len(decks))[:, None]
    suits = np.sort(np.stack([(real & (suit == s)).sum(1) for s in range(4)], 1), 1)[:, ::-1]

    def left(keep):
        have = np.zeros((len(decks), 53), int)
        np.add.at(have, (who, np.where(keep, rank - 2 + 13 * suit, 52)), 1)
        return np.minimum(have[:, :52], 1).sum(1)

    ranks = np.stack([(real & (rank == r)).sum(1) for r in range(2, 15)], 1)
    return {
        "size": size, "kept": left(real), "clean": left(real & (enhancement == 0) & (edition == 0) & (seal == 0)), "suit": suits[:, 0] / size, "suits": suits[:, :2].sum(1) / size, "middle": ranks[:, 3:9].sum(1) / size, "ends": ranks[:, [0, 11, 12]].sum(1) / size,
        "ranks": ranks, "enhanced": (on & (enhancement > 0)).sum(1), "edition": (on & (edition > 0)).sum(1), "seal": (on & (seal > 0)).sum(1),
        **{e: (on & (enhancement == i + 1)).sum(1) for i, e in enumerate(ENHANCEMENTS)}, **{e: (on & (seal == i + 1)).sum(1) for i, e in enumerate(SEALS)}, **{e: (on & (edition == i + 1)).sum(1) for i, e in enumerate(EDITIONS)},
    }  # fmt: skip


def similar(d):
    """和初始牌组有多像。"""
    xs, stops = np.arange(1, 10), [*(f"第 {a} 底注" for a in ANTES), "打完时"]
    say = lambda v, tip=False: f"{v:.1f}" if tip else f"{v:.0f}"
    series = [(f"{zh}，{what}", np.array([t[k].mean() for t in d.path[zh]]), TINT[zh]) for zh in SCHOOL for what, k in (("花色点数还在", "kept"), ("原封不动", "clean"))]
    chart = lines(xs, series, 20, 52, (20, 30, 40, 52), xs, say, lambda v: stops[int(v) - 1].replace(" 底注", "").replace("第 ", ""), "开局的 52 张里还剩几张", note="第几底注开始时", left=40, right=140)
    q = lambda x, k=1, form="{:.0f}": "{} 到 {}".format(*(form.format(k * v) for v in np.quantile(x, [0.1, 0.9])))
    rows = []
    for name, k, m, form in (("花色点数都还在的（满分 52）", "kept", 1, "{:.0f}"), ("原封不动的：连强化、版本、蜡封都没加", "clean", 1, "{:.0f}"), ("一共几张", "size", 1, "{:.0f}"), ("加了强化的", "enhanced", 1, "{:.0f}"), ("带蜡封的", "seal", 1, "{:.0f}"), ("带版本的", "edition", 1, "{:.0f}"), ("最多的花色占几成", "suit", 100, "{:.0f}%"), ("最多的两种花色占几成", "suits", 100, "{:.0f}%"), ("5 到 10 占几成（开局 46%）", "middle", 100, "{:.0f}%"), ("2、K、A 占几成（开局 23%）", "ends", 100, "{:.0f}%")):
        rows.append([name, *(x for zh in SCHOOL for x in (form.format(m * d.path[zh][8][k].mean()), q(d.path[zh][8][k], m, form)))])
    return f"""<h3>和初始牌组有多像</h3>
{figure("开局的 52 张，越往后剩得越少", "只看通关的局。上面两条数花色和点数都还在的，下面两条再去掉加过强化、版本、蜡封的。", chart, table(["", *stops], [[n, *(f"{x:.1f}" for x in v)] for n, v, _ in series]), legend([(zh, TINT[zh]) for zh in SCHOOL]))}
{table(["打完时", "顺子，平均", "十局里八局在", "同花，平均", "十局里八局在"], rows)}"""


MARK = {"m_glass": "玻璃牌", "m_steel": "钢铁牌", "m_mult": "加倍率的牌", "m_bonus": "加筹码的牌", "m_lucky": "幸运牌", "m_wild": "万能牌", "m_gold": "黄金牌", "Blue": "蓝封", "Red": "红封", "Gold": "金封", "Purple": "紫封", "foil": "闪箔", "holo": "镭射", "polychrome": "多彩"}


def changes(d):
    """两个流派各改了什么：每局改几张、靠什么改的。"""
    short = lambda k: {"standard": "标准包拿的", "glass": "玻璃牌碎掉"}.get(k) or (TAROT_NAME | GHOST_NAME)[k].split("（")[0]
    kinds = [("加进来", lambda m: m[:, 4] == remade.NONE), ("去掉", lambda m: m[:, 5] == remade.NONE), ("改花色", lambda m: np.isin(m[:, 3], [remade.WHO[k] for k in ("c_star", "c_moon", "c_sun", "c_world", "c_sigil")])),
             ("改点数", lambda m: np.isin(m[:, 3], [remade.WHO[k] for k in ("c_strength", "c_ouija")])), ("照着别的牌抄（死神）", lambda m: m[:, 3] == remade.WHO["c_death"]),
             ("加强化、版本、蜡封", lambda m: np.isin(m[:, 3], [remade.WHO[k] for k in ("c_justice", "c_chariot", "c_empress", "c_heirophant", "c_magician", "c_lovers", "c_devil", "c_tower", "c_talisman", "c_deja_vu", "c_trance", "c_medium", "c_aura")]))]  # fmt: skip
    rows = []
    for name, pick in kinds:
        cells = []
        for zh, on in d.win.items():
            m = d.moves[on[d.moves[:, 0]]]
            m = m[pick(m)]
            by = Counter(short(remade.ITEMS[w]) for w in m[:, 3].tolist())
            cells += [f"{len(m) / on.sum():.1f}", "，".join(f"{k} {v / on.sum():.1f}" for k, v in by.most_common(5) if v / on.sum() >= 0.05)]
        rows.append([name, *cells])
    have = [[zh, *(f"{d.path[s][8][k].mean():.1f}" for s in SCHOOL)] for k, zh in MARK.items()]
    return f"""<h3>各改了什么</h3>
<p>平均每局改几张，后面是主要靠什么改的：</p>
{table(["", "顺子", "靠什么", "同花", "靠什么"], rows, text=True)}
{fold("打完时，牌组里每样几张", table(["", *SCHOOL], have))}"""


def heat(d):
    """通关牌组里每个花色点数平均几张，两个流派各一张。花色按每副自己从多到少排。"""
    out, cell, left = [], 44, 74
    for zh in SCHOOL:
        decks = d.decks[d.win[zh], 8]
        on = decks != remade.NONE
        rank, suit, enhancement, *_ = remade.parts(np.where(on, decks, 0))
        real = on & (enhancement != remade.STONE)
        have = np.zeros((len(decks), 4, 13))
        g, i = np.nonzero(real)
        np.add.at(have, (g, suit[g, i], rank[g, i] - 2), 1)
        order = np.argsort(-have.sum(2), 1, kind="stable")
        mean = np.take_along_axis(have, order[..., None], 1).mean(0)
        inner = "".join(sketch.text(left + cell * (r + 0.5), 14, RANK[r], "middle") for r in range(13)) + sketch.text(left + cell * 13 + 34, 14, "合计", "middle")
        for s in range(4):
            y = 22 + 34 * s
            inner += sketch.text(0, y + 21, ("最多的花色", "第二多", "第三多", "最少的")[s], kind="n")
            for r in range(13):
                v = mean[s, r]
                more, strong = v >= 1, min(abs(v - 1) / 0.8, 1)
                color = f"color-mix(in srgb, var({TINT[zh] if more else '--s0'}) {100 * strong:.0f}%, var(--card))"
                x = left + cell * r
                ink = ' style="fill:#fff"' if more and strong > 0.55 else ""
                inner += _hot([f"{('最多的花色', '第二多的花色', '第三多的花色', '最少的花色')[s]}，{RANK[r]}", (f"{v:.2f}", "平均几张，开局 1 张")], f'<rect class="mark" x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="32" rx="4" fill="{color}" stroke="var(--grid)"/><text x="{x + cell / 2}" y="{y + 21}" text-anchor="middle"{ink or " class=n"}>{v:.1f}</text>')
            inner += sketch.text(left + cell * 13 + 34, y + 21, f"{mean[s].sum():.1f}", "middle", "v")
        y = 22 + 34 * 4
        inner += sketch.text(0, y + 22, "合计") + "".join(sketch.text(left + cell * (r + 0.5), y + 22, f"{mean[:, r].sum():.1f}", "middle", "v") for r in range(13)) + sketch.text(left + cell * 13 + 34, y + 22, f"{mean.sum():.1f}", "middle", "v")
        out.append(f"<h4>{zh}，{len(decks):,} 局</h4>" + _svg(740, y + 30, inner, f"{zh}通关牌组里每个花色点数平均几张"))
    return figure("通关的牌组长什么样", "每格是平均几张，开局每格正好 1 张。颜色越浓，比 1 张多得越多；灰的是比 1 张少。花色按每副牌自己从多到少排。", "".join(out))


def straight(d):
    """顺子有没有学会删两端。"""
    man, n = d.rate("顺子", "c_hanged_man")
    over, m = d.rate("顺子", "c_death")
    take, _ = d.rate("顺子", "c_death", source=True)
    glass, k = d.rate("顺子", "c_justice")
    up, u = d.rate("顺子", "c_strength")
    top = 3.0
    chart = columns(RANK, [("倒吊人删掉", man, "--s7"), ("死神盖掉", over, "--s0")], top, (0, 1, 2, 3), lambda v: f"{v:.1f}" if v % 1 else f"{v:.0f}", "挑中的次数是随便挑的几倍", unit="倍", height=280)
    now = d.path["顺子"][8]["ranks"].mean(0)
    rows = [["倒吊人删掉", f"{n:,}", *(f"{v:.1f}" for v in man)], ["死神盖掉", f"{m:,}", *(f"{v:.1f}" for v in over)], ["死神照着抄", f"{m:,}", *(f"{v:.1f}" for v in take)], ["正义贴玻璃", f"{k:,}", *(f"{v:.1f}" for v in glass)], ["力量抬高 1 点", f"{u:,}", *(f"{v:.1f}" for v in up)]]
    offer = d.offers[(d.offers[:, 3] == remade.CARD) & d.win["顺子"][d.offers[:, 0]]]
    rank = remade.parts(offer[:, 6])[0]
    rows.append(["标准包里见到了拿几成", f"{len(offer):,}", *(pct(offer[rank == r, 5].mean()) for r in range(2, 15))])
    rows.append(["打完时有几张（开局 4 张）", "", *(f"{v:.1f}" for v in now)])
    cut = [per(d, "顺子", w) for w in ("c_hanged_man", "c_death")]
    ends, mid = d.path["顺子"][8]["ends"].mean(), d.path["顺子"][8]["middle"].mean()
    return f"""<h3>顺子：会删两端，只是删得少</h3>
<p>十种顺子里，2、K、A 各只用得上两种，5 到 10 各用得上五种，所以该删的是两端。看它从手里挑哪几张，和“随便挑”比，1 倍就是没有偏好：</p>
{figure("倒吊人和死神专挑两端", f"顺子通关的局。倒吊人用了 {n:,} 次，死神 {m:,} 次。", chart, "", legend([("倒吊人删掉", "--s7"), ("死神盖掉", "--s0")]))}
{table(["", "几次", *RANK], rows)}
<p>方向是对的：删 A 是随便挑的 {man[12]:.1f} 倍，删 6 到 10 只有 {man[4:9].min():.1f} 到 {man[4:9].max():.1f} 倍；玻璃牌几乎都贴在 5 到 J 上，标准包也多拿中间的点数。但量很小：平均一局倒吊人只删 {cut[0]:.1f} 张，死神盖掉 {cut[1]:.1f} 张，打完时 2、K、A 还占 {pct(ends)}（开局 23%），5 到 10 占 {pct(mid)}（开局 46%）。</p>"""


def per(d, zh, who):
    """通关局里平均每局用这张牌改了几张。"""
    return ((d.moves[:, 3] == remade.WHO[who]) & d.win[zh][d.moves[:, 0]]).sum() / d.win[zh].sum()


SUITS4 = [remade.WHO[k] for k in ("c_star", "c_moon", "c_sun", "c_world")]


def flush(d):
    """同花有没有学会持续往一两种花色改。"""
    xs, stops = np.arange(1, 10), [*(f"{a}" for a in ANTES), "打完时"]
    series = [(f"{zh}，{what}", 100 * np.array([t[k].mean() for t in d.path[zh]]), TINT[zh]) for zh in ("同花", "顺子") for what, k in (("前两种花色", "suits"), ("最多的花色", "suit"))]
    chart = lines(xs, series, 20, 80, range(20, 81, 10), xs, lambda v, tip=False: f"{v:.0f}%", lambda v: stops[int(v) - 1], "占牌组几成", note="第几底注开始时", left=46)
    before = lambda o: d.main[o[:, 0], np.maximum(o[:, 1] - 1, 0)]  # 上一个底注靠什么得分
    o = d.offers[np.isin(d.offers[:, 3], SUITS4) & (d.offers[:, 1] > 1)]
    take = {zh: np.array([[o[(before(o) == h) & (o[:, 1] == a) & (o[:, 4] == p), 5].mean() for a in range(2, 9)] for p in range(4)]) for zh, h in SCHOOL.items()}
    ys = np.arange(2, 9)
    want = lines(ys, [("同花，最多的花色", 100 * take["同花"][0], "--s8"), ("同花，第二多", 100 * take["同花"][1], "--s4"), ("同花，最少的", 100 * take["同花"][3], "--s0"), ("顺子，最多的花色", 100 * take["顺子"][0], "--s7")], 0, 60, range(0, 61, 20), ys, lambda v, tip=False: f"{v:.0f}%", lambda v: f"{v:.0f}", "见到了拿几成", note="第几底注", height=280)
    m = d.moves[np.isin(d.moves[:, 3], SUITS4) & d.win["同花"][d.moves[:, 0]]]
    total = d.win["同花"].sum()
    by = [["每局改几张", *(f"{(m[:, 1] == a).sum() / total:.1f}" for a in ANTES)], *([f"改成{n}占", *(pct((m[m[:, 1] == a, 7] == p).mean()) for a in ANTES)] for p, n in enumerate(("最多的花色", "第二多的", "第三多的", "最少的")))]
    rest = [[f"{zh}，{n}", *(pct(v) for v in take[zh][p])] for zh in SCHOOL for p, n in enumerate(("最多的花色", "第二多", "第三多", "最少的"))]
    one, both = d.path["同花"][8]["suit"], d.path["同花"][8]["suits"]
    return f"""<h3>同花：会一直往一两种花色改</h3>
{figure("通关的同花，花色一路在集中", "只看通关的局。", chart, table(["", *(f"第 {a} 底注" for a in ANTES), "打完时"], [[n, *(f"{x:.0f}%" for x in v)] for n, v, _ in series]), legend([("同花", "--s8"), ("顺子", "--s7")]))}
<p>平均每局用星星、月亮、太阳、世界改 {len(m) / total:.1f} 张，从第 2 底注到第 8 底注每个底注都在改，{pct((m[:, 7] <= 1).mean())}改成最多的那两种。打完时最多的花色平均占 {pct(one.mean())}，前两种占 {pct(both.mean())}；十局里有一局前两种占到 {pct(np.quantile(both, 0.9))} 以上。</p>
{table(head, by)}
{figure("主花色的牌，越往后越肯拿", "全部对局，不只通关的。按上一个底注主要靠什么得分分流派，数见到改花色的塔罗牌时拿了几成。", want, table(["", *(f"第 {a} 底注" for a in range(2, 9))], rest), legend([("同花，最多的花色", "--s8"), ("同花，第二多", "--s4"), ("同花，最少的", "--s0"), ("顺子，最多的花色", "--s7")]))}"""


WANT = ("c_hermit", "c_justice", "c_fool", "c_strength", "c_chariot", "c_death", "c_emperor", "c_high_priestess", "c_empress", "c_heirophant", "suits", "c_hanged_man")


def wanted():
    """塔罗牌在卡包里、货架上见到了拿几成。只看通关的局。返回 (网页, {(流派, 哪里): 倒吊人的一行})。"""
    seen = json.loads((remade.OUT / "glance.json").read_text())
    names = {"suits": "星星、月亮、太阳、世界"} | {k: TAROT_NAME[k].split("（")[0] for k in WANT if k != "suits"}

    def get(zh, where, k):
        keys = ("c_star", "c_moon", "c_sun", "c_world") if k == "suits" else (k,)
        rows = [seen["rows"][f"{HANDS[SCHOOL[zh]]} {where} {x}"] for x in keys]
        return {f: sum(r[f] for r in rows) for f in ("seen", "can", "took", "money")}

    share = {(zh, where, k): (r := get(zh, where, k))["took"] / r["can"] for zh in SCHOOL for where in ("pack", "shelf") for k in WANT}
    man = {(zh, where): get(zh, where, "c_hanged_man") for zh in SCHOOL for where in ("pack", "shelf")}
    order = sorted(WANT, key=lambda k: -share["顺子", "shelf", k])
    chart = dots([(names[k], [(100 * share["顺子", "pack", k], "--s0", True), (100 * share["顺子", "shelf", k], "--s7", False)], None, [(pct(share["顺子", "shelf", k]), "货架上买得起时买了"), (pct(share["顺子", "pack", k]), "卡包里见到时拿了")]) for k in order], 0, 100, (0, 25, 50, 75, 100), lambda v: f"{v:.0f}%", "见到了拿几成", step=32)
    data = table(["", "顺子：卡包里", "顺子：货架上", "同花：卡包里", "同花：货架上"], [[names[k], *(pct(share[zh, where, k]) for zh in SCHOOL for where in ("pack", "shelf"))] for k in order])
    shelf = man["顺子", "shelf"]
    n = seen["games"]
    return f"""<h3>见到了拿不拿：倒吊人在货架上几乎不买</h3>
{figure("塔罗牌见到了拿几成，顺子通关的局", "货架上只算买得起、也有空位的时候。卡包里几张只能挑一张，所以同一张牌通常比货架上拿得少。", chart, data, legend([("货架上", "--s7"), ("卡包里", "--s0")]))}
<p>倒吊人正好反过来：卡包里见到拿 {pct(share["顺子", "pack", "c_hanged_man"])}，没拿的几乎都是拿了同包的别的牌；货架上见到 {shelf["seen"]:,} 次，{pct(shelf["can"] / shelf["seen"])}买得起，那时手里平均有 {shelf["money"] / shelf["can"]:.0f} 元，只买了 {pct(share["顺子", "shelf", "c_hanged_man"])}。平均每局有 {shelf["can"] / n["Straight"]:.1f} 张买得起的，都买的话，删的牌能多出一倍多。</p>
<p>这不等于买了就更强。以前用规则逼它在卡包和货架上都尽量拿，每局从用 0.6 张变成 1.6 张，平均只差 −0.03 个底注 [−0.26, 0.20]，小于 0.2 的好处量不出来。</p>
<p class="note">抽了 {n["Straight"]:,} 局顺子、{n["Flush"]:,} 局同花。</p>""", share, man


BINS = {"顺子": (("5 到 10 占几成", "middle", 100, "{:.0f}%"), ("2、K、A 占几成", "ends", 100, "{:.0f}%"), ("玻璃牌几张", "m_glass", 1, "{:.0f}"), ("蓝封几张", "Blue", 1, "{:.0f}"), ("花色点数还在的几张", "kept", 1, "{:.0f}")),
        "同花": (("前两种花色占几成", "suits", 100, "{:.0f}%"), ("最多的花色占几成", "suit", 100, "{:.0f}%"), ("玻璃牌几张", "m_glass", 1, "{:.0f}"), ("蓝封几张", "Blue", 1, "{:.0f}"), ("花色点数还在的几张", "kept", 1, "{:.0f}"))}  # fmt: skip


def degree(d, at=7):
    """改到什么程度，后来通关的多不多。走到第 at 底注的局，按那一刻的牌组从少到多分五档。"""
    rows, say = [], {}
    for zh, h in SCHOOL.items():
        on = (d.decks[:, at - 1, 0] != remade.NONE) & (d.main[:, at - 1] == h)
        t, won = shape(d.decks[on, at - 1]), d.won[on]
        for name, k, m, form in BINS[zh]:
            v = t[k]
            group = np.digitize(v, np.unique(np.quantile(v, [0.2, 0.4, 0.6, 0.8])), right=True)
            cells = [(form.format(m * v[group == g].min()), form.format(m * v[group == g].max()), won[group == g].mean()) for g in range(5) if (group == g).any()]
            say[zh, k] = cells[0][2], cells[-1][2]
            rows.append([f"{zh}：{name}", *([f"{a} 到 {b}：<b>{pct(w)}</b>" if a != b else f"{a}：<b>{pct(w)}</b>" for a, b, w in cells] + [""] * (5 - len(cells)))])
    a, b, c = say["同花", "suits"], say["顺子", "middle"], say["顺子", "kept"]
    return f"""<h3>改到什么程度，差多少</h3>
<p>走到第 {at} 底注的局，按那一刻的牌组从少到多分成五档，看每一档后来通关几成：</p>
{table(["", "最少的一档", "", "", "", "最多的一档"], rows)}
<p>同花改得越集中越能赢：前两种花色最分散的一档通关 {pct(a[0])}，最集中的一档 {pct(a[1])}。顺子看的不是改了多少张（从 {pct(c[0])} 到 {pct(c[1])}，差不多），而是有没有往中间改：5 到 10 占得最少的一档 {pct(b[0])}，最多的一档 {pct(b[1])}。这是相关，不全是因果：运气好、钱多的局本来就改得多，也赢得多。之前直接送改好的牌组量过，方向一样，开局从两端删 6、12、20 张，平均多过 0.85、1.65、2.06 个底注。</p>"""


def schools(d):
    """流派：每个底注靠什么得分，通关的是哪些。"""
    rows = []
    for a in ANTES:
        on = d.main[:, a] >= 0
        n = np.bincount(d.main[on, a], minlength=len(HANDS))
        rest = [(HAND[HANDS[i]], n[i] / on.sum()) for i in np.argsort(-n) if i not in (S, F) and n[i] / on.sum() >= 0.004]
        rows.append([f"第 {a} 底注", f"{on.sum():,}", pct(n[S] / on.sum()), pct(n[F] / on.sum()), "，".join(f"{k} {pct(v, 1)}" for k, v in rest)])
    n = {zh: int(on.sum()) for zh, on in d.win.items()}
    second = {zh: d.won & (d.main[:, 2] == h) for zh, h in SCHOOL.items()}
    turn = (d.school[second["同花"]] == S).mean(), (d.school[second["顺子"]] == F).mean()
    return f"""<p>把存好的 {len(d.stage):,} 局逐步重放，记下牌组的每一次改动。通关的有 {d.won.sum():,} 局，按最后两个底注主要靠什么牌型得分分流派：顺子 {n['顺子']:,} 局（{pct(n['顺子'] / d.won.sum())}），同花 {n['同花']:,} 局（{pct(n['同花'] / d.won.sum())}），别的一局也没有。</p>
{fold("每个底注主要靠什么得分", table(["", "走到的局", "顺子", "同花", "别的"], rows, text=True))}
<p>四条、葫芦只在前两个底注当过主力，第 4 底注以后就没有了。通关的局里，第 2 底注还靠同花的，有 {pct(turn[0])} 后来改打了顺子；反过来从顺子改打同花的只有 {pct(turn[1])}。</p>"""


def decks(d):
    """第四节：通关牌组。"""
    return f"""<h2 id="deck">通关的牌组改成了什么样</h2>
{schools(d)}
{similar(d)}
{heat(d)}
{changes(d)}
{straight(d)}
{flush(d)}
{wanted()[0]}
{degree(d)}"""


def verdict(c, t, d):
    """结论：先回答问的几件事。"""
    end = {zh: {k: d.path[zh][8][k].mean() for k in ("kept", "suits", "suit", "middle", "ends")} for zh in SCHOOL}
    single = [100 * np.mean([(x == 24).mean() for x in t.blocks[i]]) for i in range(3)]
    voted = 100 * np.mean([(x == 24).mean() for x in t.pool])
    p8 = lambda n: 100 * c.p[n][:, 7].mean()
    pack = [c.mean("开标准包", 6, k) for k in (0, 1)]
    cash = [c.mean("离店时剩几元", 5, k) for k in (0, 1)]
    man, _ = d.rate("顺子", "c_hanged_man")
    shelf = wanted()[2]["顺子", "shelf"]
    return tiles([
        ("第 6 底注开几个标准包", f"{pack[0]:.2f} → {pack[1]:.2f}", "现在的曲线 → 1.5 倍曲线"),
        ("通关率，单个 → 三个投票", f"{np.mean(single):.1f} → {voted:.1f}%", f"单个策略是 {min(single):.1f}% 到 {max(single):.1f}%"),
        ("通关时，开局的 52 张还剩", f"{end['顺子']['kept']:.0f} / {end['同花']['kept']:.0f} 张", f"顺子 / 同花，花色点数都没变的，也就是 {pct(end['顺子']['kept'] / 52)} / {pct(end['同花']['kept'] / 52)} 像"),
        ("同花通关时，前两种花色占", pct(end["同花"]["suits"]), "开局是 50%"),
    ]) + f"""<ul>
<li><b>1.5 倍曲线学到的打法确实不同：前期多投资、多存钱，后期收获。</b>标准包每个底注都多开，第 5 底注离店时多留 {cash[1] - cash[0]:.0f} 元，走到第 8 底注时蓝封、红封、金封、镭射都更多。代价是前 4 个底注难过一点，第 5 底注起更好过。通关率 {p8(PLAIN):.1f}% 对 {p8(STEEP):.1f}%，差距还没拉开，但是攒的家底更好：两边都走到第 5 底注的开局，都交给现在的曲线接着打，接它的家底多通关 {more(*(x[:, 1] for x in relay.paired(STEEP, PLAIN, PLAIN)))}，只是被前期多输的局抵消了。下次训练建议用 1.5 倍；担心前期，就用 1.4 倍，1.3 倍和现在的曲线几乎一样。</li>
<li><b>三个策略结构相同，参数各练各的，投票只在打牌时把概率合起来。</b>大方向都是顺子，差在花钱和用牌的习惯：策略一刷新最少，策略二最爱刷新和卖牌，策略三最会存钱、用强化牌最多。</li>
<li><b>投票变强，是因为只有一个策略想做的事多半会被否决。</b>卖消耗牌、跳盲、买没用的优惠券都少了，每个盲注也少出几手。商店和出牌各贡献一部分。</li>
<li><b>顺子学会了删两端，但是删得少。</b>倒吊人删 A 是随便挑的 {man[12]:.1f} 倍，删 7 到 10 不到一半；可是一局只删两三张，2、K、A 从占 23% 只降到 {pct(end["顺子"]["ends"])}。货架上的倒吊人，买得起也只买 {pct(shelf["took"] / shelf["can"])}。</li>
<li><b>同花学会了一直往一两种花色改。</b>每个底注都在改，最多的花色从 25% 到 {pct(end["同花"]["suit"])}。改得越集中，通关越多。</li></ul>"""


def advice():
    """下一步。"""
    return """<h2 id="next">下一步</h2>
<p>训练已经停了，这些等你决定：</p>
<ol><li><b>曲线</b>：下次用 1.5 倍，它的分更靠近我们真正要的“打过第 8 底注”。前期要是继续丢，再换 1.4 倍。要确认谁通关更多，光看通关率得再练好几次；看家底和打法，三次就够分清。</li>
<li><b>改牌的量</b>：删两端、改花色的方向都对，少的是次数。最明显的一处是货架上的倒吊人，买得起也不买。值不值得专门练，可以先不训练，在这种局面上买和不买各打几千局量一次。</li>
<li><b>真机</b>：投票的策略已经在真的游戏里打过，出牌次序和暗牌推断都按你说的处理，录像另外给你。</li></ol>"""


def method(t, d, n):
    """数字怎么来的。"""
    return f"""<h2 id="how">数字怎么来的</h2>
<ul><li>没有新的训练。牌组部分用以前存好的 {len(d.stage):,} 局，逐步重放，抽 200 局核对过，记下的改动能一张不差地拼出最后的牌组。</li>
<li>这次另外打的都是评估：只投一半 12,288 局，三个策略互打对方的开局 12,288 局，记票 {t.games} 局，第 5 底注接力 {n:,} 局。</li>
<li>流派按最后两个底注哪种牌型得分最多来分。“随便挑的几倍”是拿它挑中的次数，除以从当时手里随便挑会挑中的次数。</li>
<li>方括号里是 95% 区间。两种误差都算：三次训练之间差多少，牌局的运气会差多少，取宽的那个。多数时候是前一种更大，所以多打局数也不会变窄，要多练几次才行。</li></ul>"""


def main():
    if sys.argv[1:] == ["apart"]:
        return apart()
    t = Trio()
    c, d = Curves(), Decks()
    grid, n = relays()
    parts = [("curve", "1.5 倍曲线学到了什么"), ("shape", "三个策略的结构"), ("differ", "三个策略差在哪"), ("stronger", "投票为什么变强"), ("deck", "通关的牌组改成了什么样"), ("next", "下一步"), ("how", "数字怎么来的")]
    toc = '<ol class="toc">' + "".join(f'<li><a href="#{k}">{zh}</a></li>' for k, zh in parts) + "</ol>"
    body = f"<h1>{TITLE}</h1>" + verdict(c, t, d) + toc + curves(c, grid) + structure(t) + differ(t, d) + stronger(t, d) + decks(d) + advice() + method(t, d, n)
    text = page(TITLE, body)
    print(f"写好 {reports.save('styles', text)}（{len(text) / 1e3:.0f} KB）")


if __name__ == "__main__":
    main()
