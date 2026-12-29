"""2026-12-28 下午那份逐条回答问题的报告用的数。只读存好的结果，不打牌。报告见 report_answers.py。

    python -m training.studies.answers        # 把每一组数打印一遍

数从三处来，都放在 data/training/answers/：
ledger-*.npz   把存好的牌局逐步重放，记下每个底注的家底、囤牌、跳盲、卡包和货架上拿了什么（ledger.py）；
half 的几份    从真实牌局的半路接着打的小测试（halfway.py）：prep、gift、when、tag、turn、redo；
其余           two-*（两次训练取平均）、ban-*（不给木星、不给土星）、far-*（把取平均走的那一步放大）、agree（同样的局面各策略怎么选）、chance（跳过各种标签的概率）、reach（超强牌、优惠券多久见一次）。
"""

import numpy as np

from ..ante_two import DATA
from . import confirm_schools as test
from .confirm import interval
from .ledger import BOSS, TAGS, C, D, K

HERE = DATA / "answers"
REWARD = np.array([0.0203, 0.0305, 0.0457, 0.0685, 0.1028, 0.1542, 0.2312, 0.3469])  # 打过第 1 到第 8 底注的 Boss 各给多少，见 rewards.py
HARD = ("bl_flint", "bl_wall", "bl_water", "bl_eye", "bl_final_vessel")
EASY = ("bl_ox", "bl_tooth")  # 只扣钱，不碍着打牌
WHO = {"c_justice": "正义", "c_chariot": "战车", "c_death": "死神", "c_empress": "皇后", "c_hanged_man": "倒吊人", "c_strength": "力量", "c_heirophant": "教皇"}
worth = lambda stage: np.concatenate([[0], np.cumsum(REWARD)])[np.asarray(stage) // 3]  # 走到这里一共拿到多少奖励，满分 1
load = lambda name: np.load(HERE / f"{name}.npz", allow_pickle=True) if (HERE / f"{name}.npz").exists() else None
win = lambda s: (np.asarray(s) == 24) * 1.0


def gap(d):
    """每个局面一个差 → (平均, 95% 误差)。只算牌局的运气。"""
    d = np.asarray(d, float)
    return d.mean(), 1.96 * d.std(ddof=1) / len(d) ** 0.5


def by_part(d):
    """按三批开局分开算差，区间取“三批之间的差别”和“牌局的运气”里宽的那个。"""
    d = np.asarray(d, float).reshape(3, -1)
    return interval(d.mean(1), d.std(1, ddof=1) / d.shape[1] ** 0.5)


def same_games(name):
    """名目在共同的 3,072 个开局上的成绩：每批开局的前 1,024 局。"""
    return np.concatenate([np.load(test.path(name, p))["stage"][:1024] for p in test.PARTS])


# ---------------------------------------------------------------- 合并


def soup():
    """{名目: (通关率, 平均过几个底注, 三批各自的通关率)}，和几对差。two 是三种两两平均合起来。"""
    x = {n: same_games(k) for n, k in (("起点", "base"), ("一次训练", "main"), ("三次取平均", "main-mean"), ("三次投票", "vote"))}
    two = [load(f"two-{ij}")["stage"] for ij in ("12", "13", "23")]
    w = {n: win(s) for n, s in x.items()} | {"两次取平均": np.mean([win(s) for s in two], 0)}
    far = {n: s // 3 for n, s in x.items()} | {"两次取平均": np.mean([s // 3 for s in two], 0)}
    pairs = (("两次取平均", "一次训练"), ("三次取平均", "两次取平均"), ("三次投票", "三次取平均"), ("三次取平均", "起点"), ("三次投票", "起点"))
    return {n: (v.mean(), far[n].mean(), v.reshape(3, -1).mean(1)) for n, v in w.items()}, {p: by_part(w[p[0]] - w[p[1]]) for p in pairs}


def flips():
    """同样的局面，三次训练里有几次改了起点的主意，取平均和投票又跟不跟着改。
    返回 {"商店" | "出牌": {"n": 局面数, "share": [0 到 3 次改了各占几成], "mean": [跟着改的比例], "vote": […], "same": 取平均和投票选的一样, "all": 三次都一样, "single": 每次训练改了几成}}。"""
    z, out = load("agree"), {}
    for zh, side in (("商店", "shop"), ("出牌", "hand")):
        x = z[side]
        x = x[:, (x[0] > -1e8).sum(1) > 1]  # 只有一种做法的局面不算
        top = [v.argmax(1) for v in (*x, x[1:4].mean(0))]
        many = sum((top[k] != top[0]).astype(int) for k in (1, 2, 3))
        out[zh] = {
            "n": x.shape[1], "share": [(many == k).mean() for k in range(4)], "mean": [(top[4] != top[0])[many == k].mean() for k in range(4)], "vote": [(top[5] != top[0])[many == k].mean() for k in range(4)],
            "same": (top[4] == top[5]).mean(), "all": ((top[1] == top[2]) & (top[2] == top[3])).mean(), "single": np.mean([(top[k] != top[0]).mean() for k in (1, 2, 3)]),
        }  # fmt: skip
    return out


def stretched():
    """{放大几倍: (通关率, 平均过几个底注, 减起点的通关率差和误差, 减起点的底注差和误差)}，同一批调试用的开局。"""
    base, out = load("far-0"), {}
    for k in ("0", "1", "1.5", "2.0"):
        if (z := load(f"far-{k}")) is not None:
            out[float(k)] = (win(z["stage"]).mean(), (z["stage"] // 3).mean(), gap(win(z["stage"]) - win(base["stage"])), gap(z["stage"] // 3 - base["stage"] // 3))
    return out


# ---------------------------------------------------------------- 流派


def banned():
    """取平均的网络，两种都能打、只许升顺子、只许升同花：{名目: (通关率, 平均过几个底注, 减“两种都能打”的通关率差)}，和“只许升顺子、只许升同花至少有一个通关”的比例。"""
    base, one, other = same_games("main-mean"), load("ban-jupiter")["stage"], load("ban-saturn")["stage"]
    row = lambda s: (win(s).mean(), (s // 3).mean(), by_part(win(s) - win(base)), [(s // 3 >= k).mean() for k in range(1, 9)])
    return {"两种都能打": row(base), "只许升顺子": row(one), "只许升同花": row(other)}, ((one == 24) | (other == 24)).mean()


def reached(name="main-mean"):
    """超强的牌（一张叠了两种以上强化）在普通牌局里抄到几份：({底注: (≥2 份, ≥3 份)}, 一局里至少有一次 ≥2 份、≥3 份的比例)。"""
    z = load(f"reach-{name}")
    r, n = z["rows"], int(z["n"])
    ever = lambda k: len(set(r[r[:, 2] >= k, 0])) / n
    return {a: tuple((r[r[:, 1] == a, 2] >= k).mean() for k in (2, 3)) for a in range(2, 9)}, (ever(2), ever(3))


def exam(kind, names):
    """考场里几个名目的通关率，和每一对的差：({名目: 通关率}, 差)。"""
    x = {n: [np.load(test.OUT / f"exam-{n}-{p}.npz")[kind] for p in test.PARTS] for n in names}
    d = lambda a, b: interval([(win(u) - win(v)).mean() for u, v in zip(x[a], x[b])], [(win(u) - win(v)).std(ddof=1) / len(u) ** 0.5 for u, v in zip(x[a], x[b])])
    return {n: np.mean([win(u).mean() for u in v]) for n, v in x.items()}, d


def main_kinds(name="main"):
    """每个底注开头的主力是哪一类：0 顺子、1 同花、2 同点数、3 还没分出来。返回 (局 × 9 的类别, 主力等级, 走没走到, 最后打过几个盲注)。"""
    z = load(f"ledger-{name}")
    a, games = z["antes"], int(z["games"])
    g, an = a[:, 0].astype(int), np.minimum(a[:, 1].astype(int), 8)
    grid = {k: np.full((games, 9), np.nan) for k in ("straight0", "flush0", "same0", "stage")}
    for k in grid:
        grid[k][g, an] = a[:, C[k]]
    s, f, r = (grid[k] for k in ("straight0", "flush0", "same0"))
    top = np.fmax(np.fmax(s, f), r)
    kinds = np.where((s == top).astype(int) + (f == top) + (r == top) > 1, 3, np.where(s == top, 0, np.where(f == top, 1, 2)))
    return kinds, top, ~np.isnan(s), np.nanmax(grid["stage"], 1)


def turning(name="main"):
    """转向的统计：{"at": {底注: 各类占比}, "flow": {第 3 底注的主力: 到第 6 底注各变成什么}, "level": [(第 4 底注主力几级到几级, 几局, 到第 6 底注换了的比例)], "ever": 走到第 6 底注的局里换过的比例}。"""
    kinds, top, alive, _ = main_kinds(name)
    share = lambda m, k: [(kinds[m, k] == j).mean() for j in range(4)]
    m = alive[:, 4] & alive[:, 6] & (kinds[:, 4] < 2) & (kinds[:, 6] < 3)
    level = [(lo, hi, int(q.sum()), (kinds[q, 6] != kinds[q, 4]).mean()) for lo, hi in ((1, 4), (5, 6), (7, 8), (9, 40)) for q in [m & (top[:, 4] >= lo) & (top[:, 4] <= hi)]]
    seq = [[k for k in row[2:] if k < 2] for row in np.where(alive, kinds, 3)[alive[:, 6]]]
    both = alive[:, 3] & alive[:, 6]
    return {"at": {k: share(alive[:, k], k) for k in range(2, 9)}, "flow": {j: (int((both & (kinds[:, 3] == j)).sum()), share(both & (kinds[:, 3] == j), 6)) for j in (0, 1, 3)}, "level": level, "ever": np.mean([any(x != y for x, y in zip(s, s[1:])) for s in seq])}


def turned():
    """第 3 到第 5 底注开头、主力是同花或顺子的局面，照它自己打、不给土星、不给木星。{"同花" | "顺子": {(最低几级, 最高几级): (几个局面, 自己的通关率, 不给土星差多少, 不给木星差多少, 自己打的后来主打顺子的比例)}}。"""
    z = load("turn")
    who, w, f, lv, hands = z["who"][::3], win(z["stage"]).reshape(-1, 3), (z["stage"] // 3).reshape(-1, 3), z["level"][::3], z["hands"].reshape(-1, 3, 2)
    out = {}
    for m, zh in enumerate(("同花", "顺子")):
        out[zh] = {}
        for lo, hi in ((1, 40), (1, 4), (5, 7), (1, 7), (8, 40)):
            q = (who[:, 3] == m) & (lv >= lo) & (lv <= hi)
            if q.sum() > 20:
                out[zh][lo, hi] = (int(q.sum()), w[q].mean(0), gap(w[q, 1] - w[q, 0]), gap(w[q, 2] - w[q, 0]), (hands[q, 0, 0] > hands[q, 0, 1]).mean(), f[q].mean(0), gap(f[q, 1] - f[q, 0]), gap(f[q, 2] - f[q, 0]))
    return out


# ---------------------------------------------------------------- 底注依赖


def taken(name="main"):
    """{塔罗牌: (卡包里见到就拿的比例, 货架上买得起又有空位时买下的比例)}，第 1 到第 8 底注各一个数；太少的是 None。"""
    z = load(f"ledger-{name}")
    p, s, out = z["packs"], z["shelf"], {}
    for key, zh in WHO.items():
        i, pack, shelf = K[key], [], []
        for a in range(1, 9):
            on, at = (p[:, 1] == a) & (p[:, 3] == i), (s[:, 1] == a) & (s[:, 3] == i) & (s[:, 4] > 0) & (s[:, 5] > 0)
            pack.append(p[on, 4].mean() if on.sum() > 30 else None)
            shelf.append((s[at, 6] > 0).mean() if at.sum() > 30 else None)
        out[zh] = pack, shelf
    return out


def held_by_ante(name="main"):
    """{什么: 第 1 到第 8 底注的平均}。"""
    a = load(f"ledger-{name}")["antes"]
    what = {"牌组几张": "size0", "玻璃牌几张": "glass0", "钢铁牌几张": "steel0", "打出几张玻璃牌": "glass_played", "碎了几张": "glass_broken", "用掉几张倒吊人": "hanged", "用掉几张正义": "justice", "用掉几张死神": "death"}
    return {zh: [a[a[:, C["ante"]] == k][:, C[c]].mean() for k in range(1, 9)] for zh, c in what.items()}


def cube(z, value):
    """(局面, Boss, 做法) 的数组，和每个局面的 (组, 底注)。"""
    who = z["who"]
    n, k = who[:, 3].max() + 1, who[:, 4].max() + 1
    return np.asarray(value).reshape(-1, n, k), who[:: n * k, [0, 2]]


def thought(z):
    """价值头开头估的总奖励：这个底注之前的已经拿到，后面的按它估的机会乘。"""
    a, f = z["who"][:, 2], z["first"]
    return np.concatenate([[0], np.cumsum(REWARD)])[a - 1] + (f * REWARD * (np.arange(1, 9) >= a[:, None])).sum(1)


def stake():
    """过了第 k 底注的 Boss 以后，后面平均还能再拿多少奖励：{底注: 数}。从 when 里什么都不送的那一格算，只看过了的。"""
    z = load("when")
    s, who = cube(z, z["stage"])
    s, out = s[:, 0, 0], {}
    for a in range(2, 9):
        q = (who[:, 1] == a) & (s >= 3 * a)
        out[a] = (worth(s[q]) - np.cumsum(REWARD)[a - 1]).mean()
    return out


def given():
    """每个底注开头各送 3 张同一种塔罗牌的份量，多拿多少奖励：({送什么: {底注: (真打的差, 误差)}}, {送什么: {底注: 价值头估的差}}, {送什么: {底注: 通关率的差和误差}}, {底注: 不送的通关率}, 每个底注几个局面)。"""
    z = load("when")
    v, who = cube(z, worth(z["stage"]))
    w, g = cube(z, win(z["stage"]))[0], cube(z, thought(z))[0]
    at = {a: who[:, 1] == a for a in range(2, 9)}
    names = z["kinds"].tolist()
    each = lambda x, f: {n: {a: f(x[q, 0, k] - x[q, 0, 0]) for a, q in at.items()} for k, n in enumerate(names) if k}
    return each(v, gap), each(g, np.mean), each(w, gap), {a: w[q, 0, 0].mean() for a, q in at.items()}, int(at[2].sum())


def versus(a, b, antes, what=win):
    """when：同样的局面，送 a 比送 b 好多少（差, 误差）；b 是 None 就和不送比。what 是 win（通关率）或 worth（奖励）。"""
    z = load("when")
    x, who = cube(z, what(z["stage"]))
    names, q = z["kinds"].tolist(), np.isin(who[:, 1], antes)
    return gap(x[q][:, 0, names.index(a)] - x[q][:, 0, names.index(b) if b else 0])


def agreed():
    """when：价值头估的和真打的，49 个数的相关；每样礼物各底注平均，(估的, 真打的差和误差)。"""
    real, said, *_ = given()
    x, y = (np.array([[f(t[k][a]) for a in range(2, 9)] for k in real]) for t, f in ((said, float), (real, lambda v: v[0])))
    return np.corrcoef(x.ravel(), y.ravel())[0, 1], {k: (x[i].mean(), versus(k, None, range(2, 9), worth)) for i, k in enumerate(real)}


def bought(key, antes):
    """货架上有这张牌、买得起、有空位时，买下的那一刻价值头的估价变多少（奖励），取平均的网络：(差, 误差)，它这一步买的概率，几处。"""
    z = load("buyworth")
    q = (z["key"] == key) & np.isin(z["ante"], antes)
    return gap((z["after"] - z["before"])[q]), np.nanmean(z["p"][q]), int(q.sum())


# ---------------------------------------------------------------- Boss


def prepared(names=("main", "main-mean", "vote", "base"), antes=range(3, 8)):
    """碰上这个 Boss，进门前的做法比碰上公牛、牙齿（只扣钱）时多多少：({Boss: {什么: (差, 误差)}}, {什么: 公牛、牙齿的平均}, {Boss: 几局})。
    Boss 是随机抽的，同一个底注里按 Boss 分组比就是因果；只看走到门口的局，各底注按局数加权。"""
    x, off = [], 0
    for n in names:
        z = load(f"ledger-{n}")
        a = z["antes"].copy()
        a[:, 0] += off
        off += int(z["games"])
        x.append(a)
    x = np.concatenate(x)
    c = lambda k: x[:, C[k]]
    use = (c("boss1") >= 0) & (c("ante") >= antes[0]) & (c("ante") <= antes[-1])
    easy = np.isin(c("boss0"), [BOSS.index(b) for b in EASY])
    what = {"门口手里几张塔罗牌": "held1", "买来囤着的": "stored", "刷新几次": "rolls", "门口多少钱": "cash1", "Boss 战里用掉几张": "used_boss", "过关率": "won"}
    out, many = {}, {}
    for b in ("bl_flint", "bl_wall", "bl_water", "bl_eye", "bl_arm", "bl_needle", "bl_hook", "bl_fish", "bl_mouth", "bl_manacle"):
        on, row = use & (c("boss0") == BOSS.index(b)), {}
        for zh, k in what.items():
            v, d = c(k), []
            for a in antes:
                i, j = on & (c("ante") == a), use & (c("ante") == a) & easy
                if i.sum() > 20 and j.sum() > 20:
                    d.append((i.sum(), v[i].mean() - v[j].mean(), v[i].var() / i.sum() + v[j].var() / j.sum()))
            w = np.array([n for n, *_ in d], float)
            w /= w.sum()
            row[zh] = sum(p * q[1] for p, q in zip(w, d)), 1.96 * sum(p * p * q[2] for p, q in zip(w, d)) ** 0.5
        out[b], many[b] = row, int(on.sum())
    return out, {zh: c(k)[use & easy].mean() for zh, k in what.items()}, many


def passed(z):
    """过没过开始时那个底注的 Boss。"""
    return (z["stage"] >= 3 * z["who"][:, 2]) * 1.0


def stocking():
    """prep：照它自己打、进门前不用强化塔罗牌、再加上见到就囤。{Boss: {"own": 过这个 Boss, "guess": 开头价值头估的, "hold"|"stock": (过 Boss 的差), "hold-win"…: 通关率的差, "held": 进门时手里几张}}，"全部" 是合起来。"""
    z = load("prep")
    p, w, h, v = (cube(z, x)[0] for x in (passed(z), win(z["stage"]), z["held"], worth(z["stage"])))
    a = z["who"][:, 2]
    near = cube(z, z["first"][np.arange(len(a)), a - 1])[0]
    out = {}
    for j, b in [*enumerate(z["kinds"].tolist()), (slice(None), "全部")]:
        t = lambda x: x[:, j].mean(1) if isinstance(j, slice) else x[:, j]
        P, W, V = t(p), t(w), t(v)
        out[b] = {"own": P[:, 0].mean(), "guess": t(near)[:, 0].mean(), "hold": gap(P[:, 1] - P[:, 0]), "stock": gap(P[:, 2] - P[:, 0]), "hold-win": gap(W[:, 1] - W[:, 0]), "stock-win": gap(W[:, 2] - W[:, 0]),
                  "hold-reward": gap(V[:, 1] - V[:, 0]), "stock-reward": gap(V[:, 2] - V[:, 0]), "held": [h[:, j, i][h[:, j, i] >= 0].mean() for i in range(3)]}  # fmt: skip
    return out, len(p)


def gifted():
    """gift：空手、送一张正义、送了但进门前不许用。{Boss: {"own", "guess", "true": 送一张多过几成, "said": 价值头估的, "keep": 留着比空手, "keep-use": 留着比随它用, 以及带 -reward、-win 的}}。"""
    z = load("gift")
    p, w, v, g = (cube(z, x)[0] for x in (passed(z), win(z["stage"]), worth(z["stage"]), thought(z)))
    a = z["who"][:, 2]
    near = cube(z, z["first"][np.arange(len(a)), a - 1])[0]
    out = {}
    for j, b in [*enumerate(z["kinds"].tolist()), (slice(None), "全部")]:
        t = lambda x: x[:, j].mean(1) if isinstance(j, slice) else x[:, j]
        P, W, V, N, G = t(p), t(w), t(v), t(near), t(g)
        out[b] = {"own": P[:, 0].mean(), "guess": N[:, 0].mean(), "true": gap(P[:, 1] - P[:, 0]), "said": gap(N[:, 1] - N[:, 0]), "keep": gap(P[:, 2] - P[:, 0]), "keep-use": gap(P[:, 2] - P[:, 1]),
                  "true-reward": gap(V[:, 1] - V[:, 0]), "said-reward": gap(G[:, 1] - G[:, 0]), "keep-reward": gap(V[:, 2] - V[:, 0]), "true-win": gap(W[:, 1] - W[:, 0]), "keep-win": gap(W[:, 2] - W[:, 1])}  # fmt: skip
    return out, len(p)


def loosely():
    """loose：和 gift 的前两种一样，换成训练时那种带随机的打法。{Boss: {"own": 空手过这个 Boss, "guess": 价值头估的, "true": 送一张正义多过几成, "said": 估的, 以及 -reward}}。"""
    z = load("loose")
    a = z["who"][:, 2]
    p, v, g, near = (cube(z, x)[0] for x in (passed(z), worth(z["stage"]), thought(z), z["first"][np.arange(len(a)), a - 1]))
    out = {}
    for j, b in [*enumerate(z["kinds"].tolist()), (slice(None), "全部")]:
        P, V, G, N = (x[:, j].mean(1) if isinstance(j, slice) else x[:, j] for x in (p, v, g, near))
        out[b] = {"own": P[:, 0].mean(), "guess": N[:, 0].mean(), "own1": P[:, 1].mean(), "guess1": N[:, 1].mean(), "true": gap(P[:, 1] - P[:, 0]), "said": gap(N[:, 1] - N[:, 0]), "true-reward": gap(V[:, 1] - V[:, 0]), "said-reward": gap(G[:, 1] - G[:, 0])}
    return out


def roomy():
    """ball：扣 10 元，多一个消耗牌槽位。{Boss: (没有时过这个 Boss, 过 Boss 的差, 通关率的差, 奖励的差)}，和几个局面。"""
    z = load("ball")
    p, w, v = (cube(z, x)[0] for x in (passed(z), win(z["stage"]), worth(z["stage"])))
    pick = lambda x, j: x[:, j].mean(1) if isinstance(j, slice) else x[:, j]
    return {b: (pick(p, j)[:, 0].mean(), *(gap(pick(x, j)[:, 1] - pick(x, j)[:, 0]) for x in (p, w, v))) for j, b in [*enumerate(z["kinds"].tolist()), (slice(None), "全部")]}, len(p)


def spent():
    """rich：离店时留够 25 元，多的钱拿去开塔罗包、再加上刷新。([过这个 Boss, 通关率], {做法: (过 Boss 的差, 通关率的差, 奖励的差)}, {各做法每局开几个塔罗包、刷新几次、规则插手几次}, 几个局面)。"""
    z = load("rich")
    p, w, v, a, r, f = (cube(z, x)[0][:, 0] for x in (passed(z), win(z["stage"]), worth(z["stage"]), z["packs"], z["rolls"], z["fires"]))
    return [p[:, 0].mean(), w[:, 0].mean()], {k: tuple(gap(x[:, i] - x[:, 0]) for x in (p, w, v)) for i, k in ((1, "只开塔罗包"), (2, "再加刷新"))}, np.stack([a.mean(0), r.mean(0), f.mean(0)]), len(p)


def pairing():
    """同一个局面、同样的牌，两种做法各打一遍再相减，比各打各的省多少局：方差之比。(多一张正义, 只改用牌的时机)。"""
    out = []
    for name in ("gift", "prep"):
        z = load(name)
        p = cube(z, passed(z))[0]
        out.append(float(((p[:, :, 1] - p[:, :, 0]).var(0) / (p[:, :, 1].var(0) + p[:, :, 0].var(0))).mean()))
    return out


def richer(boss="bl_flint"):
    """照它自己打的局里，进 Boss 门时手里带 0、1、2 张塔罗牌的，过关率各是多少。只是一起出现，不是因果。"""
    z = load("prep")
    p, h, j = cube(z, passed(z))[0], cube(z, z["held"])[0], z["kinds"].tolist().index(boss)
    return [p[h[:, j, 0] == n, j, 0].mean() for n in (0, 1, 2)]


def losing(name="main-mean"):
    """输掉的局死在哪：{"share": 小盲、大盲、Boss 各占几成, 底注: 走到这个底注的局里，死在小盲、大盲、Boss 的比例}。"""
    s = np.concatenate([np.load(test.path(name, p))["stage"] for p in test.PARTS])
    lost = s[s < 24]
    return {"share": [(lost % 3 == k).mean() for k in range(3)]} | {a: [(s == 3 * a - 3 + k).sum() / (s >= 3 * a - 3).sum() for k in range(3)] for a in range(1, 9)}


def skipped():
    """tag：同一个局面，打和跳各走一遍。{(标签, 小盲还是大盲): {Boss: (打着过 Boss, 跳着过, 过 Boss 的差, 通关率的差, 奖励的差)}}，"全部" 是合起来，"n" 是几个局面。"""
    z = load("tag")
    p, who = cube(z, passed(z))
    w, v = cube(z, win(z["stage"]))[0], cube(z, worth(z["stage"]))[0]
    names, out = z["kinds"].tolist(), {}
    group = {"难的": [names.index(b) for b in names if b in HARD], "别的": [names.index(b) for b in names if b not in HARD], "全部": [*range(len(names))]}
    for t, key in enumerate((("杂耍标签", "大盲"), ("Boss 标签", "小盲"), ("Boss 标签", "大盲"))):
        q, row = who[:, 0] == t, {}
        for b, j in [*((b, [i]) for i, b in enumerate(names)), *group.items()]:
            d = lambda x: x[q][:, j, 1].mean(1) - x[q][:, j, 0].mean(1)
            row[b] = p[q][:, j, 0].mean(), p[q][:, j, 1].mean(), gap(d(p)), gap(d(w)), gap(d(v))
        out[key] = row | {"n": int(q.sum())}
    return out


def skip_when(bosses=("bl_flint", "bl_wall", "bl_water")):
    """tag：碰上最难的三种 Boss，不同底注跳过的得失。{(标签, 小盲还是大盲): {底注: (过 Boss 的差, 通关率的差, 奖励的差, 几个局面)}}。"""
    z = load("tag")
    p, who = cube(z, passed(z))
    w, v = cube(z, win(z["stage"]))[0], cube(z, worth(z["stage"]))[0]
    j, out = [z["kinds"].tolist().index(b) for b in bosses], {}
    for t, key in enumerate((("杂耍标签", "大盲"), ("Boss 标签", "小盲"), ("Boss 标签", "大盲"))):
        out[key] = {}
        for zh, antes in (("第 3、4 底注", (3, 4)), ("第 5、6 底注", (5, 6)), ("第 7 底注", (7,))):
            q = (who[:, 0] == t) & np.isin(who[:, 1], antes)
            out[key][zh] = (*(gap((x[q][:, j, 1] - x[q][:, j, 0]).mean(1)) for x in (p, w, v)), int(q.sum()))
    return out


def last_skip():
    """late：第 8 底注，过了就是通关。{(标签, 小盲还是大盲): {Boss: (打着通关, 跳着通关, 差和误差, 几个局面)}}。同一个局面重抽几次的先平均。"""
    z = load("late")
    w, who = cube(z, win(z["stage"]))
    spot = z["who"][:: w.shape[1] * w.shape[2], 1]
    out = {}
    for t, key in enumerate((("杂耍标签", "大盲"), ("Boss 标签", "小盲"), ("Boss 标签", "大盲"))):
        q = who[:, 0] == t
        ids = np.unique(spot[q])
        each = np.stack([w[q & (spot == i)].mean(0) for i in ids])  # 局面 × Boss × 做法
        row = {b: (each[:, j, 0].mean(), each[:, j, 1].mean(), gap(each[:, j, 1] - each[:, j, 0]), len(ids)) for j, b in enumerate(z["kinds"].tolist())}
        both = each.mean(1)
        out[key] = row | {"全部": (both[:, 0].mean(), both[:, 1].mean(), gap(both[:, 1] - both[:, 0]), len(ids))}
    return out


def skipping(name="main-mean"):
    """真打的牌局里，跳大盲拿杂耍标签的比例 {底注: 比例}；第 8 底注跳过拿 Boss 标签，碰上两种最后的 Boss 各 (跳过, 见到)。"""
    d = load(f"ledger-{name}")["doors"]
    k = lambda c: d[:, D.index(c)]
    j = (k("tag") == TAGS.index("tag_juggle")) & (k("slot") == 1)
    b = (k("tag") == TAGS.index("tag_boss")) & (k("ante") == 8)
    return {zh: k("skip")[j & np.isin(k("ante"), a)].mean() for zh, a in (("第 3、4 底注", (3, 4)), ("第 5、6 底注", (5, 6)), ("第 7 底注", (7,)), ("第 8 底注", (8,)))}, {x: (int(k("skip")[(q := b & (k("boss") == BOSS.index(x)))].sum()), int(q.sum())) for x in ("bl_final_vessel", "bl_final_bell")}


def unlearned():
    """第 8 底注该跳而没跳的，一共还能多通关几成：每局碰上的机会 × 跳过多出来的 × 现在没跳的比例。"""
    x, often, (rate, vessel) = last_skip(), chances(), skipping()
    miss = 1 - vessel["bl_final_vessel"][0] / vessel["bl_final_vessel"][1]
    juggle = often["杂耍标签", "大盲"][8] / 1000 * x["杂耍标签", "大盲"]["全部"][2][0] * (1 - rate["第 8 底注"])
    return juggle + sum(often["Boss 标签", s][8] / 1000 / 2 * x["Boss 标签", s]["bl_final_vessel"][2][0] * miss for s in ("小盲", "大盲"))


def chances(name="main"):
    """每千局里，大盲（小盲）跳过拿这个标签的机会有几次：{(标签, 小盲还是大盲): {底注: 次数}}。"""
    z = load(f"ledger-{name}")
    d, n = z["doors"], int(z["games"])
    k = lambda c: d[:, D.index(c)]
    return {(zh, slot): {a: 1000 * ((k("tag") == TAGS.index(t)) & (k("slot") == i) & (k("ante") == a)).sum() / n for a in range(1, 9)} for t, zh in (("tag_juggle", "杂耍标签"), ("tag_boss", "Boss 标签")) for i, slot in enumerate(("小盲", "大盲"))}


def tries(updates=44, games=240, drills=400):
    """一次训练里，按起点给的概率，跳过 Boss 标签、杂耍标签能试到几次：{(标签, 范围): (每千局出现几次, 概率, 一次训练试到几次)}。
    普通局和送牌的局都按每千局的次数算；从底注开头练准备的那些场，每场是一个底注，另外算。"""
    from ..pool import weights

    z, q, out = load("ledger-base"), load("chance"), {}
    d, n = z["doors"], int(z["games"])
    k = lambda c: d[:, D.index(c)]
    odds = sum(weights("ante").get(b, 0) for b in HARD)  # 练准备的场里抽到难 Boss 的机会
    for t, zh in (("tag_boss", "Boss 标签"), ("tag_juggle", "杂耍标签")):
        at, seen = k("tag") == TAGS.index(t), q["tag"] == t
        hard, seen_hard = at & (k("slot") == 1) & np.isin(k("boss"), [BOSS.index(b) for b in HARD]), seen & (q["slot"] == "Big") & np.isin(q["boss"], HARD)
        one = (at & (k("slot") == 1)).sum() / (k("slot") == 1).sum()  # 随便一个大盲，是这个标签的机会
        for scope, m, s, more in (("全部", at, seen, 2 * one * updates * drills), ("大盲，Boss 是难的", hard, seen_hard, one * odds * updates * drills)):
            chance = np.nanmean(q["p0"][s])
            out[zh, scope] = m.sum() / n * 1000, chance, (m.sum() / n * updates * games + more) * chance, np.nanmean([np.nanmean(q[f"p{i}"][s]) for i in (1, 2, 3)]), np.nanmean(q["p4"][s])
    return out


def skip_rates(names=("base", "main", "main-mean")):
    """实际打的牌局里跳过的比例：{名目: {(标签, 范围): (跳过, 见到)}}。"""
    out = {}
    for name in names:
        z = load(f"ledger-{name}")
        d = z["doors"]
        k = lambda c: d[:, D.index(c)]
        hard, row = np.isin(k("boss"), [BOSS.index(b) for b in HARD]), {}
        for t, zh in (("tag_boss", "Boss 标签"), ("tag_juggle", "杂耍标签")):
            on = k("tag") == TAGS.index(t)
            for scope, m in (("全部", on), ("大盲，Boss 是难的", on & (k("slot") == 1) & hard), ("大盲，Boss 是钩子", on & (k("slot") == 1) & (k("boss") == BOSS.index("bl_hook")))):
                row[zh, scope] = int(k("skip")[m].sum()), int(m.sum())
        out[name] = row | {"每局跳几次": k("skip").sum() / int(z["games"])}
    return out


def rerolled():
    """redo：没有优惠券、有券随它用、有券而且碰上难的就重抽。{Boss: (没有时过 Boss, 有券的差, 加规则的差, 通关率的两个差, 各重抽几次)}。"""
    z = load("redo")
    p, w, v, u = (cube(z, x)[0] for x in (passed(z), win(z["stage"]), worth(z["stage"]), z["used"]))
    out = {}
    for j, b in [*enumerate(z["kinds"].tolist()), (slice(None), "全部")]:
        t = lambda x: x[:, j].mean(1) if isinstance(j, slice) else x[:, j]
        P, W, V, U = t(p), t(w), t(v), t(u)
        out[b] = P[:, 0].mean(), gap(P[:, 1] - P[:, 0]), gap(P[:, 2] - P[:, 0]), gap(W[:, 1] - W[:, 0]), gap(W[:, 2] - W[:, 0]), gap(V[:, 2] - V[:, 0]), U.mean(0)[1:]
    return out, len(p)


def rerolled_hard():
    """redo：四种难的 Boss 合起来，加规则的那一遍比没有券：(过 Boss 的差, 通关率的差, 奖励的差)。"""
    z = load("redo")
    return tuple(gap((x[:, :4, 2] - x[:, :4, 0]).mean(1)) for x in (cube(z, y)[0] for y in (passed(z), win(z["stage"]), worth(z["stage"]))))


def steps():
    """(第一家店到 Boss 门口隔几次决定的中位数, 买来囤着的塔罗牌隔几次决定才在 Boss 战里用掉的中位数)。"""
    z = load("steps")
    return float(np.median(z["door"])), float(np.median(z["use"]))


def show(x):
    """小数留四位，数组、numpy 的数都写成普通的样子。"""
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}: {show(v)}" for k, v in x.items()) + "}"
    if isinstance(x, (list, tuple, np.ndarray)):
        return "(" + ", ".join(map(show, x)) + ")"
    return f"{x:.4g}" if isinstance(x, (float, np.floating)) else str(x)


if __name__ == "__main__":
    for f in (soup, flips, stretched, banned, reached, turning, turned, held_by_ante, taken, given, prepared, stocking, gifted, skipped, tries, skip_rates, rerolled, steps, stake, richer, losing, agreed, loosely, roomy, spent, pairing, skip_when, last_skip, chances, rerolled_hard, skipping, unlearned):
        try:
            x = show(f())
        except (TypeError, FileNotFoundError) as e:
            x = f"还没有：{e}"
        print(f"\n== {f.__name__}\n{x}")
