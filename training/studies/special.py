"""两个策略打同一批开局，看谁更会用特殊的牌组：普通开局，和开局就送一副随机改过的牌组（decks.random_start）。

    python -m training.studies.special T8-T861-s81-mlp T8-T861-s81-former       # 每个策略约 1 分钟，打过的不再打
    python -m training.studies.special 对照1 新的1 对照2 新的2 …                  # 两个两个一对，最后给出各对的平均和区间

送的牌组是训练时没见过的一批，每个策略拿到的完全一样。区间按对数算，所以重新训练的运气也包含在内；只给一对时没有区间。
"""

import sys

import numpy as np
from balatro_rl import HANDS
from scipy import stats

from ..ante_two import DATA
from ..decks import random_start
from ..replay import HAND, network
from ..splits import PROBE
from ..text import table
from .cards import guess
from .gifts import travel
from .pilots import final

GAMES = 4096
SEED = 20261226  # 只用来抽这一批牌组，和训练用的互不相干


def start(i):
    return random_start(np.random.default_rng((SEED, i)))


def played(run):
    """这个策略拿到这批牌组后，每局打过几个盲注、留住几张蓝封、打了什么牌型。"""
    path = DATA / run / f"special-{GAMES}.npz"
    if not path.exists():
        np.savez_compressed(path, **travel(run, PROBE[-GAMES:], [start(i) for i in range(GAMES)]))
    return dict(np.load(path))


def kinds():
    """{牌组种类: 哪些局}。一局可以同时算进几种。"""
    decks = [start(i)["deck"] for i in range(GAMES)]
    most = lambda k: np.array([max(np.unique([str(c[k]) for c in d], return_counts=True)[1]) for d in decks])
    count = lambda k, *names: np.array([sum(c[k] in names for c in d) for d in decks])
    blue, suit, rank, size = count(4, "Blue"), most(0), most(1), np.array([len(d) for d in decks])
    return {
        "全部送的牌组": size > 0,
        "有 2 张以上蓝封": blue >= 2,
        "一种花色 20 张以上": suit >= 20,
        "有蓝封，一种花色 18 张以上": (blue >= 1) & (suit >= 18),
        "4 张以上玻璃牌或钢铁牌": count(2, "m_glass", "m_steel") >= 4,
        "一种点数 8 张以上": rank >= 8,
        "不到 45 张": size < 45,
    }


def alone():
    """{改了什么: 哪些局}：牌组只有这一种改动，别的什么都没送，看得出这一种改动它会不会用。"""
    starts = [start(i) for i in range(GAMES)]
    most = lambda k: np.array([max(np.unique([c[k] for c in s["deck"]], return_counts=True)[1]) for s in starts])
    bare = np.array([set(s) == {"deck"} and all(x is None for c in s["deck"] for x in c[2:]) for s in starts])
    suit, rank, size = most(0), most(1), np.array([len(s["deck"]) for s in starts])
    return {
        "只改花色，一种有 20 张以上": bare & (suit >= 20) & (rank == 4) & (size == 52),
        "只删牌，不到 45 张": bare & (size < 45) & (suit <= 13) & (rank <= 4),
        "只改点数，一种有 8 张以上": bare & (rank >= 8) & (suit == 13) & (size == 52),
    }


def believed(run):
    """开局第一手，价值头觉得每局能过几个底注。和 played 是同一批牌组。"""
    path = DATA / run / f"believed-{GAMES}.npy"
    if not path.exists():
        net, roots, starts = network(run), PROBE[-GAMES:], [start(i) for i in range(GAMES)]
        np.save(path, np.concatenate([guess(net, roots[i : i + 512], starts[i : i + 512]) for i in range(0, GAMES, 512)]))
    return np.load(path)


def parts():
    """{这副牌组有什么: 每局一个数}，拿来估每样东西值多少。两样东西的乘积是“一起有时额外多出来的”。"""
    starts = [start(i) for i in range(GAMES)]
    decks, count = [s["deck"] for s in starts], lambda k, *names: np.array([sum(c[k] in names for c in s["deck"]) for s in starts], float)
    size = np.array([len(d) for d in decks], float)
    suit = np.array([max(np.unique([c[0] for c in d], return_counts=True)[1]) for d in decks]) / size
    blue, same = count(4, "Blue"), (suit - 0.25) * 52 / 5
    return {
        "1 张蓝封": blue, "1 张红封": count(4, "Red"), "1 张金封": count(4, "Gold"), "1 张紫封": count(4, "Purple"), "1 张闪箔、镭射或多彩": count(3, "foil", "holo", "polychrome"),
        "1 张玻璃牌": count(2, "m_glass"), "1 张钢铁牌": count(2, "m_steel"), "牌组少 2 张牌": (52 - size) / 2, "5 张牌换成同一种花色": same, "同上，每有 1 张蓝封再加": blue * same,
        "开局多 4 元": np.array([s.get("dollars", 4) - 4 for s in starts]) / 4,
    }  # fmt: skip


def steps():
    """把改牌组拆成一段一段，看头几张和后几张哪个值钱：换花色每 3 张（一张塔罗牌），删牌每 2 张，同一点数每多 2 张。别的东西同 parts。"""
    decks, have = [start(i)["deck"] for i in range(GAMES)], parts()
    most = lambda k: np.array([max(np.unique([c[k] for c in d], return_counts=True)[1]) for d in decks], float)
    size = np.array([len(d) for d in decks], float)
    suit, cut, blue = (most(0) / size - 0.25) * 52, 52 - size, have["1 张蓝封"] > 0
    first, later = np.minimum(suit, 6) / 3, np.maximum(suit - 6, 0) / 3
    return {
        "没有蓝封，换花色头 6 张": first * ~blue, "没有蓝封，换花色 6 张以后": later * ~blue, "有蓝封，换花色头 6 张": first * blue, "有蓝封，换花色 6 张以后": later * blue,
        "删牌头 4 张": np.minimum(cut, 4) / 2, "删牌 4 张以后": np.maximum(cut - 4, 0) / 2, "集中点数": (most(1) - 4) / 2,
    } | {k: x for k, x in have.items() if k.startswith(("1 张", "开局多"))}  # fmt: skip


def prices(antes, parts):
    """每样东西平均值几个底注：拿每局平均过几个底注对牌组里有什么做线性回归。返回 {名字: (值多少, 95% 区间的一半)}。
    只估平均的单价：默认多一张和多两张一样值钱，也没有管贴在什么牌上。"""
    x = np.column_stack([np.ones(len(antes)), *parts.values()])
    beta, *_ = np.linalg.lstsq(x, antes, rcond=None)
    spread = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * ((antes - x @ beta) ** 2).sum() / (len(antes) - x.shape[1]))
    return {k: (b, 1.96 * s) for k, b, s in zip(parts, beta[1:], spread[1:])}


def middle(d):
    """各对差值的平均，和 95% 区间的一半。"""
    return d.mean(), stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("nan")


def main():
    runs = sys.argv[1:]
    assert runs and len(runs) % 2 == 0, "两个两个一对：对照、新的"
    sides, groups = (runs[::2], runs[1::2]), kinds()
    special = {r: played(r) for r in runs}
    antes = {"普通开局": [np.array([(final(r) // 3).mean() for r in side]) for side in sides]}
    antes |= {k: [np.array([(special[r]["stage"][on] // 3).mean() for r in side]) for side in sides] for k, on in groups.items()}
    rows = [[k, f"{groups[k].sum():,}" if k in groups else "6,144", f"{a.mean():.2f}", f"{b.mean():.2f}", "、".join(f"{x:+.2f}" for x in b - a), "{:+.3f} ±{:.3f}".format(*middle(b - a))] for k, (a, b) in antes.items()]
    print("\n".join(table(["开局", "每个策略几局", "对照平均过几个底注", "新的平均过几个底注", "各对的差", "平均差和 95% 区间"], rows)))
    rows = []
    for k, on in groups.items():
        for name, side in zip(("对照", "新的"), sides):
            hands = sum(special[r]["hands"][on].sum(0) for r in side)
            top = sorted(zip(hands / hands.sum(), HANDS), reverse=True)[:4]
            rows.append([k, name, "{:.2f}".format(sum(special[r]["blue"][on].sum() for r in side) / sum(special[r]["stage"][on].sum() for r in side)), "、".join(f"{HAND[h]} {x:.0%}" for x, h in top)])
    print("\n" + "\n".join(table(["开局", "", "每个打过的盲注留住几张蓝封", "打得最多的牌型"], rows)))
    price = [prices(np.mean([special[r]["stage"] // 3 for r in side], 0), parts()) for side in sides]
    print("\n" + "\n".join(table(["送的牌组里有什么", "对照，平均多过几个底注", "新的"], [[k, *("{:+.2f} ±{:.2f}".format(*p[k]) for p in price)] for k in price[0]])))


if __name__ == "__main__":
    main()
