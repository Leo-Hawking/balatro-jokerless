"""独立新局上的评估（training-plan 08）。一根种子一局，贪心解码，没有搜索。"""

import numpy as np
import torch
from balatro_rl import Env

from .encoding import NUMS, SLOTS, TAROTS, encode
from .runner import Game, b0, play_all
from .splits import dev_branch
from .tarot import decide, merged, options, pack, rows, search


def aimed(net, raw, kind, sub, heat=0.0):
    """决定用掉塔罗牌的那几行，把 sub 换成往后看一步挑出来的目标。"""
    if merged(raw):
        from .onenet import aim  # onenet 要用到这个文件的上游，只能到这里才导入

        return aim(net, raw, kind, sub, heat)
    use = (kind >= 2).nonzero()[:, 0]
    if len(use):
        part = rows(raw, use)
        sub = sub.clone()
        sub[use] = search(net, part, options(part).gather(1, kind[use, None] - 2), heat)[0][:, 0]
    return sub


def greedy(net, draws=True, size=1024, soon=False, anywhere=False, rescue=False):
    """网络的贪心策略。后三个开关只用来做对照：soon 是塔罗牌到手后第一次能用就用；anywhere 是目标随便挑；
    rescue 是只剩最后一次出牌、最高分也不够时，先把塔罗牌用掉再说。"""

    @torch.no_grad()
    def choose(obs):
        kinds, subs = [], []
        for i in range(0, len(obs), size):
            raw = encode(obs[i : i + size])
            x = pack(raw)
            k, s = (decide(x, net) if draws else net(x.open(draws))).greedy()
            can = x.can_use.any(1)
            if soon:
                k = torch.where(can, 2 + x.can_use.long().argmax(1), k)
            if rescue and can.any():  # x.use 里紧跟在牌名后面的几列见 tarot.look
                after, enough = x.use[..., len(TAROTS) + 1], x.use[..., len(TAROTS) + 2].amax(1) > 0
                k = torch.where(can & (k == 0) & (raw.nums[:, NUMS.index("hands")] == 1) & ~enough, 2 + after.argmax(1), k)
            s = aimed(net, raw, k, s, 1000.0 if anywhere else 0.0)
            kinds += k.tolist()
            subs += s.tolist()
        return kinds, subs

    return choose


COUNTS = ("planet", "celestial", "reroll", "tarot", "arcana", "used", "sell", "standard", "spectral", "buy_voucher", "sell_planet", "skip_blind", "reroll_boss")  # 买明牌星球、开天体包、刷新、买塔罗牌、开塔罗包、盲注里用掉、卖掉、开标准包、开幻灵包、买优惠券、卖星球牌、跳过盲注、重抽 Boss


def place(before, cleared):
    """打完这一手以后走到第几个盲注：before 是出手之前的局面，cleared 是这一手过了没有。"""
    return max(0, 3 * (before["ante"] - 1) + SLOTS[before["next_blind"]] + bool(cleared))


def run(roots, choose, build=b0, task="ante", shop=None, goods=0):
    """从默认开局连打到任务结束。stage 是打过的盲注数：0 首盲就输，3 是过了底注 1 的 Boss，6 是过了底注 2 的。
    给了 shop（商店网络）就不用 build，goods 是商店开放到哪一档。shop 一栏是每局各几次，名目见 COUNTS。
    象形文字会退一个底注，跳过的盲注也往后数，所以 stage 是最后走到第几个盲注，每出一手按现在的位置重新数。"""
    games = [Game(Env(r), None if shop else build, goods=goods) for r in roots]
    boss = [np.array([g.obs["blinds"][2] for g in games]), np.full(len(games), "", "U16")]
    stage, plays, discards = np.zeros((3, len(games)), int)
    for i, before, kind, _, cleared in play_all(games, choose, task, shop):
        discards[i] += kind == 1
        plays[i] += kind == 0
        if before["ante"] == 2:
            boss[1][i] = before["blinds"][2]
        stage[i] = place(before, cleared)
    return {"root": np.array(roots), "boss": boss[0], "boss2": boss[1], "stage": stage, "plays": plays, "discards": discards,
            "shop": np.array([[g.count[k] for k in COUNTS] for g in games])}  # fmt: skip


def entries(anchors, choose):
    """从固定的练习入口接着打，每个入口恢复一次。返回 {入口: (打过 Boss 的局数, 局数)}。"""
    games = []
    for i, a in enumerate(anchors):
        env = a.env.clone()
        env.resample_hidden(dev_branch(i))
        games.append(Game(env))
    won = np.zeros(len(games), bool)
    for i, before, _, _, cleared in play_all(games, choose):
        won[i] |= cleared and before["next_blind"] == "Boss"
    slot = np.array([a.slot for a in anchors])
    return {s: (int(won[slot == s].sum()), int((slot == s).sum())) for s in ("Big", "Boss")}


def wilson(k, n, z=1.959964):
    p, w = k / n, z * z / n
    mid, half = (p + w / 2) / (1 + w), z * ((p * (1 - p) + w / 4) / n) ** 0.5 / (1 + w)
    return mid - half, mid + half


def summary(r):
    """各盲都用“实际开打的局数”作分母，P1 用全部开局。"""
    n, reach = len(r["stage"]), [int((r["stage"] >= k).sum()) for k in range(7)]
    return {
        "n": n, "small": reach[1] / n, "big": reach[2] / max(reach[1], 1), "boss": reach[3] / max(reach[2], 1),
        "reach_big": reach[1], "reach_boss": reach[2], "pass_boss": reach[3],
        "P1": reach[3] / n, "P1_ci": wilson(reach[3], n),
        "discards": float(r["discards"].mean()), "plays": float(r["plays"].mean()),
        "by_boss": {b: [int(((r["boss"] == b) & (r["stage"] >= k)).sum()) for k in (2, 3)] for b in sorted(set(r["boss"]))},
    }  # fmt: skip


def antes(r, goal):
    """打过第 1 到第 goal 个底注的局数占全部开局的比例。"""
    return [float((r["stage"] >= 3 * k).mean()) for k in range(1, goal + 1)]


def summary2(r):
    """第二底注的结果。P1、P2 的分母是全部开局，各盲和各 Boss 用实际开打的局数。"""
    n, reach = len(r["stage"]), [int((r["stage"] >= k).sum()) for k in range(7)]
    return {
        "n": n, "P1": reach[3] / n, "P2": reach[6] / n, "P2_ci": wilson(reach[6], n), "reach": reach,
        "blinds": [b / max(a, 1) for a, b in zip(reach, reach[1:])], "plays": float(r["plays"].mean()), "discards": float(r["discards"].mean()),
        "by_boss": {b: [int(((r["boss2"] == b) & (r["stage"] >= k)).sum()) for k in (5, 6)] for b in sorted(set(r["boss2"]) - {""})},
    }  # fmt: skip


def paired(a, b, draws=10_000, seed=0, goal=3):
    """同一批根上打过 goal 盲的比例之差 a − b，以根为单位成对 bootstrap。返回差值、95% 区间、仅 a 过、仅 b 过。"""
    assert (a["root"] == b["root"]).all()
    x, y = a["stage"] >= goal, b["stage"] >= goal
    n, only_a, only_b = len(x), int((x & ~y).sum()), int((y & ~x).sum())
    # 差值只取决于三类根的个数，直接对个数重抽
    s = np.random.default_rng(seed).multinomial(n, [only_a / n, only_b / n, 1 - (only_a + only_b) / n], draws)
    low, high = np.quantile((s[:, 0] - s[:, 1]) / n, [0.025, 0.975])
    return {"diff": (only_a - only_b) / n, "ci": (float(low), float(high)), "only_a": only_a, "only_b": only_b}
