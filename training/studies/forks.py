"""岔路测试：同一个商店局面，两种选择各走一次，看哪边后来打过的底注多。

    python -m training.studies.forks T8-T862-s82-mlp                    # 东西买完、正要离店时：开一个标准包，还是直接走。约 3 分钟
    python -m training.studies.forks T8-T862-s82-mlp --pack Arcana      # 换成塔罗包（Arcana）、天体包（Celestial）、幻灵包（Spectral）
    python -m training.studies.forks T8-T862-s82-mlp --pack Voucher --keep 2000   # 换成店里那张优惠券，策略没有学过怎么用

两条路后面都由同一个策略自己打，没看到的牌用同一个种子重抽。只在策略自己打算离店的时候分岔，所以量的是“剩下的钱拿来开包，值不值”。
按局面分开看：第几底注；这家店原来有没有天体包、塔罗包；牌组里有没有强化过的牌；开完还剩多少钱。
"""

import argparse
import json

import numpy as np
from balatro_rl import Env

from ..ante_two import DATA
from ..crew import Crew, contest
from ..replay import goods, network, store
from ..splits import dev_branch
from ..text import table
from .probe import VOUCHERS
from .tarot_evidence import block

KEEP = 1000  # 每个底注最多留多少个局面
VOUCHER = "Voucher"
TICKETS = {start["vouchers"][0]: name.removeprefix("优惠券：") for name, start in VOUCHERS.items() if start}  # 改变任务本身的两种不在内，见 probe.VOUCHERS
LEVEL = {"Celestial": 0, "Arcana": 1, "Standard": 2, "Spectral": 3}  # 商店开放到哪一档才有这种包


def another(obs, legal, pack):
    """除了离店，另一条路怎么走：(动作, 花几元, 是什么)。店里没有或者买不起是 None。"""
    if pack == VOUCHER:
        shelf = ((("buy_voucher", j), cost, TICKETS.get(k)) for j, (k, cost) in enumerate(obs["shop_vouchers"]))
    else:
        shelf = ((("open_pack", j), cost, k if k.split("_")[1] == pack.lower() else None) for j, (k, cost) in enumerate(obs["shop_packs"]))
    return next((x for x in shelf if x[2] and x[0] in legal), None)


def moments(run, nets, crew, pack, games):
    """打一批普通开局，找出策略正要离店、又买得起这样东西的时候。返回 [(开局种子, 走到这里的动作, 买它的动作, 局面说明)]。"""
    roots, found = block(run, games), []
    contest(*nets, crew, roots)
    logs = crew.logs()
    for k, root in enumerate(roots):
        env, packs, log = Env(root), None, logs[k]
        for i, action in enumerate(log):
            obs = env.observe()
            if obs["phase"] == "shop":
                packs = packs or [k.split("_")[1] for k, _ in obs["shop_packs"]]  # 刚进店时摆着哪两个包
                if action == ("leave_shop",):
                    if way := another(obs, set(env.legal_actions()), pack):
                        deck = [c for zone in ("hand", "unseen", "discard") for c in obs[zone]]
                        state = {"ante": obs["ante"], "left": obs["dollars"] - way[1], "other": bool({"celestial", "arcana"} & set(packs) - {pack.lower()}), "strong": sum(any(c[2:5]) for c in deck), "what": way[2]}
                        found.append((root, log[:i], way[0], state))
                    packs = None
            env.step(action)
    return found


def both(nets, crew, found):
    """每个局面离店和买它各走一次，返回两列打过几个底注。"""
    starts = [((root,), log, dev_branch(3_100_000 + i), action) for way in (0, 1) for i, (root, log, pack, _) in enumerate(found) for action in [(("leave_shop",), pack)[way]]]
    stage = np.concatenate([contest(*nets, crew, range(len(starts[i : i + 2048])), starts[i : i + 2048])["stage"] for i in range(0, len(starts), 2048)])
    return stage.reshape(2, -1) // 3


def path(run, pack="Standard"):
    return DATA / run / f"forks-{pack}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--pack", choices=[*LEVEL, VOUCHER], default="Standard")
    parser.add_argument("--games", type=int, default=2048)
    parser.add_argument("--keep", type=int, default=KEEP)
    args = parser.parse_args()
    crew = Crew(max(goods(args.run), LEVEL.get(args.pack, 0)), 8)  # 趁还没装网络就分进程，省内存
    nets = network(args.run), store(args.run, raw=True)
    found, rng, some = moments(args.run, nets, crew, args.pack, args.games), np.random.default_rng(0), []
    group = lambda s: min(s["ante"], 3)
    for a in (1, 2, 3):
        mine = [x for x in found if group(x[3]) == a]
        some += [mine[i] for i in rng.permutation(len(mine))[: args.keep]]
    leave, opened = both(nets, crew, some)
    at = {k: np.array([x[3][k] for x in some]) for k in some[0][3]}
    early = at["ante"] <= 2
    kinds = {
        "第 1 底注": at["ante"] == 1, "第 2 底注": at["ante"] == 2, "第 3 底注以后": at["ante"] >= 3,
        "前两个底注，这家店没有天体包、塔罗包": early & ~at["other"], "前两个底注，有天体包或塔罗包": early & at["other"],
        "前两个底注，牌组里还没有强化过的牌": early & (at["strong"] == 0), "前两个底注，已经有了": early & (at["strong"] > 0),
        "前两个底注，开完还剩 5 元以上": early & (at["left"] >= 5), "前两个底注，开完剩不到 5 元": early & (at["left"] < 5),
    }  # fmt: skip
    if args.pack == VOUCHER:
        kinds = {"全部": at["ante"] > 0, **{k: kinds[k] for k in ("第 1 底注", "第 2 底注", "第 3 底注以后")}}
        kinds |= {f"买完还剩 {a} 到 {b} 元" if b < 99 else f"买完还剩 {a} 元以上": (at["left"] >= a) & (at["left"] <= b) for a, b in ((0, 4), (5, 14), (15, 99))}
        kinds |= {name: at["what"] == name for name in TICKETS.values()}
    more = lambda d: f"{d.mean():+.2f} ±{1.96 * d.std() / len(d) ** 0.5:.2f}"
    path(args.run, args.pack).write_text(json.dumps({name: {"n": int(on.sum()), "leave": leave[on].tolist(), "open": opened[on].tolist()} for name, on in kinds.items()}, ensure_ascii=False))
    rows = [[name, f"{on.sum():,}", f"{leave[on].mean():.2f}", f"{opened[on].mean():.2f}", more((opened - leave)[on])] for name, on in kinds.items() if on.sum() > 50]
    print("\n".join(table([f"{args.run}：剩下的钱{'买店里的优惠券' if args.pack == VOUCHER else f'开一个 {args.pack} 包'}", "几个局面", "直接离店，平均过几个底注", "买", "买比不买多过几个"], rows)))


if __name__ == "__main__":
    main()
