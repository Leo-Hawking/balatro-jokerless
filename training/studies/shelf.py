"""货架上单卖的塔罗牌，“用了会涨多少”这个数准不准：先算出来，再真买下来打，看两边对不对得上。

    python -m training.studies.shelf walk 101 102 103   # 每次训练 512 个局面，买和不买各打 4 次，一次训练约 3 分钟
    python -m training.studies.shelf tell               # 只读存好的结果

卡包里的塔罗牌，网络看得到用在最好的目标上价值涨多少，货架上单卖的看不到（要先有手牌才能挑目标）。补上以前先量两件事：
这个数能不能分出好坏；照它买，能多过几个底注。算法：从牌组里随机抽几手牌，每手挑最好的目标，记下涨多少。买下来可以留到合适的手牌再用，所以除了平均，也看最好的几手。
“不买”是网络在剩下的选项里自己最想做的那一个。
"""

import argparse
import gzip
import pickle

import numpy as np
import torch
from balatro_rl import Env

from ..crew import Crew, contest
from ..encoding import DEVICE, encode
from ..plans import NAMES, whole
from ..replay import goods, network, store
from ..shopnet import visit
from ..splits import CONFIRM7, dev_branch
from ..tarot import AIMED, T, as_opening, search
from ..text import table
from .branches import spread
from .confirm_plans import OLD, RUNS, cases, path
from .headstart import OUT

STATES, REPEATS, DEALS, SHIFT = 512, 4, 16, 20_000_000


@torch.no_grad()
def ahead(play, obs, keys, rng, deals=DEALS):
    """每个局面的这张塔罗牌：抽 deals 手牌，每手用在最好的目标上，价值涨多少。返回 局面 × 手。"""
    hands, cards = [], []
    for o, key in zip(obs, keys):
        deck = whole(o)
        for _ in range(deals):
            at = rng.permutation(len(deck))
            hands.append(as_opening(o | {"hand": [deck[i] for i in at[: o["hand_size"]]], "unseen": [deck[i] for i in at[o["hand_size"] :]], "discard": []}))
            cards.append([T[key]])
    gain = [search(play, encode(hands[i : i + 1024]), torch.tensor(cards[i : i + 1024], device=DEVICE), held=False)[1][:, 0] for i in range(0, len(hands), 1024)]
    return torch.cat(gain).double().cpu().numpy().reshape(len(obs), deals)


def pick(seed, n):
    """每局随机取一处：货架上有要选目标的塔罗牌，买得起也放得下。"""
    roots, rng, out = CONFIRM7[seed % 4 * 2 * 2048 :][:2048], np.random.default_rng(seed), []
    logs = pickle.loads(gzip.decompress(path(seed, f"{OLD}·{NAMES[0]}", "-logs.pkl.gz").read_bytes()))
    for g in rng.permutation(len(logs)):
        env, found, seen = Env(roots[g]), [], set()
        for i, action in enumerate(logs[g]):
            obs = env.observe()
            if obs["phase"] == "shop" and any(k in AIMED for k, _ in obs["shop"]):
                legal = env.legal_actions()
                for j, (key, cost) in enumerate(obs["shop"]):
                    if key in AIMED and (obs["ante"], obs["next_blind"], key) not in seen and ("buy_card", j) in legal:
                        seen.add((obs["ante"], obs["next_blind"], key))
                        found.append((i, j, key, cost, obs, env.clone()))
            env.step(action)
        if found:
            i, j, key, cost, obs, env = found[rng.integers(len(found))]
            out.append({"root": roots[g], "prefix": logs[g][:i], "slot": j, "key": key, "cost": cost, "obs": obs, "env": env})
            if len(out) == n:
                break
    return out


@torch.no_grad()
def run(seed, n=STATES, repeats=REPEATS):
    name = cases(seed)[f"{OLD}·{NAMES[0]}"][0]
    play, shop, stock, some = network(name), store(name, raw=True), goods(name), pick(seed, n)
    gain, slots, prob = ahead(play, [c["obs"] for c in some], [c["key"] for c in some], np.random.default_rng(seed)), [], []
    for i in range(0, len(some), 256):
        part = some[i : i + 256]
        rows, x = visit(play, [c["obs"] for c in part], [c["env"] for c in part], stock)
        slots += rows
        prob += shop(x).logp.exp().tolist()
    for c, row, p, g in zip(some, slots, prob, gain):
        buy = ("buy_card", c["slot"])
        c["ways"] = buy, max(((q, a) for a, q in zip(row, p) if a is not None and a != buy), key=lambda x: x[0])[1]
        c["p"], c["gain"], c["ante"], c["cash"] = p[row.index(buy)] if buy in row else 0.0, g, c["obs"]["ante"], c["obs"]["dollars"]
    jobs = [(i, w, r) for i in range(len(some)) for w in range(2) for r in range(repeats)]
    crew = Crew(stock, 8, 8)
    starts = [((some[i]["root"],), some[i]["prefix"], dev_branch(SHIFT + (seed % 4) * 1_000_000 + i * repeats + r), some[i]["ways"][w]) for i, w, r in jobs]
    stage = contest(play, shop, crew, range(len(jobs)), starts)["stage"].reshape(len(some), 2, repeats)
    crew.close()
    return {"stage": stage, "about": [{k: c[k] for k in ("root", "key", "cost", "ways", "p", "gain", "ante", "cash")} for c in some]}


def gather(seeds=RUNS):
    return [pickle.loads((OUT / f"shelf-{s}.pkl").read_bytes()) for s in seeds]


NUMBERS = {"平均": lambda g: g.mean(1), "最好的四分之一": lambda g: np.sort(g, 1)[:, -g.shape[1] // 4 :].mean(1), "最好的一手": lambda g: g.max(1)}


def tell(found):
    """这个数每高一个标准差，真买下来多过几个底注；按它从低到高分三份，各份买下来值不值。"""
    about, far = [a for x in found for a in x["about"]], np.concatenate([x["stage"] for x in found]) // 3
    roots, gain, real = np.array([a["root"] for a in about]), np.stack([a["gain"] for a in about]), far[:, 0].mean(1) - far[:, 1].mean(1)
    mine, rows = np.array([a["p"] > 0.5 for a in about]), []
    for name, number in NUMBERS.items():
        g = number(gain)
        z = (g - g.mean()) / g.std()
        third = np.array_split(g.argsort(), 3)
        rows.append([name, "{:+.3f} ±{:.3f}".format(*spread(z * real, roots)), *("{:+.2f} ±{:.2f}".format(*spread(real[on], roots[on])) for on in third)])
    yield table(["这个数怎么算", "高一个标准差，多过几个底注", "最低的三分之一，买比不买多过几个", "中间三分之一", "最高的三分之一"], rows)
    rows = [[name, f"{on.sum():,}", "{:+.2f} ±{:.2f}".format(*spread(real[on], roots[on]))] for name, on in {"全部": mine | ~mine, "它自己会买的": mine, "它自己不买的": ~mine}.items()]
    keys = np.array([a["key"] for a in about])
    rows += [[k, f"{(keys == k).sum():,}", "{:+.2f} ±{:.2f}".format(*spread(real[keys == k], roots[keys == k]))] for k in sorted(set(keys)) if (keys == k).sum() > 30]
    yield table(["", "几张", "买比不买多过几个底注"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["walk", "tell"])
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--states", type=int, default=STATES)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    if args.what == "walk":
        for seed in args.seeds:
            x = run(seed, args.states, args.repeats)
            if args.states == STATES:
                (OUT / f"shelf-{seed}.pkl").write_bytes(pickle.dumps(x))
            far = x["stage"] // 3
            print(f"训练 {seed}：{len(far)} 张，买 {far[:, 0].mean():.2f}，不买 {far[:, 1].mean():.2f}，它自己会买 {np.mean([a['p'] > 0.5 for a in x['about']]):.0%}", flush=True)
        return
    for lines in tell(gather()):
        print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
