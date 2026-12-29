"""每个商店决定的真值：把能选的每一项都走很多遍，看它选的那项比最好的那项差多少。

    python -m training.studies.regret walk --seed 92 --each 200 --repeats 32     # 每类决定各抽 200 个，每个选项打 32 局到底。约 30 分钟
    python -m training.studies.regret walk --seed 92 --each 600 --side play      # 盲注里的决定抽 600 个，每个取策略最想做的 5 个动作
    python -m training.studies.regret tell --seed 92                             # 读存好的结果，按决定的类别列表

两个用处：一是知道一步一步地看，商店里哪类决定亏得最多；二是给价值头当考卷：它觉得哪个选项好，和真打出来的差多少（见 exam）。
局面取自确认实验的牌局，每局每类最多取一个，所以互相独立。同一个局面的各个选项用同一批种子重抽没看到的牌。
"""

import argparse
import pickle

import numpy as np
import torch
from balatro_rl import Env

from ..crew import Crew, contest
from ..encoding import PICKS, encode
from ..models import what
from ..replay import goods as stock
from ..replay import network, store
from ..runner import PLANET_HAND
from ..shopnet import visit
from ..splits import dev_branch
from ..tarot import decide, pack
from ..text import table
from .branches import BLOCK, saved, spread
from .confirm_deck import OUT, cases
from .confirm_full import FULL

PHASES = {"shop": "货架前", "tarot_pack": "塔罗包", "planet_pack": "天体包", "standard_pack": "标准包", "spectral_pack": "幻灵包"}
BLIND = {"hand": "盲注里"}
TOP = 5  # 盲注里的决定只比策略最想做的这几个
FILE = {"shop": "regret", "play": "regret-play"}


def decisions(root, log, rng, phases=PHASES):
    """这一局里每类决定各随机取一个：(类别, 第几步, 局面, 环境)。"""
    env, found = Env(root), {}
    for i, action in enumerate(log):
        obs = env.observe()
        if obs["phase"] in phases and not any(k in PLANET_HAND for k, _ in obs["consumables"]) and (obs["phase"] != "hand" or action[0] in ("play", "discard")):
            n, old = found.get(obs["phase"], (0, None))
            found[obs["phase"]] = n + 1, (i, obs, env.clone()) if rng.random() * (n + 1) < 1 else old
        env.step(action)
    return [(phase, *x) for phase, (_, x) in found.items()]


@torch.no_grad()
def collect(seed, each, skip=0):
    """每类决定各 each 个：[{root, prefix, phase, ante, ways, mine, logp}]。ways 是能选的动作，mine 是它选了第几个。"""
    run = cases()[seed][FULL][0]
    play, shop, goods = network(run), store(run, raw=True), stock(run)
    rng, have, out = np.random.default_rng(seed + skip), dict.fromkeys(PHASES, 0), []
    for g, (root, log) in enumerate(zip(*saved(seed))):
        if g < skip or min(have.values()) >= each:
            continue
        some = [d for d in decisions(root, log, rng) if have[d[0]] < each]
        if not some:
            continue
        slots, x = visit(play, [o for *_, o, _ in some], [e for *_, e in some], goods)
        for (phase, i, obs, _), row, p in zip(some, slots, shop(x).logp.exp().tolist()):
            ways = [(a, q) for a, q in zip(row, p) if a is not None and q > 0]
            if len(ways) > 1:
                have[phase] += 1
                p = [q for _, q in ways]
                out.append({"root": root, "game": g, "prefix": log[:i], "phase": phase, "ante": obs["ante"], "ways": [a for a, _ in ways], "p": p, "mine": int(np.argmax(p)), "took": log[i]})
    return out, (play, shop, goods)


@torch.no_grad()
def moves(seed, each, skip=0):
    """盲注里的决定 each 个，每个取策略最想做的 TOP 个出牌或弃牌。返回的内容和 collect 一样。"""
    run = cases()[seed][FULL][0]
    play, shop, goods = network(run), store(run, raw=True), stock(run)
    rng, some = np.random.default_rng((seed, skip)), []
    for g, (root, log) in enumerate(zip(*saved(seed))):
        if g >= skip and len(some) < each:
            some += [(root, g, log, *d) for d in decisions(root, log, rng, BLIND)]
    top = []  # 每个局面最想做的 TOP 个：(动作, 概率)
    for i in range(0, len(some), 512):
        p, act = decide(pack(encode([o for *_, o, _ in some[i : i + 512]])), play).joint().exp().topk(TOP, 1)
        kind, sub = what(act)
        top += [[(("play", "discard")[k], PICKS[s], x) if k < 2 else ("use", 0, 0.0) for k, s, x in zip(*row)] for row in zip(kind.tolist(), sub.tolist(), p.tolist())]
    out = []
    for (root, g, log, phase, i, obs, _), best in zip(some, top):
        ways = [((k, mask), x) for k, mask, x in best if x > 1e-6]
        if len(ways) > 1:
            out.append({"root": root, "game": g, "prefix": log[:i], "phase": phase, "ante": obs["ante"], "ways": [a for a, _ in ways], "p": [x for _, x in ways], "mine": 0, "took": log[i], "slot": obs["next_blind"]})
    return out, (play, shop, goods)


def walk(nets, crew, some, repeats, shift=9_000_000):
    """每个局面的每个选项各走 repeats 遍，返回每个局面一张 选项 × 次数 的表，内容是最后打过几个盲注。"""
    jobs = [(i, w, r) for i, c in enumerate(some) for w in range(len(c["ways"])) for r in range(repeats)]
    out = [np.zeros((len(c["ways"]), repeats), np.int8) for c in some]
    for at in range(0, len(jobs), BLOCK):
        part = jobs[at : at + BLOCK]
        starts = [((some[i]["root"],), some[i]["prefix"], dev_branch(shift + some[i]["game"] * 1000 + r), some[i]["ways"][w]) for i, w, r in part]
        for (i, w, r), s in zip(part, contest(*nets, crew, range(len(part)), starts)["stage"]):
            out[i][w, r] = s
        print(f"  {min(at + BLOCK, len(jobs)):,} / {len(jobs):,} 局", flush=True)
    return out


def edges(c, x):
    """一个局面里：用一半次数挑出最好的一项，用另一半次数量它比策略选的那项多几个底注；两半对调再平均。挑和量分开，才不会把运气当成本事。"""
    by = x // 3
    odd, even = by[:, 1::2].mean(1), by[:, ::2].mean(1)
    return ((even[odd.argmax()] - even[c["mine"]]) + (odd[even.argmax()] - odd[c["mine"]])) / 2


def luck(x):
    """同一个局面里，每个选项的平均成绩有多少方差是重复次数不够带来的。各选项共用种子，每次重复先减掉那一次的平均；
    减掉以后方差只剩 (n-1)/n，要补回来（n 是选项数），不然噪声会少算四分之一左右。"""
    by = (x // 3).astype(float)
    return (by - by.mean(0)).var(1, ddof=1).mean() * len(by) / (len(by) - 1) / by.shape[1]


def true_spread(x):
    """选项之间真值的方差：看到的方差减去运气带来的。"""
    return (x // 3).mean(1).var(ddof=1) - luck(x)


def tell(data):
    rows = []
    for phase, name in (PHASES | BLIND).items():
        some = [(c, x) for c, x in data if c["phase"] == phase]
        roots = np.array([c["root"] for c, _ in some])
        for label, on in {"": lambda c: True, "，第 1 到 3 底注": lambda c: c["ante"] <= 3, "，第 4 底注以后": lambda c: c["ante"] > 3}.items():
            at = [i for i, (c, _) in enumerate(some) if on(c)]
            if len(at) < 30:
                continue
            m, e = spread(np.array([edges(*some[i]) for i in at], float), roots[at])
            s = np.mean([true_spread(some[i][1]) for i in at])
            rows.append([name + label, f"{len(at):,}", f"{np.mean([len(some[i][0]['ways']) for i in at]):.1f}", f"{np.sqrt(max(s, 0)):.2f}", f"{m:+.3f} ±{e:.3f}"])
    return table(["决定", "几个局面", "几个选项", "选项之间真值差多大（标准差，底注）", "按重复实验挑，比它自己选多过几个底注"], rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["walk", "tell"])
    p.add_argument("--seed", type=int, default=92)
    p.add_argument("--each", type=int, default=200)
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--skip", type=int, default=0, help="从第几局开始取，用来再加一批")
    p.add_argument("--side", choices=["shop", "play"], default="shop", help="考商店里的决定，还是盲注里的")
    a = p.parse_args()
    if a.what == "walk":
        some, (play, shop, goods) = (moves if a.side == "play" else collect)(a.seed, a.each, a.skip)
        print(f"{len(some):,} 个局面，{sum(len(c['ways']) for c in some):,} 个选项；和存下的动作一致的有 {np.mean([c['ways'][c['mine']] == c['took'] for c in some]):.1%}", flush=True)
        crew = Crew(goods, 8)
        x = walk((play, shop), crew, some, a.repeats)
        crew.close()
        (OUT / f"{FILE[a.side]}-{a.seed}-{a.skip}.pkl").write_bytes(pickle.dumps(list(zip(some, x))))
    data = [d for name in FILE.values() for f in sorted(OUT.glob(f"{name}-{a.seed}-*.pkl")) for d in pickle.loads(f.read_bytes())]
    print("\n".join(tell(data)))


if __name__ == "__main__":
    main()
