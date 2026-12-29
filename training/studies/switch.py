"""条件到了再换流派，值不值：从真实牌局的半路接着打，同一个局面换几种流派各打到底。

    python -m training.studies.switch walk 101 102 103   # 每次训练 512 个局面 × 6 种流派 × 4 次，一次训练约 10 分钟
    python -m training.studies.switch ouija 101 102 103  # 幻灵包里见到占卜（手牌全变成同一种点数）：不拿；拿了照自己的打；拿了改走四条流
    python -m training.studies.switch tell               # 只读存好的结果

confirm_plans 比的是“每局从头就指定一种打法”，有两处不合理：开局时所有牌组都一样，没有条件可看；指定的只是改什么牌，升哪种牌型仍由网络自己定，
数过以后发现指定改花色的局升的还是顺子。这里换个问法：走到第 2 到第 6 底注的第一家店时，看那时的家底，换一种流派值不值。

- 一个流派同时管两件事：牌组往哪边改（plans.PLANS）、升哪种牌型（自己的星球牌见到就拿，对手的不拿）。只管一件的也各打一遍，好看出两件事是不是要配着做才有用。
- 局面一半取自照常打的牌局，每个底注一样多；另一半专挑条件已经好的：改花色的局里最多的花色占 35% 以上，改点数的局里最多的点数有 6 张以上。
- 同一个局面的各种流派用同一批种子重抽没看到的牌，差出来的才是流派的功劳。区间按开局种子聚类。
- 网络没有练过“同花流”“四条流”，所以量到的好处是下限。
"""

import argparse
import gzip
import pickle
from collections import Counter

import numpy as np
import torch
from balatro_rl import SUITS, Env

from ..crew import Crew, drive
from ..encoding import H
from ..plans import NAMES, whole
from ..replay import goods, network, store
from ..runner import Stock
from ..shopnet import FRESH, KINDS, NEW_KINDS, visit
from ..splits import CONFIRM7, dev_branch
from ..tarot import decide
from ..text import table
from .branches import spread
from .confirm_plans import OLD, RUNS, cases, path
from .headstart import MIDDLE, OUT
from .journey import main_hand

FREE, SUIT, RANK, _ = NAMES
OWN = "照它自己的"
WAYS = {  # 名目 → (指定哪种打法, 不给拿的星球牌, 见到就拿哪些牌型的星球牌)
    OWN: (0, "", ()),
    "只改花色": (1, "", ()),
    "只升同花": (0, "c_saturn", ("Flush",)),
    "同花流": (1, "c_saturn", ("Flush",)),
    "顺子流": (0, "c_jupiter", ("Straight",)),
    "四条流": (2, "c_saturn,c_jupiter", ("Four of a Kind", "Five of a Kind")),
}
ANTES, REPEATS, SHIFT = range(2, 7), 4, 12_000_000
SOURCES = ((FREE, 256, lambda a: True), (SUIT, 128, lambda a: a["suit"] >= 0.35), (RANK, 128, lambda a: a["rank"] >= 6))
SELL = FRESH + 1 + NEW_KINDS["sell"]


def home(obs):
    """这时候的家底：等级、牌组、钱。"""
    deck = whole(obs)
    plain, marks = [c for c in deck if c[2] != "m_stone"], Counter(x for c in deck for x in c[2:5] if x)
    suits = sorted((sum(c[0] == s or c[2] == "m_wild" for c in plain) for s in SUITS), reverse=True)
    ranks = sorted(Counter(c[1] for c in plain).values(), reverse=True)
    return {"ante": obs["ante"], "size": len(deck), "suit": suits[0] / len(deck), "suits": (suits[0] + suits[1]) / len(deck), "rank": ranks[0], "ranks": ranks[0] + ranks[1],
            "middle": sum(c[1] in MIDDLE for c in plain) / len(deck), "cash": obs["dollars"], "hands": obs["round_hands"], "discards": obs["round_discards"], "room": obs["hand_size"],
            "main": main_hand(obs), "levels": dict(obs["levels"]), **{m: marks[m] for m in ("m_glass", "m_steel", "Blue", "Red", "polychrome")}}  # fmt: skip


def spots(root, log):
    """这一局每个底注的第一家店：(第几步, 家底)。"""
    env, seen = Env(root), set()
    for i, action in enumerate(log):
        obs = env.observe()
        if obs["phase"] == "shop" and obs["ante"] in ANTES and obs["ante"] not in seen:
            seen.add(obs["ante"])
            yield i, home(obs)
        env.step(action)


GHOST = "c_ouija"
TURNS = (("照它自己的", OWN), ("拿占卜，照它自己的打", OWN), ("拿占卜，走四条流", "四条流"), ("不拿，走四条流", "四条流"))  # 最后一列是接着走哪种流派


def turning(seed, most):
    """幻灵包里有占卜的时刻：[(开局种子, 走过的动作, 家底, 几种走法)]。一局只取第一处。照常打和改点数的牌局各一半。"""
    roots, rng, out = CONFIRM7[seed % 4 * 2 * 2048 :][:2048], np.random.default_rng(seed), []
    for way in (FREE, RANK):
        logs, n = pickle.loads(gzip.decompress(path(seed, f"{OLD}·{way}", "-logs.pkl.gz").read_bytes())), 0
        for g in rng.permutation(len(logs)):
            env = Env(roots[g])
            for i, action in enumerate(logs[g]):
                obs = env.observe() if action[0] in ("pick", "skip_pack") else None
                if obs and obs["phase"] == "spectral_pack" and GHOST in obs["pack"]:
                    take = ("pick", obs["pack"].index(GHOST), None)
                    if take in env.legal_actions():
                        out.append((roots[g], logs[g][:i], home(obs) | {"from": way, "took": obs["pack"][action[1]] if action[0] == "pick" else ""}, (action, take, take, action)))
                        n += 1
                    break
                env.step(action)
            if n == most // 2:
                break
    return out


def pick(seed):
    """挑局面：[(开局种子, 走过的动作, 家底)]。一局只取一处。"""
    roots, rng, out = CONFIRM7[seed % 4 * 2 * 2048 :][:2048], np.random.default_rng(seed), []
    for way, n, ok in SOURCES:
        logs, left, used = pickle.loads(gzip.decompress(path(seed, f"{OLD}·{way}", "-logs.pkl.gz").read_bytes())), dict.fromkeys(ANTES, -(-n // len(ANTES))), 0
        for g in rng.permutation(len(logs)):
            if used == n:
                break
            fits = [(i, a) for i, a in spots(roots[g], logs[g]) if ok(a) and left[a["ante"]]]
            if fits:
                i, about = fits[rng.integers(len(fits))]
                left[about["ante"]] -= 1
                used += 1
                out.append((roots[g], logs[g][:i], about | {"from": way}))
    return out


@torch.no_grad()
def foresee(play, shop, stock, some):
    """价值头觉得按每种打法各能过几个底注：局面 × 4。"""
    envs = []
    for root, prefix, _ in some:
        env = Env(root)
        for action in prefix:
            env.step(action)
        envs.append(env)
    out = []
    for plan in range(len(NAMES)):
        obs = [e.observe() | ({"plan": plan} if plan else {}) for e in envs]
        out.append(torch.cat([shop(visit(play, obs[i : i + 256], envs[i : i + 256], stock)[1]).view.chance[:, :8].sum(1) for i in range(0, len(obs), 256)]))
    return torch.stack(out, 1).cpu().numpy()


def favour(x, act, ids, ways):
    """这一局的流派想升的牌型，星球牌见到就拿，靠后的优先。ways 是每局第几种流派。"""
    mine = ways[torch.as_tensor(ids, device=act.device)]
    for w, (_, _, hands) in enumerate(WAYS.values()):
        for hand in hands:
            here = x.valid & (x.item[..., len(KINDS) + H[hand]] > 0) & (x.item[..., SELL] == 0) & (x.item[..., KINDS["pick"]] + x.item[..., KINDS["buy_and_use"]] > 0)
            act = torch.where(here.any(1) & (mine == w), here.long().argmax(1), act)
    return act


@torch.no_grad()
def run(seed, states=None, repeats=REPEATS):
    name = cases(seed)[f"{OLD}·{FREE}"][0]
    play, shop, stock, some = network(name), store(name, raw=True), goods(name), pick(seed)[:states]
    jobs = [(i, w, r) for i in range(len(some)) for w in range(len(WAYS)) for r in range(repeats)]
    kinds = [(plan, Stock(stock, ban)) for plan, ban, _ in WAYS.values()]
    starts = [((some[i][0], None, 1.0, *kinds[w]), some[i][1], dev_branch(SHIFT + (seed % 4) * 1_000_000 + i * repeats + r), None) for i, w, r in jobs]
    crew, ways = Crew(stock, 8, 8), torch.tensor([w for _, w, _ in jobs], device=next(play.parameters()).device)
    crew.start(starts)
    drive(play, shop, crew, lambda x, ids: favour(x, shop(x).logp.argmax(1), ids, ways), lambda x, _: decide(x, play).greedy())
    done = crew.results()
    crew.close()
    shape = len(some), len(WAYS), repeats
    hands = {way: Counter() for way in WAYS}
    for j, (_, w, _) in enumerate(jobs):
        hands[list(WAYS)[w]].update(done[j]["hands"])
    return {"root": np.array([r for r, *_ in some]), "about": [a for *_, a in some], "stage": np.array([done[j]["stage"] for j in range(len(jobs))]).reshape(shape),
            "built": np.array([done[j]["built"] for j in range(len(jobs))]).reshape(shape), "hands": hands, "value": foresee(play, shop, stock, some)}  # fmt: skip


@torch.no_grad()
def turn(seed, most=256, repeats=REPEATS):
    name = cases(seed)[f"{OLD}·{FREE}"][0]
    play, shop, stock, some, order = network(name), store(name, raw=True), goods(name), turning(seed, most), list(WAYS)
    jobs = [(i, w, r) for i in range(len(some)) for w in range(len(TURNS)) for r in range(repeats)]
    kinds = [(WAYS[way][0], Stock(stock, WAYS[way][1])) for _, way in TURNS]
    starts = [((some[i][0], None, 1.0, *kinds[w]), some[i][1], dev_branch(SHIFT + 4_000_000 + (seed % 4) * 1_000_000 + i * repeats + r), some[i][3][w]) for i, w, r in jobs]
    crew, ways = Crew(stock, 8, 8), torch.tensor([order.index(TURNS[w][1]) for _, w, _ in jobs], device=next(play.parameters()).device)
    crew.start(starts)
    drive(play, shop, crew, lambda x, ids: favour(x, shop(x).logp.argmax(1), ids, ways), lambda x, _: decide(x, play).greedy())
    done = crew.results()
    crew.close()
    hands = {way: Counter() for way, _ in TURNS}
    for j, (_, w, _) in enumerate(jobs):
        hands[TURNS[w][0]].update(done[j]["hands"])
    return {"root": np.array([r for r, *_ in some]), "about": [a for _, _, a, _ in some], "stage": np.array([done[j]["stage"] for j in range(len(jobs))]).reshape(len(some), len(TURNS), repeats), "hands": hands}


def gather(seeds=RUNS, what="switch"):
    return [pickle.loads((OUT / f"{what}-{s}.pkl").read_bytes()) for s in seeds]


def groups(about):
    get = lambda k: np.array([a[k] for a in about])
    level = lambda h: np.array([a["levels"][h] for a in about])
    natural, lead, suit, rank = get("from") == FREE, level("Straight") - level("Flush"), get("suit"), get("rank")
    return {
        "照常打的局面，全部": natural, "照常打，同花领先": natural & (lead < 0), "照常打，等级一样": natural & (lead == 0), "照常打，顺子领先 1 到 3 级": natural & (lead > 0) & (lead <= 3), "照常打，顺子领先 4 级以上": natural & (lead > 3),
        "最多的花色占 35% 以上": suit >= 0.35, "35% 以上，同花没有落后": (suit >= 0.35) & (lead <= 0), "35% 以上，顺子领先 1 到 3 级": (suit >= 0.35) & (lead > 0) & (lead <= 3), "35% 以上，顺子领先 4 级以上": (suit >= 0.35) & (lead > 3),
        "最多的花色占 45% 以上": suit >= 0.45, "45% 以上，顺子领先不到 4 级": (suit >= 0.45) & (lead < 4),
        "最多的点数有 6 张以上": rank >= 6, "最多的点数有 8 张以上": rank >= 8, "6 张以上，四条 2 级以上": (rank >= 6) & (level("Four of a Kind") >= 2),
    }  # fmt: skip


def tell(found, by=lambda s: s // 3, sign="{:+.2f} ±{:.2f}"):
    """每类局面一行：照它自己的能过几个底注，换成别的流派多过几个。"""
    about, roots = [a for x in found for a in x["about"]], np.concatenate([x["root"] for x in found])
    far = by(np.concatenate([x["stage"] for x in found])).mean(2)
    rows = []
    for name, on in groups(about).items():
        if on.sum() > 30:
            rows.append([name, f"{on.sum():,}", f"{far[on, 0].mean():.2f}", *(sign.format(*spread(far[on, w] - far[on, 0], roots[on])) for w in range(1, len(WAYS)))])
    return table(["局面", "几个", OWN, *list(WAYS)[1:]], rows)


def tell_ghost(found):
    """占卜：拿和不拿、接着走哪种流派，各比它自己的走法多过几个底注。"""
    about, roots = [a for x in found for a in x["about"]], np.concatenate([x["root"] for x in found])
    far, ante = np.concatenate([x["stage"] for x in found]) // 3, np.array([a["ante"] for a in about])
    level, same = np.array([a["levels"]["Four of a Kind"] for a in about]), np.array([a["rank"] for a in about])
    gain, rows = far - far[:, :1], []
    say = lambda x, on: "{:+.2f} ±{:.2f}".format(*spread(x.mean(1)[on], roots[on]))
    for name, on in {"全部": ante >= 0, "第 3 底注以前": ante <= 3, "第 4、5 底注": (ante > 3) & (ante < 6), "第 6 底注以后": ante > 5, "四条 2 级以上": level > 1, "同一点数已有 6 张": same > 5}.items():
        rows.append([name, f"{on.sum():,}", f"{far[on, 0].mean():.2f}", *(say(gain[:, w], on) for w in range(1, len(TURNS))), say(far[:, 2] - far[:, 3], on)])
    return table(["占卜，什么时候见到", "几个", *(name for name, _ in TURNS), "走四条流时，拿比不拿"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["walk", "ouija", "tell"])
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--states", type=int, help="只打前几个局面，试跑用")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    if args.what != "tell":
        for seed in args.seeds:
            x = run(seed, args.states, args.repeats) if args.what == "walk" else turn(seed, args.states or 256, args.repeats)
            if not args.states:
                (OUT / f"{'switch' if args.what == 'walk' else 'ouija'}-{seed}.pkl").write_bytes(pickle.dumps(x))
            print(f"训练 {seed}：{len(x['about'])} 个局面，" + "；".join(f"{w} {(x['stage'][:, i] // 3).mean():.2f}" for i, w in enumerate(x["hands"])), flush=True)
            for w, n in x["hands"].items():
                print(f"  {w}：顺子 {n['Straight'] / sum(n.values()):.0%}，同花 {n['Flush'] / sum(n.values()):.0%}，四条 {n['Four of a Kind'] / sum(n.values()):.0%}", flush=True)
        return
    print("\n".join(tell(gather())))
    print("\n" + "\n".join(tell_ghost(gather(what="ouija"))))


if __name__ == "__main__":
    main()
