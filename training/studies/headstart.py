"""改好几成的牌组值几个底注，接着改划不划算：开局就送一副改到几成的牌组，照常打一遍，指定接着改再打一遍。

    python -m training.studies.headstart 101 102 103   # 每格每次训练 384 局，三次训练约 10 分钟
    python -m training.studies.headstart --middle 101 102 103   # 点数往 6 到 10 集中的牌组，只看白送值多少，三次训练约 5 分钟
    python -m training.studies.headstart --drift       # 正常开局、照常打的牌局里，点数有没有自己往中间集中，约半分钟
    python -m training.studies.headstart               # 只读存好的结果

送的牌组只换花色、只换点数，或者只是随便删几张，别的都和新牌一样，也不送钱和等级。0 成就是原样开局，用 confirm_plans 打过的同一批开局。两个问题分开看：

- 白送的值多少：照常打，送改过的牌组减原样开局。只有好处，没有代价。
- 接着改划不划算：同一副牌、同样的开局，指定接着改的减照常打的。代价（钱、卡包名额）和好处都在里面。改得越多越划算，说明难在开头那几张；一直不划算，说明以它现在的打法，好处抵不过代价。
"""

import argparse
import gzip
import json
import multiprocessing
import pickle
from collections import Counter

import numpy as np
from balatro_rl import SUITS, Env

from ..ante_two import DATA
from ..decks import PLAIN
from ..plans import NAMES, built, whole
from ..splits import CONFIRM7
from ..text import table
from .confirm import interval
from .confirm_plans import OLD, RUNS, cases, load, path, play_out

OUT, GAMES, SHARES = DATA / "confirm7", 384, (0.3, 0.6, 0.9)
ROOM = {1: 26, 2: 13, 3: 20}  # 改满十成要动几张牌，见 plans.FULL
MIDDLE, EXTRA = range(6, 11), (1, 2, 3)  # 点数往中间集中：6 到 10 每个点数多几张


def given(rng, way, share):
    """改到 share 成的牌组。花色、点数、动哪几张都随机挑。way 是 plans.PLANS 的下标。"""
    deck, n = list(PLAIN), round(ROOM[way] * share)
    if way == 3:
        gone = set(rng.permutation(52)[:n].tolist())
        return [c for i, c in enumerate(deck) if i not in gone]
    suit, rank = SUITS[rng.integers(4)], int(rng.integers(2, 15))
    for i in rng.permutation([i for i, c in enumerate(deck) if (c[0] != suit if way == 1 else c[1] != rank)])[:n]:
        deck[i] = (suit, *deck[i][1:]) if way == 1 else (deck[i][0], rank, *deck[i][2:])
    return deck


def centred(rng, extra):
    """6 到 10 每个点数多 extra 张，从别的点数里随机挑来改，花色不动。"""
    deck = list(PLAIN)
    some = rng.permutation([i for i, c in enumerate(deck) if c[1] not in MIDDLE])[: len(MIDDLE) * extra]
    for i, rank in zip(some, [*MIDDLE] * extra):
        deck[i] = (deck[i][0], rank, *deck[i][2:])
    return deck


def middle(seed, games=GAMES):
    """点数往中间集中的牌组，开局就送，照常打：{每个点数多几张: 每局走到第几个盲注}。"""
    roots, name = CONFIRM7[seed % 4 * 2 * 2048 :][:games], cases(seed)[f"{OLD}·{NAMES[0]}"][0]
    decks = [centred(np.random.default_rng((r, 9)), n) for n in EXTRA for r in roots]
    _, stage, _ = play_out(name, [0] * len(decks), [*roots] * len(EXTRA), decks=decks)
    return {n: stage[i * games : (i + 1) * games] for i, n in enumerate(EXTRA)}


def gather_middle(seeds=RUNS):
    """{每个点数多几张: 每次训练比原样开局多过几个底注}。没打完就是空的。"""
    files = [OUT / f"middle-{s}.pkl" for s in seeds]
    if not all(f.exists() for f in files):
        return {}
    found = [pickle.loads(f.read_bytes()) for f in files]
    base = np.array([(load(s, f"{OLD}·{NAMES[0]}")[: len(x[EXTRA[0]])] // 3).mean() for s, x in zip(seeds, found)])
    return {n: np.array([(x[n] // 3).mean() for x in found]) - base for n in EXTRA}


def moved(job):
    """重放一局：打完时 6 到 10 占几成，倒吊人删掉的、死神抄进来的牌里 6 到 10 各几张。"""
    (root, log), n = job, Counter()
    env, cards = Env(root), lambda: Counter((c[0], c[1]) for c in whole(env.observe()))
    for action in log[:-1]:
        o, key = env.observe(), None
        if action[0] == "use":
            key = o["consumables"][action[1]]
        elif action[0] == "pick" and o["phase"] == "tarot_pack":
            key = o["pack"][action[1]]
        key = key if isinstance(key, str) or key is None else key[0]
        before = cards() if key in ("c_hanged_man", "c_death") else None
        env.step(action)
        if before:
            now = cards()
            change = before - now if key == "c_hanged_man" else now - before
            n[key, "used"] += 1
            n[key, "cards"] += sum(change.values())
            n[key, "middle"] += sum(k for c, k in change.items() if c[1] in MIDDLE)
    now = cards()
    return sum(k for c, k in now.items() if c[1] in MIDDLE) / sum(now.values()), n


def drift(seeds=RUNS, games=512):
    """正常开局、照常打，点数有没有自己往中间集中。"""
    share, n = [], Counter()
    with multiprocessing.get_context("fork").Pool(12) as pool:
        for seed in seeds:
            logs = pickle.loads(gzip.decompress(path(seed, f"{OLD}·{NAMES[0]}", "-logs.pkl.gz").read_bytes()))
            got = pool.map(moved, list(zip(CONFIRM7[seed % 4 * 2 * 2048 :][:games], logs)), chunksize=16)
            share.append(float(np.mean([s for s, _ in got])))
            n = sum((x for _, x in got), n)
    return {"games": games * len(seeds), "share": share, **{k: {w: n[k, w] for w in ("used", "cards", "middle")} for k in ("c_hanged_man", "c_death")}}


def final(job):
    """重放一局，结束前牌组按 way 改到了几成。"""
    root, deck, log, way = job
    env = Env(root, {"deck": deck})
    for action in log[:-1]:
        env.step(action)
    return built(whole(env.observe()), way)


def run(seed, games=GAMES):
    """一次训练的全部格子：{(way, 几成, 指定不指定): (每局走到第几个盲注, 最后改到几成)}。"""
    roots, name, out = CONFIRM7[seed % 4 * 2 * 2048 :][:games], cases(seed)[f"{OLD}·{NAMES[0]}"][0], {}
    cells = [(way, share, on, given(np.random.default_rng((r, way)), way, share)) for way in ROOM for share in SHARES for on in (False, True) for r in roots]
    logs, stage, _ = play_out(name, [way * on for way, _, on, _ in cells], [*roots] * (len(cells) // games), decks=[deck for *_, deck in cells])  # 所有格子一起打，快得多
    with multiprocessing.get_context("fork").Pool(8) as pool:
        made = np.array(pool.map(final, [(roots[i % games], deck, log, way) for i, ((way, _, _, deck), log) in enumerate(zip(cells, logs))], chunksize=32))
    for i in range(0, len(cells), games):
        out[cells[i][:3]] = stage[i : i + games], made[i : i + games]
    return out


def gather(seeds=RUNS):
    """{(way, 几成, 指定不指定): (每次训练平均过几个底注, 每次训练最后改到几成)}，0 成的取 confirm_plans 的同一批开局。"""
    found = [pickle.loads((OUT / f"headstart-{s}.pkl").read_bytes()) for s in seeds]
    out = {k: (np.array([(x[k][0] // 3).mean() for x in found]), np.array([x[k][1].mean() for x in found])) for k in found[0]}
    n = len(next(iter(found[0].values()))[0])
    for way in ROOM:
        for plan in (False, True):
            stage = [load(s, f"{OLD}·{NAMES[way if plan else 0]}")[:n] for s in seeds]
            out[way, 0, plan] = np.array([(x // 3).mean() for x in stage]), None
    return out


def tell(got):
    say = lambda x: "{:+.2f}（{:+.2f} 到 {:+.2f}）".format(*interval(x)).replace("-", "−")
    rows = []
    for way in ROOM:
        for share in (0, *SHARES):
            plain, more = got[way, share, False], got[way, share, True]
            last = "" if share == 0 else f"{plain[1].mean():.0%} / {more[1].mean():.0%}"
            rows.append([f"{NAMES[way]}，开局已改 {share * 10:.0f} 成", f"{plain[0].mean():.2f}", "" if share == 0 else say(plain[0] - got[way, 0, False][0]), f"{more[0].mean():.2f}", say(more[0] - plain[0]), last])
    return table(["送的牌组", "照常打：平均过几个底注", "比原样开局多过几个", "接着改：平均过几个底注", "比照常打多过几个", "最后改到几成：照常打 / 接着改"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--games", type=int, default=GAMES)
    parser.add_argument("--middle", action="store_true")
    parser.add_argument("--drift", action="store_true")
    args = parser.parse_args()
    if args.drift:
        (OUT / "drift.json").write_text(json.dumps(drift()))
        print((OUT / "drift.json").read_text())
        return
    if args.middle:
        for seed in args.seeds:
            x = middle(seed, args.games)
            (OUT / f"middle-{seed}.pkl").write_bytes(pickle.dumps(x))
            print(f"训练 {seed}：" + "；".join(f"6 到 10 各 {4 + n} 张 {(v // 3).mean():.2f}" for n, v in x.items()), flush=True)
        return
    for seed in args.seeds:
        file = OUT / f"headstart-{seed}.pkl"
        if not file.exists():
            file.write_bytes(pickle.dumps(run(seed, args.games)))
        x = pickle.loads(file.read_bytes())
        print(f"训练 {seed}：" + "；".join(f"{NAMES[w]}{s * 10:.0f} 成{'，接着改' if p else ''} {(v[0] // 3).mean():.2f}（最后 {v[1].mean():.0%}）" for (w, s, p), v in x.items()), flush=True)
    if not args.seeds:
        print("\n".join(tell(gather())))


if __name__ == "__main__":
    main()
