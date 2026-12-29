"""打法条件、改造奖励和 Transformer 的确认实验：每次训练打自己的 2,048 个没用过的开局，所有比较都在同一批开局上成对进行。

    python -m training.studies.confirm_plans 101 102 103   # 打完存下动作记录，再逐步重放拆开。打过的跳过，所以可以分几次打
    python -m training.studies.confirm_plans 103 --net old   # 只打现在的网络；start 是只打上一阶段的，new 是只打 Transformer
    python -m training.studies.confirm_plans               # 只读存好的结果，打印汇总

以下约定写在正式训练结束之前。三次独立训练各从上一阶段的一个最终策略（91–93）出发，每次训练有两个版本：现在的网络（--tag plans）、接上 Transformer（--tag former），
开局、奖励、训练长短完全一样。训练时每局指定一种打法：照常打、改花色、改点数、删牌；指定了改造打法的局头三分之一的更新按牌组改到几成额外给分，练到一半时撤完，后一半的更新只看过了几个底注。
评估时没有任何额外的分。区间按三次训练配对、用 t 分布算；各次训练的开局互不重复，所以也包含了牌局的运气。

- 持续改造划不划算：同一个网络、同样的开局，指定改花色、改点数、删牌，各比照常打平均多过几个底注。
- Transformer 有没有用：同样的训练编号、同样的开局、同样的打法，接了 Transformer 的减现在的网络。
- 不许跳盲：第一对训练练到一半时看到，接了 Transformer 的那边到处乱跳盲（每局 1.4 次），现在的网络只挑几种标签跳（0.4 次）。跳盲多半是亏的，所以两边都另打一遍不许跳盲的，
  把这个习惯和网络本身的好坏分开。
- 优惠券值多少：第一次训练练完，中途测试的成绩涨了很多。同一个策略再打一遍不许跳盲、也不许买券的，看涨的有多少来自优惠券（卖星球牌也一起关掉了）。它是带着券练出来的，所以这个差值会偏大。
  这两条都是在打任何一个确认开局之前加的。
- 比上一阶段好多少：照常打的减起点的。这里面有新动作（优惠券、跳盲、卖星球牌、推断暗牌、放宽张数）、多练了 66 次更新、见过改好的牌组这几样，分不开。
- 练到后来还改不改：走到每个底注时，指定改造的牌组比照常打的多改了多少。
"""

import argparse
import gzip
import multiprocessing
import pickle
from collections import Counter

import numpy as np
import torch
from balatro_rl import HANDS, SUITS, Env

from ..ante_two import DATA
from ..crew import Crew, drive
from ..encoding import SLOTS
from ..plans import NAMES
from ..replay import goods, item_of, network, store
from ..runner import HANDY, PLANET_HAND
from ..splits import CONFIRM7
from ..tarot import decide
from ..text import table
from .confirm import interval
from .confirm_full import cleared
from .journey import ANTES, main_hand, whole_deck
from .study import BOSS

OUT, GAMES = DATA / "confirm7", len(CONFIRM7) // 8  # 每次训练分到四分之一，先用前一半，后一半留着以后确认
START, OLD, NEW, STAY, BARE = "上一阶段", "现在的网络", "Transformer", "照常打，不许跳盲", "照常打，不许跳盲和买券"
RUNS = {101: "T8-T881-s91-deck", 102: "T8-T882-s92-deck", 103: "T8-T883-s93-deck"}


def cases(seed):
    """{名目: (运行名, 指定哪种打法, 商店最多开放到第几档)}。5 是全部，4 不许跳盲，3 也不许买优惠券，见 runner.SKIPS、VOUCHERS。"""
    short = "T8-T8" + str(seed - 10)
    out = {START: (RUNS[seed], 0, 5)}
    for net, tag in ((OLD, "plans"), (NEW, "former")):
        out |= {f"{net}·{way}": (f"{short}-s{seed}-{tag}", k, 5) for k, way in enumerate(NAMES)}
        out[f"{net}·{STAY}"] = f"{short}-s{seed}-{tag}", 0, 4
    out[f"{OLD}·{BARE}"] = f"{short}-s{seed}-plans", 0, 3
    return out


@torch.no_grad()
def play_out(run, plan, roots, workers=6, most=HANDY, decks=None, rules=(lambda x, act, ids: act, lambda x, kind: kind), block=12288, nets=None):
    """返回每局的动作记录、打过的盲注数、牌组最后按指定打法改到几成。plan、most 可以每局给一个，most 是商店最多开放到第几档，不写就和训练时一样；decks 给了的话，每局开局送一副改过的牌组；
    rules 是两个函数，(网络输入, 选了第几格, 局号) 和 (网络输入, 出弃用哪一种)，可以改掉商店里、战斗中的选择；nets 给了的话，用这两个网络代替 run 自己的，见 vote。同一个策略的各种打法尽量一次打完：每一步的开销大半是固定的，一起打的局越多越省时间。"""
    (play, shop), stock, (buy, use) = nets or (network(run), store(run, raw=True)), goods(run), rules
    each = lambda x: x if isinstance(x, list) else [x] * len(roots)
    starts = [(r, decks and {"deck": decks[i]}, 1.0, p, stock if m >= stock else m) for i, (r, p, m) in enumerate(zip(roots, each(plan), each(most)))]
    crew, logs, stage, made = Crew(stock, 8, workers), [], [], []

    def fight(x, _):
        kind, pick = decide(x, play).greedy()
        return use(x, kind), pick

    for i in range(0, len(roots), block):
        some = starts[i : i + block]
        crew.start(some)
        drive(play, shop, crew, lambda x, ids: buy(x, shop(x).logp.argmax(1), ids), fight)
        done, moves = crew.results(), crew.logs()
        logs += [moves[j] for j in range(len(some))]
        stage += [done[j]["stage"] for j in range(len(some))]
        made += [done[j]["built"] for j in range(len(some))]
    crew.close()
    return logs, np.array(stage), np.array(made)


# ---------------------------------------------------------------- 逐步重放，拆成表

RECOLOR = {"c_star": "Diamonds", "c_moon": "Clubs", "c_sun": "Hearts", "c_world": "Spades"}
MARKS = ("m_glass", "m_steel", "Blue", "Red", "Gold", "Purple", "foil", "holo", "polychrome")
HOME = ("game", "ante", "size", "suit", "suits", "rank", "ranks", "top", "main", "cash", "hands", "discards", "room", *MARKS, *HANDS)  # 每局第一次来到每个底注时的家底
FIGHT = ("game", "ante", "slot", "boss", "won", "plays", "discards", "thrown", "target", "total", "best", "kind", "dark", *(f"打{h}" for h in HANDS))  # 每个打过的盲注


def fits(key, obs):
    """这张改花色的牌，对不对得上牌组里最多的那种花色。"""
    if key not in RECOLOR:
        return False
    n = {s: sum(c[0] == s or c[2] == "m_wild" for c in whole_deck(obs) if c[2] != "m_stone") for s in SUITS}
    return n[RECOLOR[key]] == max(n.values())


def dissect(job):
    """一局 → (每个底注的家底, 每个盲注怎么打, 各种动作几次)。动作的键是 (底注, 动作, 是什么)。"""
    game, root, log = job
    env, homes, fights, did, seen, row, last, shelf = Env(root), [], [], Counter(), set(), None, "", []
    for action in log:
        obs, kind = env.observe(), action[0]
        a = max(obs["ante"], 0)
        if last == "open_pack":  # 刚拆开的包里有什么
            did.update((a, "offer", x) for x in obs["pack"] if isinstance(x, str))
            did.update((a, "fit", "seen") for x in obs["pack"] if fits(x, obs))
        if obs["phase"] == "shop":  # 货架上新摆出来的
            did.update((a, "shelf", "seen") for x, _ in obs["shop"] if x not in shelf and fits(x, obs))
            shelf = [] if kind == "leave_shop" else [x for x, _ in obs["shop"]]
        last = kind
        if kind in ("play_blind", "skip_blind"):
            if obs["next_blind"] == "Small" and a not in seen and a > 0:
                seen.add(a)
                cards = whole_deck(obs)
                plain = [c for c in cards if c[2] != "m_stone"]
                suits = sorted((sum(c[0] == s or c[2] == "m_wild" for c in plain) for s in SUITS), reverse=True)
                ranks = sorted((sum(c[1] == r for c in plain) for r in range(2, 15)), reverse=True)
                marks = Counter(x for c in cards for x in c[2:5] if x)
                homes.append([game, a, len(cards), suits[0] / len(cards), (suits[0] + suits[1]) / len(cards), ranks[0], ranks[0] + ranks[1], max(obs["levels"].values()), HANDS.index(main_hand(obs)),
                              obs["dollars"], obs["round_hands"], obs["round_discards"], obs["hand_size"], *(marks[m] for m in MARKS), *(obs["levels"][h] for h in HANDS)])  # fmt: skip
            if kind == "skip_blind":
                did[a, "skip", obs["next_blind"], obs["skip_tags"][("Small", "Big").index(obs["next_blind"])]] += 1
            else:
                slot = SLOTS[obs["next_blind"]]
                row = dict.fromkeys(FIGHT, 0) | {"game": game, "ante": a, "slot": slot, "boss": list(BOSS).index(obs["blinds"][2]) if slot == 2 else -1, "kind": -1}
                fights.append(row)
        elif kind in ("play", "discard"):
            row["plays" if kind == "play" else "discards"] += 1
            row["thrown"] += action[1].bit_count() * (kind == "discard")
            row["dark"] |= None in obs["hand"]
        else:
            item = item_of(obs, action)
            if kind == "open_pack":
                did[a, "pack", item.split("_")[1]] += 1
            elif kind == "buy_voucher":
                did[a, "voucher", obs["shop_vouchers"][action[1]][0]] += 1
            elif kind in ("buy_card", "buy_and_use"):
                did[a, "planet" if item in PLANET_HAND else "tarot", item] += 1
                did[a, "shelf", "took"] += fits(item, obs)
            if kind == "pick" and fits(item, obs):
                did[a, "fit", "took"] += 1
            if kind in ("use", "buy_and_use", "pick") and isinstance(item, str):  # 标准包里挑的是一张牌，不算
                did[a, "used", item] += 1
            elif kind == "sell":
                did[a, "sold", item] += 1
            elif kind == "reroll":
                did[a, "reroll", ""] += 1
            elif kind == "pick":
                did[a, "added", ""] += 1
            elif kind == "leave_shop":
                did[a, "leave", ""] += 1
                did[a, "money", ""] += obs["dollars"]
                if obs["next_blind"] == "Boss":
                    did[a, "before_boss", "shops"] += 1
                    did[a, "before_boss", "money"] += obs["dollars"]
        for e in env.step(action)[2]:
            if e[0] == "blind_started":
                row["target"] = e[2]
            elif e[0] == "hand_scored":
                row["total"] += e[4]
                row[f"打{e[1]}"] += 1
                if e[4] > row["best"]:
                    row["best"], row["kind"] = e[4], HANDS.index(e[1])
            elif e[0] in ("blind_defeated", "won"):
                row["won"] = 1
    return homes, [[r[c] for c in FIGHT] for r in fights], did


def take_apart(roots, logs, workers=8):
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        parts = pool.map(dissect, [(i, r, log) for i, (r, log) in enumerate(zip(roots, logs))], chunksize=32)
    did = Counter()
    for *_, d in parts:
        did.update(d)
    return {"homes": np.array([x for h, *_ in parts for x in h], np.float32), "fights": np.array([x for _, f, _ in parts for x in f], np.float32), "did": did}


def path(seed, name, tail=".npz"):
    return OUT / f"{seed}-{name}{tail}"


def load(seed, name):
    return np.load(path(seed, name))["stage"]


def gather(name, minus=None, seeds=RUNS):
    """每次训练一行：过各底注的比例，最后一列是平均过几个。给了 minus 就是两者之差。"""
    x = np.array([cleared(load(s, name)) for s in seeds])
    return x if minus is None else x - np.array([cleared(load(s, minus)) for s in seeds])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--net", choices=["start", "old", "new"], help="只打一部分：start 是上一阶段，old 是现在的网络，new 是 Transformer")
    parser.add_argument("--again", action="store_true", help="不重打，只把存好的动作记录重新拆一遍。拆法改过以后用")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.again:
        for seed in args.seeds or RUNS:
            for name in cases(seed):
                if path(seed, name).exists():
                    path(seed, name, ".pkl").write_bytes(pickle.dumps(take_apart(CONFIRM7[seed % 4 * 2 * GAMES :][:GAMES], pickle.loads(gzip.decompress(path(seed, name, "-logs.pkl.gz").read_bytes())))))
        return
    for seed in args.seeds:
        roots = CONFIRM7[seed % 4 * 2 * GAMES :][:GAMES]
        todo = {}  # 同一个策略的几种打法一起打
        for name, (run, plan, most) in cases(seed).items():
            if not path(seed, name).exists() and name.startswith({"start": START, "old": OLD, "new": NEW}.get(args.net, "")):
                todo.setdefault(run, []).append((name, plan, most))
        done = {}
        for run, some in todo.items():
            whole = play_out(run, [p for _, p, _ in some for _ in roots], [*roots] * len(some), most=[m for *_, m in some for _ in roots])
            done |= {name: [x[i * GAMES : (i + 1) * GAMES] for x in whole] for i, (name, *_) in enumerate(some)}
        for name, (logs, stage, made) in done.items():
            path(seed, name, "-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))
            path(seed, name, ".pkl").write_bytes(pickle.dumps(take_apart(roots, logs)))
            np.savez_compressed(path(seed, name), root=np.array(roots), stage=stage, built=made)
            print(f"训练 {seed} {name}：" + " ".join(f"{p:.1%}" for p in cleared(stage)[:-1]) + f"，平均过 {cleared(stage)[-1]:.2f} 个底注，牌组改到 {made.mean():.1%}", flush=True)
    if args.seeds:
        return
    show = lambda x, sign="": [*("{:{s}.1%} [{:{s}.1%}, {:{s}.1%}]".format(*interval(c), s=sign) for c in x.T[:-1]), "{:{s}.2f} [{:{s}.2f}, {:{s}.2f}]".format(*interval(x[:, -1]), s=sign)]
    names = list(cases(101))
    print("\n".join(table(["", *(f"过第 {a} 底注" for a in ANTES), "平均过几个"], [[n, *show(gather(n))] for n in names])))
    pairs = [(f"{net}·{way}", f"{net}·{NAMES[0]}") for net in (OLD, NEW) for way in NAMES[1:]]
    pairs += [(f"{NEW}·{way}", f"{OLD}·{way}") for way in (*NAMES, STAY)] + [(f"{net}·{STAY}", f"{net}·{NAMES[0]}") for net in (OLD, NEW)] + [(f"{OLD}·{STAY}", f"{OLD}·{BARE}")] + [(f"{net}·{NAMES[0]}", START) for net in (OLD, NEW)]
    print("\n".join(table(["谁减谁", *(f"过第 {a} 底注" for a in ANTES), "平均过几个"], [[f"{a} 减 {b}", *show(gather(a, b), "+")] for a, b in pairs])))


if __name__ == "__main__":
    main()
