"""解释塔罗牌策略的几个小实验，结果存进这次训练自己的目录（文件名里带局数），报告会用到。

    python -m training.studies.tarot_evidence T-J31-s41-main          # 约 15 分钟。--games、--states 调小就快，误差也大
    python -m training.studies.tarot_evidence T-J31-s41-main --next   # 再量一遍还没放进商店的东西

- 白送：开局多给一张塔罗牌，什么时候用、用在哪由策略自己定，看过第二底注的比例（P2）提高多少。
- 时机：随机抽一些“手里有塔罗牌能用”的出牌决策，同一个局面、同一批重抽的未来，分别照策略自己的选择、先留着不用、
  现在就用掉（用哪张、用在哪由价值头挑），各由策略自己打到底。三种走法都不看推演结果来挑，所以差值没有偏差。
- 下一步（--next）：白送一样还没放进商店的东西（标准包、幻灵包、优惠券给的），看先加哪一种最值得；
  再让策略（和不加塔罗牌的对照）不经训练直接往下打第三底注，看能走多远。
"""

import argparse
import json

import numpy as np
import torch
from balatro_rl import Env

from ..ante_two import DATA, snapshot
from ..encoding import TAROTS, encode
from ..evaluate import greedy
from ..evaluate import run as evaluate
from ..replay import network, policy, store
from ..runner import Game, entry_name, play_all
from ..splits import PROBE, dev_branch
from ..tarot import USELESS, look, options, search
from ..text import table
from .probe import GOODS, VOUCHERS, measure
from .tarot_study import NAME

GAMES, STATES, FUTURES, LATER = 2048, 800, 48, 1024  # 报告用的局数
GIFTS = [t for t in TAROTS if t not in USELESS]
NEXT = {name: start for name, start in {**GOODS, **VOUCHERS}.items() if name.startswith(("标准包", "幻灵：1", "幻灵：8", "优惠券")) or name == "多 6 元"}
OWN, WAIT, NOW = range(3)


def gifts_path(run, n=GAMES):
    return DATA / run / f"gifts-{n}.npz"


def next_path(run, n=LATER):
    return DATA / run / f"next-{n}.npz"


def farther_path(run, n=GAMES):
    return DATA / run / f"ante3-{n}.npz"


def timing_path(run, states=STATES, futures=FUTURES):
    return DATA / run / f"timing-{states}x{futures}.json"


def gifts(run, starts, n):
    """开局各送一样东西：(1 + 几样) × n 局有没有过第二底注，第一行什么都不送。"""
    roots, choose, shop = block(run, n), policy(run), store(run)
    return np.array([measure(roots, choose, start, shop=shop)[0][:, 1] for start in (None, *starts)])


def farther(run, n):
    """没练过第三底注，直接往下打：每局打过了几个盲注，0 到 9。加塔罗牌的和不加的打同一批开局。"""
    return {name: evaluate(block(run, n), policy(r), None, "ante3", store(r))["stage"] for name, r in (("tarot", run), ("plain", run.replace("T-", "J-", 1)))}


def block(run, n):
    """每次训练打自己的一批开局，互不重复，这样按训练次数算的区间也包含牌局的运气。"""
    return PROBE[snapshot(run)["config"]["seed"] % 4 * len(PROBE) // 4 :][:n]


@torch.no_grad()
def decisions(choose, shop, games, keep, seed=0):
    """把 games 打完，随机留下 keep 个手里有塔罗牌能用的出牌决策。返回 [(环境副本, 观察, 自己的选择)] 和平均每局有几次这样的决策。"""
    seen = []

    def watch(obs):
        picks, envs = choose(obs), {id(g.obs): g.env for g in games}
        can = look(encode(obs)).can_use.any(1).tolist()
        seen.extend((envs[id(o)].clone(), o, (k, s)) for o, c, k, s in zip(obs, can, *picks) if c)
        return picks

    for _ in play_all(games, watch, "ante2", shop):
        pass
    pick = np.random.default_rng(seed).permutation(len(seen))[:keep]
    return [seen[i] for i in pick], len(seen) / len(games)


@torch.no_grad()
def ways(net, seen):
    """每个局面的三种走法 (kind, sub)：自己的选择、不用塔罗牌、用掉价值头最看好的那张。"""
    raw = encode([o for _, o, _ in seen])
    x, tarot = look(raw), options(raw)
    plain = zip(*(v.tolist() for v in net(x._replace(can_use=torch.zeros_like(x.can_use))).greedy()))
    aim, gain = search(net, raw, tarot)
    best = torch.where(aim >= 0, gain, -1e9).argmax(1)
    now = zip((2 + best).tolist(), aim.gather(1, best[:, None])[:, 0].tolist())
    return [[own, a, b] for (*_, own), a, b in zip(seen, plain, now)]


def timing(net, shop, games, states, futures, chunk=100):
    """返回每个局面：在哪个盲注、还剩几次出牌、自己是不是选择用掉、三种走法各过了几成未来。"""
    choose, share = greedy(net), []  # 每批局面不要再调大：几个进程同时跑会把 8 GB 显存占满
    seen, often = decisions(choose, shop, games, states)
    menus = ways(net, seen)
    for at in range(0, len(seen), chunk):  # 分块只为省内存
        trials, won = [], []
        for i in range(at, min(at + chunk, len(seen))):
            for way in menus[i]:
                for f in range(futures):
                    trial = seen[i][0].clone()
                    trial.resample_hidden(dev_branch((1 << 22) + i * futures + f))
                    trials.append(Game(trial, None))
                    won.append(trials[-1].play("ante2", *way)[0] > 0)  # 这一步就打过了
        for i, before, _, _, cleared in play_all(trials, choose, "ante2", shop):
            won[i] |= cleared and entry_name(before) == "Boss2"
        share += np.array(won).reshape(-1, 3, futures).mean(2).tolist()
    return {"often": often, "place": [entry_name(o) for _, o, _ in seen], "hands": [o["hands_left"] for _, o, _ in seen], "use": [own[0] >= 2 for *_, own in seen], "won": share}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=GAMES, help="白送每种牌各打多少局")
    parser.add_argument("--states", type=int, default=STATES, help="抽多少个决策来推演")
    parser.add_argument("--futures", type=int, default=FUTURES, help="每种走法打多少种未来")
    parser.add_argument("--next", action="store_true", help="再量一遍还没放进商店的东西")
    args = parser.parse_args()
    show = lambda d: f"{100 * d.mean():+.1f} ±{196 * d.std() / len(d) ** 0.5:.1f}"

    path = timing_path(args.run, args.states, args.futures)
    if not path.exists():
        games = [Game(Env(r), None) for r in block(args.run, max(args.states // 2, 40))]
        path.write_text(json.dumps(timing(network(args.run), store(args.run), games, args.states, args.futures)))
    r = json.loads(path.read_text())
    won, use, place, hands = (np.array(r[k]) for k in ("won", "use", "place", "hands"))
    print(f"{args.run}：平均每局有 {r['often']:.1f} 次决策手里有塔罗牌能用，抽 {len(won)} 次来推演，其中 {use.mean():.0%} 选择用掉。单位是过第二底注的百分点。\n")
    keep, late = ~use, place == "Boss2"
    groups = [("选择用掉：比先留着多过", use, WAIT), ("选择留着：比现在就用掉多过", keep, NOW), ("　其中第二底注 Boss 之前", keep & ~late, NOW)]
    groups += [(f"　其中第二底注 Boss，还剩 {k} 次出牌", keep & late & (hands == k), NOW) for k in (4, 3, 2, 1)]
    rows = [[name, f"{at.sum()}", show(won[at, OWN] - won[at, other])] for name, at, other in groups if at.sum() > 1]
    print("\n".join(table(["局面", "次数", "差值"], rows)), flush=True)

    parts = [(gifts_path(args.run, args.games), [NAME[t] for t in GIFTS], [{"consumables": [t]} for t in GIFTS], args.games)]
    if args.next:
        parts.append((next_path(args.run), list(NEXT), list(NEXT.values()), LATER))
    for path, names, starts, n in parts:
        if not path.exists():
            np.savez_compressed(path, won=gifts(args.run, starts, n))
        won = np.load(path)["won"].astype(float)
        order = (won[1:].mean(1)).argsort()[::-1]
        print("\n".join(table(["开局白送", "P2 提高（百分点）"], [["什么都不送", f"（P2 {won[0].mean():.1%}）"], *([names[i], show(won[i + 1] - won[0])] for i in order)])), flush=True)
    if args.next:
        path = farther_path(args.run, args.games)
        if not path.exists():
            np.savez_compressed(path, **farther(args.run, args.games))
        stage = np.load(path)
        print("\n".join(table(["直接往下打", "过第一底注", "过第二底注", "过第三底注"], [[name, *(f"{(stage[k] >= x).mean():.1%}" for x in (3, 6, 9))] for k, name in (("tarot", "加塔罗牌"), ("plain", "不加塔罗牌"))])))


if __name__ == "__main__":
    main()
