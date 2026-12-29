"""火祭值不值得拿：策略要拿火祭的时候，拿它，和拿它的第二选择，各往后打几次。

    python -m training.studies.fire T8-T882-s92-deck                             # 4,096 局里所有拿火祭的时候，约 2 分钟
    python -m training.studies.fire T8-T882-s92-deck --root 1001177 --step 246    # 只看一局的一步，包里的每种选法都试

火祭随机毁掉 5 张手牌，换 20 元。商店网络挑它时看不到哪些牌会被烧，所以按手里有几张带强化、版本或蜡封的牌分开看。
两条路后面都由同一个策略自己打，没看到的牌和以后的运气用同一个种子重抽，每个局面抽几种未来取平均。
"""

import argparse
import json

import numpy as np
from balatro_rl import Env

from ..ante_two import DATA
from ..crew import Crew, contest
from ..replay import goods, network, store
from ..shopnet import visit
from ..splits import DEV, dev_branch
from ..text import table

FIRE = "c_immolate"


def choices(nets, env, level):
    """这个局面能走的每一步，策略最想走的排在前面。"""
    (slots,), x = visit(nets[0], [env.observe()], [env], level)
    chance = nets[1](x).logp[0].tolist()
    return [slots[i] for i in sorted((i for i, a in enumerate(slots) if a is not None), key=lambda i: -chance[i])]


def moments(nets, level, roots, logs):
    """策略拿火祭的每个时候：[(开局种子, 走到这里的动作, 拿火祭, 第二选择, 第几底注, 手里几张强化过的牌, 有几元)]。"""
    found = []
    for root, log in zip(roots, logs):
        env = Env(root)
        for i, action in enumerate(log):
            if action[0] == "pick" and (obs := env.observe())["pack"][action[1]] == FIRE:
                rest = [a for a in choices(nets, env, level) if a[:2] != action[:2]]
                found.append((root, log[:i], action, rest[0], obs["ante"], sum(any(c[2:5]) for c in obs["hand"] if c), obs["dollars"]))
            env.step(action)
    return found


def futures(nets, crew, ways, repeat, first=3_300_000):
    """每个局面的每条路各打 repeat 种未来，返回 局面 × 路 × 未来：打过几个底注。ways：[(开局种子, 走过的动作, [每条路的第一步])]。"""
    starts = [((root,), log, dev_branch(first + i * repeat + j), a) for i, (root, log, acts) in enumerate(ways) for a in acts for j in range(repeat)]
    stage = np.concatenate([contest(*nets, crew, range(len(starts[i : i + 2048])), starts[i : i + 2048])["stage"] for i in range(0, len(starts), 2048)])
    return stage.reshape(len(ways), -1, repeat) // 3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=4096)
    parser.add_argument("--repeat", type=int, default=4, help="每个局面抽几种未来")
    parser.add_argument("--root", type=int, help="只看这个开局种子的一步，和 --step 一起用")
    parser.add_argument("--step", type=int, help="第几步，和回放网页里的步数一样，从 1 数起")
    args = parser.parse_args()
    level = goods(args.run)
    crew = Crew(level, 8)  # 趁还没装网络就分进程，省内存
    nets = network(args.run), store(args.run, raw=True)
    roots = [args.root] * 8 if args.root else DEV[: args.games]  # 只看一局时也打 8 份，每个子进程都得有活干
    contest(*nets, crew, roots)
    logs = crew.logs()
    more = lambda d: f"{d.mean():+.2f} ±{1.96 * d.std() / len(d) ** 0.5:.2f}"
    if args.root:
        env, log = Env(args.root), logs[0][: args.step - 1]
        for a in log:
            env.step(a)
        obs, acts = env.observe(), choices(nets, env, level)
        got = futures(nets, crew, [(args.root, log, acts)], 512)[0]
        what = ["skip_pack" if a[0] == "skip_pack" else obs["pack"][a[1]] for a in acts]
        (DATA / args.run / f"fire-{args.root}-{args.step}.json").write_text(json.dumps([[k, x.tolist()] for k, x in zip(what, got)]))
        rows = [[k, f"{x.mean():.2f}", more(x - got[0]), f"{(x == 8).mean():.1%}"] for k, x in zip(what, got)]
        print("\n".join(table([f"开局种子 {args.root} 第 {args.step} 步，它最想选的在前面", "平均过几个底注", "比第一个多几个", "通关"], rows)))
        return
    found = moments(nets, level, roots, [logs[i] for i in range(len(roots))])
    fire, rest = futures(nets, crew, [(root, log, [a, b]) for root, log, a, b, *_ in found], args.repeat).mean(2).T
    ante, marks, cash = np.array([x[4:] for x in found]).T
    kinds = {
        "全部": ante > 0, "前 4 个底注": ante < 5, "第 5 底注以后": ante >= 5,
        "手里没有强化过的牌": marks == 0, "手里有 1 张": marks == 1, "手里有 2 张以上": marks >= 2, "手里有 2 张以上，已经有 25 元": (marks >= 2) & (cash >= 25),
    }  # fmt: skip
    (DATA / args.run / "fire.json").write_text(json.dumps({k: {"n": int(on.sum()), "rest": rest[on].tolist(), "fire": fire[on].tolist()} for k, on in kinds.items()}, ensure_ascii=False))
    rows = [[k, f"{on.sum():,}", f"{rest[on].mean():.2f}", f"{fire[on].mean():.2f}", more((fire - rest)[on])] for k, on in kinds.items() if on.sum() > 20]
    print("\n".join(table([f"{args.run}：要拿火祭的时候", "几个局面", "改拿第二选择，平均过几个底注", "拿火祭", "拿火祭多过几个"], rows)))


if __name__ == "__main__":
    main()
