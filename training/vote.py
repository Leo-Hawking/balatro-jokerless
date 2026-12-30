"""三次独立训练的策略一起投票：不训练，只把它们的意见合起来，看能多走多远。

    python -m training.vote play start 101 102 103                  # 上一阶段的三个最终策略投票，打它们各自评估用过的那批开局，每批 2,048 局。打过的跳过
    python -m training.vote play plain 111 112 113 --games 2048     # 这一阶段的三个策略投票，打 confirm_curve 的开局，每批取前 2,048 局。steep 同理
    python -m training.vote play mix 111 112 113                    # 不投票，把同一个起点练出来的两个网络（两种曲线）逐项取平均，合成一个网络，打 4,096 局
    python -m training.vote save mix                                # 把合成的网络存成 T8-T8101-s111-mix 这样的运行，和练出来的一样能用，也能当老师
    python -m training.vote play both 111 112 113 --games 2048      # 先像 mix 那样各合成一个，再三个投票
    python -m training.vote agree plain                             # 同一个局面，三个策略想做的事有多少一样，按底注分开。调试开局 256 局，约 2 分钟
    python -m training.vote                          # 只读存好的结果，和单个策略成对比较

每个局面三个网络各给所有做法打一次分（对数概率），取平均，做平均分最高的那件。往后看一步给塔罗牌挑目标时，价值也取平均。
三次训练的样本和随机数都不同，各自学偏的地方也不同，平均以后能抵消一部分。所以投票比单个好多少，大致说明单个策略里还剩多少“没学准”。
代价是每一步要算三遍网络。

mix 是另一种合起来的办法：参数直接取平均，还是 30 万个参数、算一遍。只有从同一个起点练出来的网络才能这样合，隔得远的两个网络，同一个位置上的神经元管的不是同一件事。
"""

import argparse
import gzip
import json
import pickle

import numpy as np
import torch
from torch import nn
from torch.utils._pytree import tree_map

from .studies import confirm_curve, confirm_plans
from .ante_two import DATA, snapshot
from .average import blend
from .studies.confirm import interval
from .studies.confirm_full import cleared
from .crew import Crew, drive
from .encoding import NUMS
from .studies.journey import ANTES
from .models import PlayNet, revive
from .plans import NAMES
from .replay import goods, network, store
from .text import table
from .shopnet import ANTE_COLS, ShopNet
from .splits import DEV_PILOT
from .tarot import decide

OUT = DATA / "vote"


class Vote(nn.Module):
    """几个网络当成一个用：输出里的对数概率和价值逐项取平均。"""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, *x):
        return tree_map(lambda *xs: None if xs[0] is None else torch.stack(xs).mean(0), *(net(*x) for net in self.nets))


def pool(runs):
    """几个运行名 → (出牌网络, 商店网络)，和单个策略一样用。"""
    return Vote([network(r) for r in runs]).eval(), Vote([store(r, raw=True) for r in runs]).eval()


def mixed(runs):
    """几个运行名 → 参数逐项取平均以后的一对网络。"""
    some = [snapshot(r) for r in runs]
    return [revive(cls, blend([x[part] for x in some])).eval() for cls, part in ((PlayNet, "net"), (ShopNet, "shop"))]


def merge(name, runs):
    """几次运行的参数逐项取平均，存成名叫 name 的一次运行，别处写运行名就能用。只有从同一个起点练出来的才能这样合。配置照抄第一个。"""
    some, out = [snapshot(r) for r in runs], DATA / name
    out.mkdir(exist_ok=True)
    torch.save(some[0] | {part: blend([x[part] for x in some]) for part in ("net", "shop", "one") if part in some[0]}, out / "policy_66.pt")
    (out / "run.md").write_text(f"没有训练：{'、'.join(runs)} 的参数逐项取平均，见 training/vote.py。\n")
    print(f"存好 {out}")


def keep():
    """这一阶段每次训练的两个版本各合成一个。"""
    for pair in sources("mix")[0].values():
        merge(pair[0].replace("-plain", "-mix"), pair)


def sources(who):
    """谁投票 → ({训练编号: 运行名}, 训练编号 → 那批开局, 训练编号 → 单个策略在那批开局上的成绩)。"""
    if who == "start":
        n = confirm_plans.GAMES
        return {s: confirm_plans.cases(s)[f"{confirm_plans.OLD}·{NAMES[0]}"][0] for s in confirm_plans.RUNS}, lambda s: confirm_plans.CONFIRM7[s % 4 * 2 * n :][:n], lambda s: confirm_plans.load(s, f"{confirm_plans.OLD}·{NAMES[0]}")
    if who in ("mix", "both"):  # 和两种曲线的单个策略的平均比：同一局取两个成绩，拼成一列
        both = [confirm_curve.PLAIN, confirm_curve.STEEP]
        return {s: [confirm_curve.cases(s)[n] for n in both] for s in confirm_curve.RUNS}, confirm_curve.openings, lambda s: np.stack([confirm_curve.load(s, n) for n in both])
    name = {"plain": confirm_curve.PLAIN, "steep": confirm_curve.STEEP}[who]
    return {s: confirm_curve.cases(s)[name] for s in confirm_curve.RUNS}, confirm_curve.openings, lambda s: confirm_curve.load(s, name)


def play(who, seeds, games=None, workers=6):
    """三批开局都由同样三个网络打，所以放在一起打，省掉每一步的固定开销。"""
    runs, openings, _ = sources(who)
    if who == "mix" and len(seeds) > 1:  # 每批开局的网络不一样，只能分开打
        return [play(who, [s], games, workers) for s in seeds]
    nets, out = mixed(runs[seeds[0]]) if who == "mix" else [Vote(x).eval() for x in zip(*map(mixed, runs.values()))] if who == "both" else pool(runs.values()), OUT / who
    out.mkdir(parents=True, exist_ok=True)
    todo = {s: [*openings(s)][:games] for s in seeds if not (out / f"{s}.npz").exists()}
    if not todo:
        return
    whole = confirm_plans.play_out(confirm_plans.cases(101)[f"{confirm_plans.OLD}·{NAMES[0]}"][0], 0, sum(todo.values(), []), workers=workers, nets=nets)  # 运行名只用来查商店开放到哪一档
    for s, at in zip(todo, np.cumsum([0, *map(len, todo.values())])):
        roots = todo[s]
        logs, stage = (x[at : at + len(roots)] for x in whole[:2])
        (out / f"{s}-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))
        np.savez_compressed(out / f"{s}.npz", root=np.array(roots), stage=stage)
        print(f"{who} {'合并' if who == 'mix' else '投票'}，训练 {s} 的开局 {len(roots):,} 局：" + " ".join(f"{p:.1%}" for p in cleared(stage)[:-1]) + f"，平均过 {cleared(stage)[-1]:.2f} 个底注", flush=True)


@torch.no_grad()
def agree(who, games=256, workers=2):
    """同一个局面，几个策略各自最想做的事一样不一样，估价差多少。由投票来打，局面不偏向哪一个。

    返回 {"出牌" 或 "商店": {底注: [局面数, 全都一样的占几成, 任意两个一样的占几成, 估价上下差几个底注（标准差）]}}，存成 agree-{who}.json。"""
    runs = np.ravel([*sources(who)[0].values()])
    plays, shops, stock, seen = [network(r) for r in runs], [store(r, raw=True) for r in runs], goods(runs[0]), {"出牌": [], "商店": []}
    play, crew = Vote(plays).eval(), Crew(stock, 8, workers)
    crew.start([(r, None, 1.0, 0, stock) for r in DEV_PILOT[:games]])

    def note(side, ante, picks, outs):
        same = [(a == b).float() for i, a in enumerate(picks) for b in picks[:i]]
        far = torch.stack([o.view.chance[:, :8].sum(1) for o in outs]).std(0)
        seen[side].append(torch.stack([ante, torch.stack(same).min(0).values, torch.stack(same).mean(0), far], 1).cpu())

    def buy(x, ids):
        outs = [net(x) for net in shops]
        note("商店", x.glob[:, ANTE_COLS].argmax(1) + 1.0, [o.logp.argmax(1) for o in outs], outs)
        return torch.stack([o.logp for o in outs]).mean(0).argmax(1)

    def fight(x, ids):
        outs = [decide(x, net) for net in plays]
        best = [torch.stack(o.greedy()) for o in outs]
        note("出牌", x.nums[:, NUMS.index("ante")].float().clamp(1, 8), [kind * 10_000 + sub * (kind < 2) for kind, sub in best], outs)
        return decide(x, play).greedy()

    drive(play, None, crew, buy, fight)
    crew.close()
    table_ = {side: torch.cat(rows) for side, rows in seen.items()}
    got = {side: {a: [int((x[:, 0] == a).sum()), *x[x[:, 0] == a][:, 1:].mean(0).tolist()] for a in ANTES if (x[:, 0] == a).any()} for side, x in table_.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"agree-{who}.json").write_text(json.dumps(got, ensure_ascii=False))
    for side, rows in got.items():
        for a, (n, all_, two, far) in rows.items():
            print(f"{who} {side}，第 {a} 底注：{n:,} 个局面，三个都一样 {all_:.1%}，两两一样 {two:.1%}，估价差 {far:.2f} 个底注", flush=True)


def stages(who):
    """{训练编号: (单个策略, 投票)}，同一批开局上每局走到第几个盲注。"""
    runs, _, alone = sources(who)
    both = {s: np.load(OUT / who / f"{s}.npz")["stage"] for s in runs if (OUT / who / f"{s}.npz").exists()}
    return {s: (alone(s)[..., : len(x)], x) for s, x in both.items()}


def gather(who):
    """(单个策略, 投票)，各是每批开局一行：过各底注的比例，最后一列是平均过几个。"""
    got = stages(who).values()
    return tuple(np.array([np.mean([cleared(y) for y in np.atleast_2d(x[i])], 0) for x in got]) for i in range(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=["play", "agree", "save"])
    parser.add_argument("who", nargs="?", choices=["start", "plain", "steep", "mix", "both"])
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--games", type=int, help="每批开局只打前几局，不写就全打")
    parser.add_argument("--workers", type=int, default=6, help="几个进程推进对局")
    args = parser.parse_args()
    if args.what == "save":
        return keep()
    if args.what == "agree":
        return agree(args.who, args.games or 256)
    if args.what:
        return play(args.who, args.seeds, args.games, args.workers)
    show = lambda x, sign="": [*("{:{s}.1%} [{:{s}.1%}, {:{s}.1%}]".format(*interval(c), s=sign) for c in x.T[:-1]), "{:{s}.2f} [{:{s}.2f}, {:{s}.2f}]".format(*interval(x[:, -1]), s=sign)]
    rows = []
    for who in ("start", "plain", "steep", "mix", "both"):
        one, all_ = gather(who)
        if len(one) > 1:
            rows += [[f"{who} 单个", *show(one)], [f"{who} 合起来", *show(all_)], [f"{who} 合起来减单个", *show(all_ - one, "+")]]
    print("\n".join(table(["", *(f"过第 {a} 底注" for a in ANTES), "平均过几个"], rows)))


if __name__ == "__main__":
    main()
