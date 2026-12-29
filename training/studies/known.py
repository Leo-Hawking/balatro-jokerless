"""提前知道的事，它用不用：同一家店，只换这个底注的 Boss，或者只换两次跳盲的奖励，看它的选择和估价变多少。不打牌，只问网络。

    python -m training.studies.known 起点=T8-T891-s101-plans,T8-T892-s102-plans 练完=T8-T8101-s111-plain …   # 名字=运行名，几次训练用逗号隔开，取平均。约 20 秒一个

局面取自换流派测试（switch）挑好的那批：第 2 到第 6 底注的第一家店，三次训练各 200 个，所有策略问的是同样的局面。
Boss 只在目标分同为 2 倍、这个底注能出现的里面换，所以变化只来自规则。标签在这个底注能出现的里面换，两张一起换。
“选择变多少”是换来换去的各种选择机会，和它们的平均差多少（总变差）；0 是完全不看，1 是换一个就全变。
"""

import argparse
import json

import numpy as np
import torch
from balatro_rl import Env

from ..encoding import BOSS_ANTE
from ..encoding import table as rules
from ..replay import goods, network, store
from ..shopnet import visit
from ..text import table
from .confirm_plans import RUNS
from .switch import pick

STATES, MIXES = 200, 24
DOUBLE = {b["key"] for b in rules("blinds") if b["mult"] == 2}
LATE = {"tag_negative", "tag_standard", "tag_meteor", "tag_buffoon", "tag_handy", "tag_garbage", "tag_ethereal", "tag_top_up", "tag_orbital"}  # 第 2 底注起才出现
JOKERS = {"tag_uncommon", "tag_rare", "tag_negative", "tag_foil", "tag_holo", "tag_polychrome", "tag_buffoon", "tag_top_up"}  # 无小丑挑战里没有的


def scenes(n=STATES):
    """[(局面, Env)]，三次训练各 n 个。"""
    out = []
    for seed in RUNS:
        for root, prefix, _ in pick(seed)[:n]:
            env = Env(root)
            for action in prefix:
                env.step(action)
            out.append((env.observe(), env))
    return out


def bosses(obs, _):
    """只换 Boss。目标分都写成 2 倍的。"""
    return [obs | {"blinds": [*obs["blinds"][:2], b], "targets": [*obs["targets"][:2], obs["targets"][0] * 2]} for b, a in BOSS_ANTE.items() if a <= obs["ante"] and b in DOUBLE]


def tags(obs, rng):
    """只换小盲、大盲跳过的奖励。轨道标签给哪种牌型升级，第一家店里还没定，照实不写。"""
    from ..shopnet import TAGS

    some = [t for t in TAGS if t not in JOKERS and (obs["ante"] >= 2 or t not in LATE)]
    return [obs | {"skip_tags": [some[i] for i in rng.integers(len(some), size=2)], "orbital": [None] * 3} for _ in range(MIXES)]


@torch.no_grad()
def ask(run, found, swap):
    """每个局面：选择变多少，最想做的事变不变，估价上下差几个底注（标准差）。"""
    play, shop, stock, out, rng = network(run), store(run, raw=True), goods(run), [], np.random.default_rng(0)
    for obs, env in found:
        rows = swap(obs, rng)
        seen = shop(visit(play, rows, [env] * len(rows), stock)[1])
        p, far = seen.logp.exp().cpu().numpy(), seen.view.chance[:, :8].sum(1).cpu().numpy()
        out.append((0.5 * np.abs(p - p.mean(0)).sum(1).mean(), len(set(p.argmax(1))) > 1, far.std()))
    return np.array(out, float).mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="名字=运行名")
    parser.add_argument("--states", type=int, default=STATES)
    parser.add_argument("--save", help="另存一份 json")
    args = parser.parse_args()
    found, rows, kept = scenes(args.states), [], {}
    for name, run in (x.split("=") for x in args.runs):
        kept[name] = {what: np.mean([ask(r, found, swap) for r in run.split(",")], 0).tolist() for what, swap in (("只换 Boss", bosses), ("只换跳盲奖励", tags))}
        rows += [[name, what, f"{a:.1%}", f"{b:.0%}", f"{c:.2f}"] for what, (a, b, c) in kept[name].items()]
    if args.save:
        with open(args.save, "w") as f:
            json.dump({"states": len(found), "runs": kept}, f, ensure_ascii=False)
    print("\n".join(table([f"{len(found)} 个局面", "换什么", "选择变多少", "最想做的事会变的局面", "估价上下差几个底注"], rows)))


if __name__ == "__main__":
    main()
