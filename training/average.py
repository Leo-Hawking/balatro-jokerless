"""把一次训练里几个存档的参数取平均，看这个新策略比最后一个存档好不好。

    python -m training.average T8-T881-s91-deck --since 80 160 --until 180     # 第 80、第 160 次更新起，到第 180 次为止的存档，各打 2,048 局调试开局
    python -m training.average T8-T881-s91-deck --since 200                   # 不写 --until 就到最后

学习率还高的时候，策略每次更新都在晃，每个存档偏的方向不一样，平均以后互相抵消，能看出它这时候的真实水平。
学习率降到 0 以后晃动自己就停了，取平均不会更好（训练更新记录第 22 条），所以最终策略还是用最后一版。
"""

import argparse
import time

import torch

from .ante_two import DATA, snapshot
from .crew import Crew, contest
from .models import PlayNet, revive
from .studies.pilots import versus
from .replay import goods
from .shopnet import ShopNet
from .splits import DEV_PILOT


def blend(states):
    """几个存档的参数逐项取平均。不是小数的项取第一份。"""
    return {k: torch.stack([s[k].double() for s in states]).mean(0).to(v.dtype) if v.is_floating_point() else v for k, v in states[0].items()}


def saved(run, since=0, until=None):
    """这次训练在第 since 到第 until 次更新之间，存了哪几次更新的策略。"""
    return [u for u in sorted(int(p.stem.split("_")[1]) for p in (DATA / run).glob("policy_*.pt")) if since <= u <= (until or u)]


def average(run, updates):
    """这几次更新的存档取平均，返回（出牌网络，商店网络）。"""
    some = [snapshot(f"{run}@{u}") for u in updates]
    return [revive(cls, blend([x[part] for x in some])).eval() for cls, part in ((PlayNet, "net"), (ShopNet, "shop"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--since", type=int, nargs="+", required=True, help="从第几次更新起的存档取平均，可以写几个，分别比")
    parser.add_argument("--until", type=int, help="到第几次更新为止，不写就到最后")
    args = parser.parse_args()
    crew, base = Crew(goods(args.run), 8), None
    for since in (saved(args.run, 0, args.until)[-1], *args.since):  # 第一个只有最后一个存档，拿它当对照
        t, updates = time.time(), saved(args.run, since, args.until)
        stage = contest(*average(args.run, updates), crew, DEV_PILOT)["stage"]
        base = stage if base is None else base
        gain = "对照" if stage is base else "比对照 {:+.2f} ±{:.2f}".format(*versus(stage, base))
        print(f"第 {'、'.join(map(str, updates))} 次更新：平均过 {(stage // 3).mean():.2f} 个底注（{gain}），过第 6 底注 {(stage >= 18).mean():.1%}，通关 {(stage >= 24).mean():.1%}，{time.time() - t:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
