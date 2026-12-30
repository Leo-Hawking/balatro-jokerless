"""取完平均以后，把价值头校准一遍：python -m training.calibrate 起点运行名 [每批几局] [几批]，存成“原来的名字-fit”

几份取平均以后打得比每一份都好，价值头却不知道，整体低估；接着练的时候，低估的部分要等打过盲注才补上，“离店”就平白占便宜（训练记录第 47 条）。
这里照训练时那样按概率抽着打一批普通开局。每一方、每个底注各定一个常数，加在价值头的输出上，让估的和真的平均对上。
打分的部分一个数不改；只是出牌网络的估价也用来给塔罗牌标价，标出来的价会跟着变一点。
合成一个的网络（onenet.py）只有一个价值头，盲注里、店里的决定放在一起定。
"""

import sys

import numpy as np
import torch

from .ante_two import snapshot
from .crew import Crew
from .joint import DATA, Track, rollout
from .replay import goods
from .schools import pair
from .splits import train_root

SEED = 191  # 只用来校准的开局，见 splits.train_root
HEAD = "far.net.2.bias"


@torch.no_grad()
def gather(play, shop, stock, games, batches, seed=SEED, ease=1.0, workers=8):
    """打 games × batches 局，返回 {哪一方: (每个决定估的 n × 底注, 真的 n × 底注, 第几局)}。"""
    goal, out = len(shop.far.worth), {"net": [], "shop": []}
    crew, tracks = Crew(stock, goal, workers), {"net": Track(60 * games), "shop": Track(250 * games)}
    for b in range(batches):
        crew.start([(train_root(seed, b * games + i), None, ease, 0) for i in range(games)])
        passed = rollout(play, shop, crew, tracks["net"], tracks["shop"], stock, 0.01, goal)
        won = (passed[:, None] > np.arange(goal)).astype(float)
        for k, track in tracks.items():
            who = np.concatenate(track.who)
            out[k].append((torch.cat([r[2] for r in track.rows])[:, :goal].double().cpu().numpy(), won[who], who + b * games))
        print(f"  第 {b + 1} 批，通关 {won[:, -1].mean():.1%}", flush=True)
    crew.close()
    return {k: tuple(np.concatenate(x) for x in zip(*v)) for k, v in out.items()}


def shift(told, true, steps=30):
    """每个底注一个常数，加在对数几率上，让估的平均等于真的平均。已经打过的底注估的正好是 1，不算。"""
    by = np.zeros(told.shape[1])
    for k in range(told.shape[1]):
        on = told[:, k] < 1
        logit, y = np.log(p := told[on, k].clip(1e-6, 1 - 1e-6)) - np.log1p(-p), true[on, k]
        for _ in range(steps if len(y) else 0):
            p = 1 / (1 + np.exp(-logit - by[k]))
            by[k] += np.clip((y - p).mean() / max((p * (1 - p)).mean(), 1e-6), -1, 1)
    return by.clip(-3, 3)


def moved(told, by):
    p = told.clip(1e-6, 1 - 1e-6)
    return np.where(told < 1, 1 / (1 + (1 - p) / p * np.exp(-by)), 1.0)


def main():
    name, games, batches = sys.argv[1], *(int(x) for x in (sys.argv[2:] + ["320", "9"][len(sys.argv) - 2 :])[:2])
    data, state = gather(*pair(name), goods(name), games, batches), snapshot(name)
    if "one" in state:
        data = {"one": tuple(np.concatenate(x) for x in zip(*data.values()))}
    for k, (told, true, who) in data.items():
        by, half = shift(told, true), who % 2 == 0
        fair = moved(told[half], shift(told[~half], true[~half]))  # 用一半的局定，看另一半对得多准
        gap = lambda p, on: (true[on] - p)[:, -1].mean()
        print({"net": "出牌", "shop": "商店", "one": "两边一起"}[k], f"{len(told):,} 个决定，加上", by.round(3).tolist(), f"；通关那一列，真的减估的：{gap(told[half], half):+.3f} → 另一半定的 {gap(fair, half):+.3f}")
        state[k][HEAD] += torch.from_numpy(by).to(state[k][HEAD])
    out = DATA / f"{name}-fit"
    out.mkdir(exist_ok=True)
    torch.save(state, out / "policy_66.pt")
    (out / "run.md").write_text(f"{name} 的价值头按 {games * batches:,} 局真实结果校准过，别的没动，见 training/calibrate.py\n")
    print("存好", out)


if __name__ == "__main__":
    main()
