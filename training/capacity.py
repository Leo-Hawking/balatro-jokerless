"""网络是不是太小、认不认得特殊的牌组（training-plan 01a 第 3 节）。

拿同一个策略打的同一批对局，从头训练几种网络的价值头：看一眼局面，估“打过第 1 到第 8 底注的机会各有多大”。
再到没见过的对局上比谁估得准。策略不动，所以比整个重新训练快得多，运气的影响也小得多。

    python -m training.capacity collect T8-T41-s61-main --games 24000           # 打对局、存局面，约 6 分钟。会用特殊牌组的策略加 --recipe 3
    python -m training.capacity fit T8-T41-s61-main --side shop --nets set64 set176 look128
"""

import argparse
import json
import time

import numpy as np
import torch
from balatro_rl import Env

from . import splits
from .ante_two import DATA, snapshot
from .decks import random_start
from .encoding import CODE, DEVICE, HIDDEN, PER_SUIT
from .former import PlayFormer, ShopFormer
from .joint import Track, rollout
from .models import PlayNet, revive
from .ppo import judge, think
from .runner import Game
from .shopnet import ShopNet, Visit
from .tarot import Packed

FOLDER, KEEP, BATCH = DATA / "capacity", 8, 1024
SEED = {"train": 9000, "test": 9001}  # 开局种子的编号，和正式训练的错开
# 名字 → 怎么建。set 是集合网络，数字是宽度；look 是 Transformer，牌只被看；full 是牌之间也互相看
NETS = {
    "set64": lambda play: (PlayNet if play else ShopNet)(64, 8), "set176": lambda play: (PlayNet if play else ShopNet)(176, 8),
    "look128": lambda play: (PlayFormer if play else ShopFormer)(128, 8, 3), "full128": lambda play: (PlayFormer if play else ShopFormer)(128, 8, 3, full=True),
    "look256": lambda play: (PlayFormer if play else ShopFormer)(256, 8, 4),
}  # fmt: skip
RATE = {"set64": 3e-3, "set176": 2e-3, "look128": 6e-4, "full128": 6e-4, "look256": 3e-4}


@torch.no_grad()
def collect(run, part, games, recipe=1, chunk=600):
    """打 games 局，一半是普通开局，一半送改过的牌组（recipe 见 decks）。每局每一方随机留 KEEP 个局面，和这局最后打过第几底注一起存。"""
    d = snapshot(run)
    play, shop = revive(PlayNet, d["net"]), revive(ShopNet, d["shop"])
    rng, sides, passed, gift = np.random.default_rng(SEED[part]), {"play": [], "shop": []}, [], []
    plays, visits = Track(60 * chunk), Track(50 * chunk)
    for at in range(0, games, chunk):
        some = [random_start(rng, recipe) if i % 2 else None for i in range(chunk)]
        batch = [Game(Env(splits.train_root(SEED[part], at + i), s), None) for i, s in enumerate(some)]
        passed.append(rollout(play, shop, batch, plays, visits, 2, 0.002, 8))
        gift.append(np.arange(chunk) % 2)
        for name, track in (("play", plays), ("shop", visits)):
            who = np.concatenate(track.who)
            order = np.lexsort((rng.random(len(who)), who))  # 每局的局面打乱，取前 KEEP 个
            rank = np.arange(len(who)) - np.searchsorted(who[order], who[order])
            rows = np.sort(order[rank < KEEP])
            i = torch.from_numpy(rows).to(DEVICE)
            sides[name].append((*(f[i].half().cpu() if f.is_floating_point() and f.dim() == 3 else f[i].cpu() for f in track.store), torch.from_numpy(who[rows] + at)))
        if at // chunk % 10 == 9:
            print(f"  {run} {part} 已打 {at + chunk:,} 局", flush=True)
    FOLDER.mkdir(exist_ok=True)
    whole = {name: [torch.cat(x) for x in zip(*rows)] for name, rows in sides.items()}
    torch.save({**whole, "passed": np.concatenate(passed), "gift": np.concatenate(gift)}, FOLDER / f"{run}-{part}.pt")


_BLUE = torch.tensor([i for c, i in CODE.items() if c[4] == "Blue"])


def traits(cards):
    """按局面里的整副牌分类：有没有蓝封、最多的花色有几张。"""
    blue = torch.isin(cards, _BLUE).sum(1)
    suit = torch.where(cards < HIDDEN, cards // PER_SUIT, 4)
    most = torch.stack([(suit == s).sum(1) for s in range(4)], 1).amax(1)
    return blue.numpy(), most.numpy()


def load(run, part, side, games=None):
    d = torch.load(FOLDER / f"{run}-{part}.pt", weights_only=False)
    *x, who = d[side]
    keep = who < (games or len(d["passed"]))
    who, x = who[keep].numpy(), (Packed if side == "play" else Visit)(*(f[keep] for f in x))
    outcome = torch.from_numpy((d["passed"][who][:, None] > np.arange(8)).astype(np.float32))
    return x, who, outcome, d["gift"][who]


def feed(x, i):
    b = type(x)(*(f[i].to(DEVICE, non_blocking=True) for f in x))
    b = type(x)(*(f.float() if f.is_floating_point() else f for f in b))  # 存的时候有几项是半精度
    return b.open() if isinstance(b, Packed) else b


@torch.no_grad()
def score(net, x, outcome):
    """每个局面三个数：估错多少（交叉熵），估的“还能打过几个底注”，实际还打过几个。"""
    wrong, more, true = [], [], []
    for i in torch.arange(len(outcome)).split(BATCH):
        view = think(feed(x, i), net).view
        y = outcome[i].to(DEVICE)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(view.logit, y, reduction="none")
        wrong.append((loss * view.ahead).sum(1)), more.append((view.chance * view.ahead).sum(1)), true.append((y * view.ahead).sum(1))
    return [torch.cat(v).cpu().numpy() for v in (wrong, more, true)]


def fit(run, side, name, games, epochs, rate, seed=0):
    """从头训练一个价值头，每过一遍数据到没见过的对局上评一次，返回评得最好的那次。"""
    torch.manual_seed(seed)
    net = NETS[name](side == "play").to(DEVICE)
    (x, _, y, _), (tx, _, ty, _) = load(run, "train", side, games), load(run, "test", side)
    steps, step, t, curve, best = epochs * -(-len(y) // BATCH), 0, time.perf_counter(), [], None
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.01, fused=DEVICE.type == "cuda")
    for _ in range(epochs):
        for i in torch.randperm(len(y)).split(BATCH):
            opt.param_groups[0]["lr"] = rate * min(1, (step + 1) / (0.05 * steps)) * (1 - step / steps)
            loss = judge(think(feed(x, i), net), y[i].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            step += 1
        now = score(net, tx, ty)
        curve.append(float(now[0].mean()))
        if best is None or curve[-1] < best[0].mean():
            best = now
    size = sum(p.numel() for p in net.parameters())
    return {"net": name, "side": side, "games": games, "rate": rate, "seed": seed, "params": size, "seconds": round(time.perf_counter() - t), "curve": curve}, *best


def compare(run, side, base="set64"):
    """各种网络在没见过的对局上估得多准，按牌组分开看。差值以局为单位成对比较，95% 区间是 ±1.96 个标准误。"""
    x, who, _, gift = load(run, "test", side)
    blue, most = traits(x.cards)
    groups = {"全部": gift >= 0, "普通开局": gift == 0, "牌组里有蓝封": blue > 0, "最多的花色 ≥ 20 张": most >= 20, "两样都有": (blue > 0) & (most >= 20)}
    by_game = lambda v, on: np.bincount(who[on], v[on], minlength=who.max() + 1) / np.maximum(np.bincount(who[on], minlength=who.max() + 1), 1)
    found = [(json.loads(str(d["info"])), d) for d in map(np.load, sorted(FOLDER.glob(f"{run}-{side}-*.npz")))]
    for games in sorted({info["games"] for info, _ in found}):
        rows = [(info, d) for info, d in found if info["games"] == games]
        first = next(d for info, d in rows if info["net"] == base)
        for info, d in sorted(rows, key=lambda r: r[1]["wrong"].mean()):
            cells = []
            for on in groups.values():
                there = np.bincount(who[on], minlength=who.max() + 1) > 0
                gap = (by_game(d["wrong"], on) - by_game(first["wrong"], on))[there]
                fit = 1 - np.var(d["true"][on] - d["more"][on]) / np.var(d["true"][on])
                cells.append(f"{d['wrong'][on].mean():.3f}（{gap.mean():+.3f}±{1.96 * gap.std() / there.sum() ** 0.5:.3f}，解释 {fit:.1%}）")
            yield [f"{games:,}", info["net"], f"{info['params']:,}", f"{info['rate']:g}", *cells], ["训练局数", "网络", "参数", "学习率", *groups]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("collect", "fit", "compare"))
    parser.add_argument("run")
    parser.add_argument("--games", type=int, nargs="+", default=[24_000])
    parser.add_argument("--side", nargs="+", default=["play", "shop"])
    parser.add_argument("--nets", nargs="+", default=["set64", "set176", "look128"])
    parser.add_argument("--rate", type=float, default=0, help="学习率，0 是用每种网络自己的默认值")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--recipe", type=int, default=1, help="collect 送的牌组照第几种配方改，见 decks")
    a = parser.parse_args()
    if a.what == "collect":
        torch.manual_seed(1)
        collect(a.run, "test", 6000, a.recipe), collect(a.run, "train", max(a.games), a.recipe)
        return
    if a.what == "compare":
        for side in a.side:
            for i, (row, head) in enumerate(compare(a.run, side)):
                print("\n" + side + "\n" + " | ".join(head) if not i else "", " | ".join(row), sep="\n" if not i else "")
        return
    for side in a.side:
        for games in a.games:
            for name in a.nets:
                info, wrong, more, true = fit(a.run, side, name, games, a.epochs, a.rate or RATE[name], a.seed)
                np.savez_compressed(FOLDER / f"{a.run}-{side}-{name}-{games}-{info['rate']:g}-{a.seed}.npz", wrong=wrong, more=more, true=true, info=json.dumps(info))
                print(f"{side} {name:8} {info['params']:>9,} 个参数 {games:>6,} 局 学习率 {info['rate']:g}：估错 {wrong.mean():.4f}（各遍 {' '.join(f'{c:.3f}' for c in info['curve'])}），{info['seconds']} 秒", flush=True)


if __name__ == "__main__":
    main()
