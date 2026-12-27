"""采样一批、算优势、更新一次。"""

import time
from collections import Counter

import numpy as np
import torch
from torch import nn

from . import former
from .encoding import DEVICE, Features, compiled, encode, features
from .rewards import gae


class Games:
    """训练用的并行对局，结束后自动开新局。"""

    def __init__(self, n, launch, task, mixed):
        self.launch, self.task, self.mixed = launch, task, mixed
        self.live = [launch(mixed) for _ in range(n)]
        self.done = []  # 每局结束记一条：(入口, 任务是否成功)
        self.ticks = dict.fromkeys(launch.count, 0)  # 各入口的决策数
        self.antes = Counter()  # 各底注里做的决策数
        self.env_steps = 0  # 已结束的局在引擎里走过的步数，含商店和选盲

    def step(self, kinds, subs):
        reward, end = np.zeros((2, len(self.live)), np.float32)
        for i, (k, s) in enumerate(zip(kinds, subs)):
            entry, game = self.live[i]
            self.ticks[entry] += 1
            self.antes[game.obs["ante"]] += 1
            reward[i], over, _ = game.play(self.task, k, s)
            if over:
                end[i] = 1
                self.done.append((entry, bool(reward[i] > 0.5)))
                self.env_steps += len(game.log)
                self.live[i] = self.launch(self.mixed)
        return reward, end


@torch.no_grad()
def collect(net, games, steps, lam, draws=True):
    n, store, rows = len(games.live), None, []
    for t in range(steps):
        x = features(encode([g.obs for _, g in games.live]), draws)
        if store is None:  # 先占好整批的位置，免得最后拼接时占双份显存
            store = Features(*(f.new_empty((steps * n, *f.shape[1:])) for f in x))
        for whole, part in zip(store, x):
            whole[t * n : (t + 1) * n] = part
        out = net(x)
        joint = out.joint()
        a = torch.multinomial(joint.exp(), 1)[:, 0]
        reward, end = games.step((a // out.sub.shape[2]).tolist(), (a % out.sub.shape[2]).tolist())
        rows.append((a, joint.gather(1, a[:, None])[:, 0], out.value, *(torch.from_numpy(x).to(DEVICE) for x in (reward, end))))
    act, logp, value, reward, end = (torch.stack(x) for x in zip(*rows))
    # 还没结束的局用同一版本的价值续接；商店不算终局，Game 已经推进到了下一次出牌决策
    last = net(features(encode([g.obs for _, g in games.live]), draws)).value
    adv = gae(reward, value, end, last, lam)
    flat = lambda x: x.flatten(0, 1)
    return {
        "x": store,  # 特征直接留着用，25,000 行约 1.2 GB 显存
        "act": flat(act), "logp": flat(logp), "adv": flat(adv), "ret": flat(adv + value), "value": flat(value),
    }  # fmt: skip


def pick(batch, i):
    out = {k: type(v)(*(f[i] for f in v)) if k == "x" else v[i] for k, v in batch.items()}
    if hasattr(out["x"], "open"):  # 紧凑存着的出牌局面，用到时才展开，见 tarot.Packed
        out["x"] = out["x"].open()
    return out


@torch.no_grad()
def ratio_error(net, batch, size=1000):
    """更新之前重算一遍概率，和采样时的概率比应该是 1。size 是每批行数，也可以是各批行数的列表。"""
    worst = 0.0
    for i in torch.arange(len(batch["act"]), device=DEVICE).split(size):
        b = pick(batch, i)
        logp = net(b["x"]).joint().gather(1, b["act"][:, None])[:, 0]
        worst = max(worst, ((logp - b["logp"]).exp() - 1).abs().max().item())
    return worst


def judge(out, ret):
    """价值的损失。按底注分开时，每个还没打过的底注都是一道“过不过得去”的判断题，用交叉熵。"""
    if out.view is None:
        return (out.value - ret).square().mean()
    wrong = nn.functional.binary_cross_entropy_with_logits(out.view.logit, ret, reduction="none")
    return (wrong * out.view.ahead).sum(1).mean()


_quick = compiled(lambda x, net: net(x))


def think(x, net):
    """训练时过一遍网络。只编译 Transformer，能快一倍多；集合网络本来就快，编译后宽的那种还会在显卡上报错。"""
    return _quick(x, net) if hasattr(net, "core") else net(x)


def value_only(net, name):
    """策略要保持不动时，这个参数能不能练。Transformer 刚接上时能练的更多，见 former.value_only。"""
    if hasattr(net, "core"):
        return former.value_only(net, name)
    return name.startswith("far.")


def update(net, opt, batch, cfg, actor_on=True, teach=0.0):
    """batch 里可以带 free：这一步是否真的有得选。没得选的不进策略损失，只训练价值。actor_on=False 时只校准价值头，策略不动。
    batch 里还可以带教材（见 joint.lesson）：hint 是手写规则建议的动作，没有建议的是 -1；calm 标出该照旧打的局面，old 是原来的打法（对数概率）。
    teach 是跟着教材学的力度，1 相当于建议的动作优势高出一个标准差。"""
    free = batch["free"] if "free" in batch else torch.ones_like(batch["adv"])
    real = batch["adv"][free > 0]
    adv = (batch["adv"] - real.mean()) / (real.std() + 1e-8) * free
    batch = {**batch, "adv": adv, "free": free}
    logs, still = [], [] if actor_on else [p for name, p in net.named_parameters() if not value_only(net, name)]
    for _ in range(cfg.epochs):
        for i in torch.randperm(len(adv), device=DEVICE).split(cfg.minibatch):
            b = pick(batch, i)
            out = think(b["x"], net)
            joint = out.joint()
            log_ratio = joint.gather(1, b["act"][:, None])[:, 0] - b["logp"]
            ratio = log_ratio.exp()
            actor = -torch.min(ratio * b["adv"], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b["adv"]).sum() / b["free"].sum().clamp(min=1)
            critic = judge(out, b["ret"])
            entropy = out.entropy().mean()
            loss = actor + cfg.value_coef * critic - cfg.entropy_coef * entropy if actor_on else critic
            if teach and actor_on:
                loss = loss - teach * (joint.gather(1, b["hint"].clamp(min=0)[:, None])[:, 0] * (b["hint"] >= 0)).mean()
                loss = loss - teach * ((b["old"].float().exp() * joint.clamp(min=-50)).sum(1) * b["calm"]).mean()  # 做不了的动作原来的概率是 0，截到 -50 只是免得 0 乘无穷
            opt.zero_grad()
            loss.backward()
            for p in still:
                p.grad = None
            norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad)
            opt.step()
            with torch.no_grad():
                logs.append(torch.stack([(ratio - 1 - log_ratio).mean(), ((ratio - 1).abs() > cfg.clip).float().mean(), entropy, critic, norm]))
    kl, clipped, entropy, critic, norm = torch.stack(logs).mean(0).tolist()
    assert np.isfinite([kl, entropy, critic, norm]).all(), "损失或梯度出现非有限值"
    total = lambda x: x if x.dim() == 1 else x @ net.far.worth
    ret, value = total(batch["ret"]), total(batch["value"])
    fit = 1 - (ret - value).var() / ret.var().clamp(min=1e-8)
    return {"kl": kl, "clipped": clipped, "entropy": entropy, "critic": critic, "grad": norm, "explained": fit.item()}


def clock():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()
