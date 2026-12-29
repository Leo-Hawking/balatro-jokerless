"""采样一批、算优势、更新一次。"""

import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils._pytree import tree_map
from torch.utils.checkpoint import checkpoint

from . import former
from .encoding import DEVICE, N_HAND, Features, compiled, encode, features, width
from .models import together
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
    """取其中几行。出牌局面是紧凑存着的（tarot.Packed），过网络时才展开，见 think。"""
    return {k: type(v)(*(None if f is None else f[i] for f in v)) if k == "x" else v[i] for k, v in batch.items()}


@torch.no_grad()
def ratio_error(net, batch, size=1000):
    """更新之前重算一遍概率，和采样时的概率比应该是 1。size 是每批行数，也可以是各批行数的列表。"""
    worst = 0.0
    for i in torch.arange(len(batch["act"]), device=DEVICE).split(size):
        b = pick(batch, i)
        logp = plainly(b["x"], net).joint().gather(1, b["act"][:, None])[:, 0]
        worst = max(worst, ((logp - b["logp"]).exp() - 1).abs().max().item())
    return worst


def judge(out, ret):
    """价值的损失。按底注分开时，每个还没打过的底注都是一道“过不过得去”的判断题，用交叉熵。"""
    if out.view is None:
        return (out.value - ret).square().mean()
    wrong = nn.functional.binary_cross_entropy_with_logits(out.view.logit, ret, reduction="none")
    return (wrong * out.view.ahead).sum(1).mean()


_fixes = compiled(lambda x, net: net.fixes(x))


def think(x, net):
    """训练时过一遍网络。只编译 Transformer 那部分，能快一倍多。集合网络本来就快，而且它的反向传播编译以后，在有些尺寸下会让显卡报地址错误，所以一律照常算，
    包括垫在 Transformer 底下的那个。"""
    return plainly(x, net, (lambda part, net: net(part, _fixes(part, net))) if hasattr(net, "core") else None)


def plainly(x, net, fast=None):
    """过一遍网络。紧凑存着的出牌局面先展开，手牌超过 8 张的分开算。fast 是编译过的走法，只给手牌不超过 8 张的用。"""
    go = lambda f, usual=True: fast(f, net) if fast and usual else net(f)
    if not hasattr(x, "parts"):
        return go(x)
    return together([(i, _few(part, net) if width(part.cards) > 12 else go(part.open(), width(part.cards) == N_HAND)) for i, part in x.parts()])


def _few(x, net, size=8):
    """手牌 13 张以上：16 张有 6,884 种选法，一个局面求导要留几十兆的中间结果。一次算 8 个，中间结果不留，求导时重算。"""
    some = [type(x)(*(None if f is None else f[i : i + size] for f in x)) for i in range(0, len(x.cards), size)]
    outs = [checkpoint(lambda part: net(part.open()), part, use_reentrant=False) if torch.is_grad_enabled() else net(part.open()) for part in some]
    return tree_map(lambda *xs: None if xs[0] is None else torch.cat(xs), *outs)


def value_only(net, name):
    """策略要保持不动时，这个参数能不能练。Transformer 刚接上时能练的更多，见 former.value_only。"""
    if hasattr(net, "core"):
        return former.value_only(net, name)
    return name.startswith("far.")


def echo(x, joint, view, mentor):
    """学老师的损失：老师在同样的局面会怎么打，自己就往那边靠。mentor 是一个策略，或者几个一起投票（见 vote.Vote）。
    打法比照整个概率分布（KL 散度），不只看最好的那一件；估价比照老师给的每个底注的机会。老师当场重算，不存概率，手牌多的局面一行就有三千多个数。
    返回打法的损失、估价的损失、最想做的事和老师一样的占多少。"""
    with torch.no_grad():
        lead = think(x, mentor)
        want, chance = lead.joint().float().softmax(1), lead.view.chance  # 投票是对数概率取平均，要重新归一
    play = (want * (want.clamp(min=1e-12).log() - joint.clamp(min=-50))).sum(1).mean()
    wrong = nn.functional.binary_cross_entropy_with_logits(view.logit, chance.clamp(0, 1), reduction="none")
    return play, (wrong * view.ahead).sum(1).mean(), (joint.argmax(1) == want.argmax(1)).float().mean()


SHARE, HEAVIEST = 0.02, 20  # 有建议的局面合起来至少相当于全部的 2%，每个最多加重 20 倍


def update(net, opt, batch, cfg, actor_on=True, teach=0.0, mentor=None, follow=0.0, alone=True):
    """batch 里可以带 free：这一步是否真的有得选。没得选的不进策略损失，只训练价值。actor_on=False 时只校准价值头，策略不动。
    batch 里还可以带教材（见 joint.lesson）：hint 是手写规则建议的动作，没有建议的是 -1；calm 标出该照旧打的局面，old 是原来的打法（对数概率）。
    teach 是跟着教材学的力度，1 相当于建议的动作优势高出一个标准差。有建议的局面太少时，每个加重几倍，合起来凑够 SHARE，不然教了等于没教。
    old 只有 4 列时，按住的是出牌、弃牌、用哪张塔罗牌各占多大机会，见 joint.making_room。
    mentor 给了就学它的打法，力度是 follow，见 echo。alone=False 时只学老师，这批牌局的输赢只用来校准价值。"""
    free = batch["free"] if "free" in batch else torch.ones_like(batch["adv"])
    real = batch["adv"][free > 0]
    adv = (batch["adv"] - real.mean()) / (real.std() + 1e-8) * free
    batch = {**batch, "adv": adv, "free": free}
    heavy = (SHARE / (batch["hint"] >= 0).float().mean().clamp(min=1e-9)).clamp(1, HEAVIEST) if teach else 1.0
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
            loss = actor + cfg.value_coef * critic - cfg.entropy_coef * entropy if actor_on and alone else cfg.value_coef * critic if actor_on else critic
            apart = same = torch.zeros((), device=DEVICE)
            if follow and actor_on:
                apart, value, same = echo(b["x"], joint, out.view, mentor)
                loss = loss + follow * (apart + cfg.value_coef * value)
            if teach and actor_on:
                loss = loss - teach * heavy * (joint.gather(1, b["hint"].clamp(min=0)[:, None])[:, 0] * (b["hint"] >= 0)).mean()
                mine = out.top() if b["old"].shape[1] == 4 else joint[:, : b["old"].shape[1]]
                loss = loss - teach * ((b["old"].float().exp() * mine.clamp(min=-50)).sum(1) * b["calm"]).mean()  # 做不了的动作原来的概率是 0，截到 -50 只是免得 0 乘无穷
            opt.zero_grad()
            loss.backward()
            for p in still:
                p.grad = None
            norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad)
            opt.step()
            with torch.no_grad():
                logs.append(torch.stack([(ratio - 1 - log_ratio).mean(), ((ratio - 1).abs() > cfg.clip).float().mean(), entropy, critic, norm, apart, same]))
    kl, clipped, entropy, critic, norm, apart, same = torch.stack(logs).mean(0).tolist()
    assert np.isfinite([kl, entropy, critic, norm]).all(), "损失或梯度出现非有限值"
    total = lambda x: x if x.dim() == 1 else (x * batch["worth"]).sum(1) if "worth" in batch else x @ net.far.worth
    ret, value = total(batch["ret"]), total(batch["value"])
    fit = 1 - (ret - value).var() / ret.var().clamp(min=1e-8)
    return {"kl": kl, "clipped": clipped, "entropy": entropy, "critic": critic, "grad": norm, "explained": fit.item()} | ({"apart": apart, "same": same} if follow else {})


def clock():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()
