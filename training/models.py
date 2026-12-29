"""Play 的 actor-critic（training-plan 01、02）：先选出牌、弃牌还是用掉一张塔罗牌，前两类再在 218 种选牌里选一种。
手牌超过 8 张时选法更多，网络不变，只是换一张更大的选法表（encoding.GRID）。

塔罗牌用在哪几张牌上不由这里输出，而是用价值头往后看一步挑出来（tarot.search）。
"""

from typing import NamedTuple

import torch
from balatro_rl import EDITIONS, ENHANCEMENTS, SEALS
from torch import Tensor, nn
from torch.utils._pytree import tree_map

from .encoding import ANTE_COLS, CARDS, DEVICE, GRID, LEVEL_COLS, N_DECK, N_PLANS, N_SUB, N_USE, OLD_CAND_F, OLD_CARD_F, OLD_GLOBAL_F, PAD, TAROTS, TICKETS, USE_F, WIDE, Features, width  # fmt: skip

CAND_F, GLOBAL_F, CARD_F = 55, 119 + len(TAROTS) + len(ENHANCEMENTS) + 2 + len(EDITIONS) + len(SEALS) + 1 + len(TICKETS) + 3 + N_PLANS - 1, CARDS.shape[1]
PLAN_COLS = slice(GLOBAL_F - N_PLANS + 1, GLOBAL_F)  # 指定的是哪种打法，照常打全是 0
BLOCKED = -1e9
USUAL, N_MORE = 2 * N_SUB + N_USE, GRID[WIDE].n - N_SUB  # 平时有几种动作；手牌超过 8 张时，出牌、弃牌各多出几种选法


def what(act):
    """动作编号（Output.joint 的第几列）→ (kind, sub)。kind：0 出牌、1 弃牌、2 和 3 用掉手里第几种塔罗牌；sub 是第几种选法，见 encoding.PICKS。"""
    more = act - USUAL
    kind = torch.where(act < 2 * N_SUB, act // N_SUB, act - 2 * N_SUB + 2)
    return torch.where(more < 0, kind, more // N_MORE), torch.where(more < 0, act % N_SUB, N_SUB + more % N_MORE)


def stretch(x, n):
    """最后一维补到 n 列，补的是做不了的动作。"""
    return x if x.shape[-1] == n else nn.functional.pad(x, (0, n - x.shape[-1]), value=BLOCKED)


class Output(NamedTuple):
    kind: Tensor  # n × 2，出牌、弃牌的 log 概率
    sub: Tensor  # n × 2 × 218，给定动作类型后的 log 概率。这批里有手牌超过 8 张的局面时，选法那一维更长
    value: Tensor
    use: Tensor  # n × 2，用掉每种塔罗牌的 log 概率
    view: "View | None" = None  # 打完整对局时，价值按底注分开

    def joint(self):
        """整个动作的 log 概率，n × 438，最后 2 列是用塔罗牌。这批里有手牌超过 8 张的局面时，后面再接上多出来的选法，前面的编号不变，见 what。
        PPO 只对它算一次概率比。"""
        both = self.kind[..., None] + self.sub
        more = [stretch(both[..., N_SUB:], N_MORE).flatten(1)] if both.shape[-1] > N_SUB else []
        return torch.cat([both[..., :N_SUB].flatten(1), self.use, *more], 1)

    def top(self):
        return torch.cat([self.kind, self.use], 1)

    def entropy(self):
        """各层条件熵按到达概率加权。"""
        h = lambda x: -(x.exp() * x.clamp(min=-50)).sum(-1)
        return h(self.top()) + (self.kind.exp() * h(self.sub)).sum(-1)

    def greedy(self):
        """逐层取最大。kind 是 0 出牌、1 弃牌、2 和 3 用掉第几种塔罗牌（这时 sub 没有意义，目标另外挑）。"""
        kind = self.top().argmax(1)
        return kind, self.sub[torch.arange(len(kind)), kind.clamp(max=1)].argmax(1)


def together(parts):
    """按手牌张数分开算的几份输出，按原来的行拼回去。parts 是 [(第几行, Output)]，和 encoding.by_width 对应。"""
    if parts[0][0] is None:
        return parts[0][1]
    back, most = torch.cat([i for i, _ in parts]).argsort(), max(out.sub.shape[-1] for _, out in parts)
    outs = [out._replace(sub=stretch(out.sub, most)) for _, out in parts]
    return tree_map(lambda *xs: None if xs[0] is None else torch.cat(xs)[back], *outs)


ZOOM = 10  # 打法标记放大几倍再进第一层。这几列的权重从 0 长起，不放大时练了 12 次更新，换一种打法，选什么牌的机会还是一模一样


def zoomed(n, cols):
    """n 列输入各乘几倍：打法标记那几列乘 ZOOM，别的不变。"""
    x = torch.ones(n)
    x[cols] = ZOOM
    return x


class View(NamedTuple):
    """按底注分开的价值：打过第 1 到第 goal 个底注的 Boss 各有多大机会。带打法条件的网络最后多一列：这局结束时牌组会改到几成（见 plans.py）。"""

    chance: Tensor  # n × goal，已经打过的底注是 1
    logit: Tensor
    ahead: Tensor  # n × goal，还没打过的底注是 1，只有这些要学
    raw: Tensor  # 网络直接给出的数。除了“改到几成”那一列，和 logit 一样


class Foresight(nn.Module):
    """分底注的价值头。奖励曲线只在最后加权时用到：总价值 = Σ 打过每个底注的机会 × 打过它给的分，已经拿到的分也算在内。

    带打法条件时再估一样：最后改到几成 = 现在的几成 + 剩下的部分 × 网络估的比例。从现在的几成出发，拿一张改花色的牌，估价当场就涨。
    起初让网络从零估，练了 12 次更新还是平均说 29%、实际 12%，和真值的相关只有 0.01，改造奖励就传不到该拿的那一步。"""

    def __init__(self, n_in, d, goal, plans=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.ReLU(), nn.Linear(d, goal))
        self.register_buffer("worth", torch.zeros(goal))
        self.hope = nn.Linear(d, 1) if plans else None  # 牌组最后改到几成
        if plans:
            self.register_buffer("bonus", torch.zeros(()))  # 改满十成给多少分，只有指定了改造打法的局才算
            nn.init.zeros_(self.hope.weight), nn.init.constant_(self.hope.bias, -2.5)  # 剩下的部分大约还会改掉 8%

    def logits(self, x):
        h = self.net[1](self.net[0](x))
        return self.net[2](h) if self.hope is None else torch.cat([self.net[2](h), self.hope(h)], 1)

    def forward(self, x, ante, plan):
        return self.judge(self.logits(x), ante, plan)

    def judge(self, logit, ante, plan):
        """ante 是 n × 8，现在在第几底注那一列是 1；plan 照常打全是 0，指定的那种打法是 1 + 现在改到几成。返回总价值，以及按底注分开的估计。"""
        ahead, raw = ante.cumsum(1)[:, : len(self.worth)], logit
        if self.hope is not None:
            on = plan.sum(1)
            ahead = torch.cat([ahead, (on > 0).to(ahead.dtype)[:, None]], 1)
            now, more = (on - 1).clamp(0, 0.99), logit[:, -1]
            end = (now + (1 - now) * more.sigmoid()).log() - (1 - now).log() - nn.functional.logsigmoid(-more)  # 写成 logit，好和别的列用同一种损失
            logit = torch.cat([logit[:, :-1], end[:, None]], 1)
        chance = torch.where(ahead > 0, logit.sigmoid(), 1.0)
        value = chance[:, : len(self.worth)] @ self.worth
        if self.hope is not None:
            chance = torch.cat([chance[:, :-1], chance[:, -1:] * ahead[:, -1:]], 1)  # 照常打的局这一列是 0
            value = value + self.bonus * chance[:, -1]
        return value, View(chance, logit, ahead, raw)

    @torch.no_grad()
    def follow(self, old):
        """从旧的价值头（一个数，过第二底注的机会）起步：各底注的机会都随旧价值同升同降，只是越往后越低。
        这样一开始给塔罗牌挑目标的结果和旧策略完全一样，具体数值再由训练校准。"""
        self.net[0].load_state_dict(old[0].state_dict())
        self.net[2].weight.copy_(6 * old[2].weight.expand_as(self.net[2].weight))
        self.net[2].bias.copy_(6 * old[2].bias - 3 - 1.5 * (torch.arange(len(self.worth), device=self.worth.device) - 1))


class Mix(nn.Module):
    """一层注意力：每个东西看一遍其他所有东西，再更新自己。输出从 0 开始，所以刚加进来时不改变网络的行为。"""

    def __init__(self, d, heads=4):
        super().__init__()
        self.heads, self.norm, self.qkv, self.out = heads, nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.think = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
        for last in (self.out, self.think[-1]):
            nn.init.zeros_(last.weight), nn.init.zeros_(last.bias)

    def forward(self, x, on):
        """x：n × 个数 × d；on：n × 个数，哪些位置真的有东西。"""
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3 * self.heads, -1)).transpose(1, 2).chunk(3, 1)
        seen = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=on[:, None, None])
        x = x + self.out(seen.transpose(1, 2).flatten(2))
        return x + self.think(x)


class PlayNet(nn.Module):
    """d 是宽度，layers 是手牌之间（加上牌库、弃牌堆各一个汇总）的注意力层数。默认的 64 宽、没有注意力，约 14.5 万个参数。"""

    NEW = ("use.", "far.", "mix.", "zone")  # 加塔罗牌、打完整对局、加注意力时加的部分，旧策略里没有
    BLOCKS = {"trunk.0": lambda d: [d] * 6 + [GLOBAL_F], "kind.0": lambda d: [d] * 4, "use.0": lambda d: [d, USE_F], "value.0": lambda d: [d] * 5, "far.net.0": lambda d: [d] * 5}

    def __init__(self, d=64, goal=0, layers=0, plans=False):
        super().__init__()
        self.d = d
        self.mix = nn.ModuleList(Mix(d) for _ in range(layers))
        self.zone = nn.Parameter(torch.randn(3, d) / d**0.5) if layers else None  # 告诉注意力这张牌在手里、牌库还是弃牌堆
        self.far = Foresight(5 * d, d, goal, plans) if goal else None  # 有它就用它，下面的 value 只留着装旧策略
        self.register_buffer("zoom", zoomed(GLOBAL_F, PLAN_COLS), persistent=False)
        self.card = nn.Sequential(nn.Linear(CARD_F, d), nn.ReLU(), nn.Linear(d, d))
        self.trunk = nn.Sequential(nn.Linear(6 * d + GLOBAL_F, 2 * d), nn.ReLU(), nn.Linear(2 * d, d), nn.ReLU())
        # 候选头：选中的牌、留下的牌、局面、候选特征、动作类型。等价于先拼接再过线性层，但省去展开
        self.taken, self.kept = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.state, self.feat = nn.Linear(d, d), nn.Linear(CAND_F, d, bias=False)
        self.action_type = nn.Parameter(torch.randn(2, 1, d) / d**0.5)
        self.mid, self.sub = nn.Linear(d, d), nn.Linear(d, 1)
        self.kind = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.use = nn.Sequential(nn.Linear(d + USE_F, d), nn.ReLU(), nn.Linear(d, 1))
        self.reset_value()
        with torch.no_grad():
            glob = self.trunk[0].weight[:, 6 * d :]
            for unused in (glob[:, LEVEL_COLS], glob[:, OLD_GLOBAL_F:], self.feat.weight[:, OLD_CAND_F:], self.card[0].weight[:, OLD_CARD_F:]):
                unused.zero_()
            for last in (self.sub, self.kind[-1], self.use[-1]):  # 开局时接近均匀策略
                last.weight.mul_(0.01)
                last.bias.zero_()
            self.use[-1].bias.fill_(-1.5)  # 刚拿到塔罗牌时，每次决策约有 18% 的机会用掉，好让各种时机都试到

    def reset_value(self):
        """换任务时回报的含义变了，只重置价值头，策略保留。"""
        d = self.d
        self.value = nn.Sequential(nn.Linear(5 * d, d), nn.ReLU(), nn.Linear(d, 1)).to(self.sub.weight.device)

    def forward(self, x: Features) -> Output:
        w = width(x.cards)
        SUBS = GRID[w].subs
        cards = self.card(torch.cat([x.hand, CARDS[x.cards[:, w:]]], 1)) * (x.cards < PAD)[..., None]
        hand, *piles = cards.split([w, N_DECK, N_DECK], 1)
        counts = torch.stack([(z < PAD).sum(1) for z in x.cards.split([w, N_DECK, N_DECK], 1)], 1)[..., None]
        if self.mix:  # 手牌、整个牌库、整个弃牌堆，一共 10 样东西互相看
            zone = torch.cat([self.zone[:1].expand(w, -1), self.zone[1:]])
            tokens = start = torch.cat([hand, torch.stack([p.sum(1) for p in piles], 1) / counts[:, 1:].clamp(min=1)], 1) + zone
            there = torch.cat([x.cards[:, :w] < PAD, counts[:, 1:, 0] > 0], 1)
            for layer in self.mix:
                tokens = layer(tokens, there)
            hand = hand + (tokens - start)[:, :w] * there[:, :w, None]  # 注意力还没学到东西时，结果和没有它一样
        zones = torch.stack([hand.sum(1), *(p.sum(1) for p in piles)], 1)  # 手牌、未见、弃牌堆各自求和
        fixed = torch.tensor([8, 52, 52], device=hand.device)[:, None]
        z = self.trunk(torch.cat([(zones / fixed).flatten(1), (zones / counts.clamp(min=1)).flatten(1), x.glob * self.zoom], 1))

        sets = SUBS @ self.taken(hand) + (1 - SUBS) @ self.kept(hand) + self.state(z)[:, None]
        h = torch.relu(self.mid(torch.relu(sets[:, None] + self.feat(x.cand.float()) + self.action_type)))
        valid = x.valid[:, None] & torch.stack([torch.ones_like(x.can_discard), x.can_discard], 1)[..., None]
        sub = self.sub(h)[..., 0].masked_fill(~x.valid[:, None], BLOCKED).log_softmax(-1)

        # 类型头和价值头都看得到两类候选的汇总，“出还是弃”因此能比较具体机会
        weight = valid[..., None].float()
        mean = (h * weight).sum(2) / weight.sum(2).clamp(min=1)
        peak = (h * weight).amax(2)
        kinds = self.action_type[:, 0].expand(len(z), -1, -1)
        logits = self.kind(torch.cat([z[:, None].expand(-1, 2, -1), mean, peak, kinds], -1))[..., 0]
        logits = torch.stack([logits[:, 0], logits[:, 1].masked_fill(~x.can_discard, BLOCKED)], 1)
        whole, view = torch.cat([z, mean.flatten(1), peak.flatten(1)], 1), None
        if self.far:
            value, view = self.far(whole, x.glob[:, ANTE_COLS], x.glob[:, PLAN_COLS])
        else:
            value = self.value(whole)[:, 0]
        # 出牌和弃牌先归一，塔罗牌相对它们打分，所以加进来时不改变两者的比例
        score = self.use(torch.cat([z[:, None].expand(-1, x.use.shape[1], -1), x.use], -1))[..., 0]
        kind, use = torch.cat([logits.log_softmax(-1), score.masked_fill(~x.can_use, BLOCKED)], 1).log_softmax(-1).split([2, x.use.shape[1]], 1)
        return Output(kind, sub, value, use, view)


def shape(state):
    """存档里的网络多宽、分几个底注估价、几层注意力。"""
    return {
        "d": state["mid.weight" if "mid.weight" in state else "score.0.weight"].shape[0],
        "goal": len(state["far.worth"]) if "far.worth" in state else 0,
        "layers": len({name.split(".")[1] for name in state if name.startswith("mix.")}),
        "plans": "far.hope.weight" in state,
    }


def revive(cls, state):
    """按存档里的样子建网络，再装进去。存的是 Transformer 时，cls 仍写集合网络（PlayNet 或 ShopNet），返回对应的 Transformer。"""
    if "core.zone" in state:
        from . import former  # former 要用到这个文件，只能到这里才导入

        base = {name.removeprefix("base."): w for name, w in state.items() if name.startswith("base.")}
        cls, more = former.FORMER[cls], {**former.shape(state), "base": revive(cls, base) if base else None}
        return adopt(cls(**more).to(DEVICE), state)
    return adopt(cls(**shape(state)).to(DEVICE), state)


@torch.no_grad()
def widen(small, big):
    """把练好的小网络放进大网络，行为不变：旧神经元之间的连接照抄，新神经元到旧神经元的连接从 0 开始，由训练慢慢用起来。"""
    old, new = dict(small.named_parameters()), dict(big.named_parameters())
    for name, w in new.items():
        if name not in old:
            assert name.startswith(("mix.", "zone")), name
            continue
        o, layer = old[name], name.rsplit(".", 1)[0]
        if o.dim() < 2 or name == "action_type":  # 偏置、动作类型的向量：前面照抄。新神经元的偏置保持随机
            w[..., : o.shape[-1]] = o
            continue
        blocks = big.BLOCKS.get(layer, lambda d: [w.shape[1] if d == big.d else o.shape[1]])  # 输入是几段拼起来的，每段各自对齐
        at_new, at_old = 0, 0
        w[: len(o)] = 0
        for n, m in zip(blocks(big.d), blocks(small.d)):
            w[: len(o), at_new : at_new + m] = o[:, at_old : at_old + m]
            at_new, at_old = at_new + n, at_old + m
        assert (at_new, at_old) == (w.shape[1], o.shape[1]), name
    for name, x in big.named_buffers():
        x.copy_(dict(small.named_buffers())[name])
    return big


def adopt(net, state):
    """装入策略。输入列较少的旧策略，给后来加的列补 0：旧列都排在前面，对旧局面的输出不变。
    net.NEW 里的部分旧策略没有，保持刚初始化的样子。"""
    full = {}
    for name, now in net.state_dict().items():
        if name not in state and name.startswith(getattr(net, "NEW", ())):
            full[name] = now
            continue
        w = state[name]
        if w.shape != now.shape:
            assert w.shape[0] == now.shape[0] and w.shape[1] < now.shape[1], name
            w = torch.cat([w, w.new_zeros(len(w), now.shape[1] - w.shape[1])], 1)
        full[name] = w
    net.load_state_dict(full)
    if net.far and not any(name.startswith("far.") for name in state):
        net.far.follow(net.value)
    return net
