"""Play 的 actor-critic（training-plan 01、02）：先选出牌还是弃牌，再在 218 种选牌里选一种。"""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .encoding import CARDS, LEVEL_COLS, N_DECK, N_HAND, OLD_CAND_F, OLD_CARD_F, OLD_GLOBAL_F, PAD, SUBS, Features

CAND_F, GLOBAL_F, CARD_F = 50, 119, CARDS.shape[1]
BLOCKED = -1e9


class Output(NamedTuple):
    kind: Tensor  # n × 2，log 概率
    sub: Tensor  # n × 2 × 218，给定动作类型后的 log 概率
    value: Tensor

    def joint(self):
        """整个动作的 log 概率，n × 436。PPO 只对它算一次概率比。"""
        return (self.kind[..., None] + self.sub).flatten(1)

    def entropy(self):
        """各层条件熵按到达概率加权。"""
        h = lambda x: -(x.exp() * x.clamp(min=-50)).sum(-1)
        return h(self.kind) + (self.kind.exp() * h(self.sub)).sum(-1)

    def greedy(self):
        """逐层取最大。"""
        kind = self.kind.argmax(1)
        return kind, self.sub[torch.arange(len(kind)), kind].argmax(1)


class PlayNet(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.d = d
        self.card = nn.Sequential(nn.Linear(CARD_F, d), nn.ReLU(), nn.Linear(d, d))
        self.trunk = nn.Sequential(nn.Linear(6 * d + GLOBAL_F, 2 * d), nn.ReLU(), nn.Linear(2 * d, d), nn.ReLU())
        # 候选头：选中的牌、留下的牌、局面、候选特征、动作类型。等价于先拼接再过线性层，但省去展开
        self.taken, self.kept = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.state, self.feat = nn.Linear(d, d), nn.Linear(CAND_F, d, bias=False)
        self.action_type = nn.Parameter(torch.randn(2, 1, d) / d**0.5)
        self.mid, self.sub = nn.Linear(d, d), nn.Linear(d, 1)
        self.kind = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.reset_value()
        with torch.no_grad():
            glob = self.trunk[0].weight[:, 6 * d :]
            for unused in (glob[:, LEVEL_COLS], glob[:, OLD_GLOBAL_F:], self.feat.weight[:, OLD_CAND_F:], self.card[0].weight[:, OLD_CARD_F:]):
                unused.zero_()
            for last in (self.sub, self.kind[-1]):  # 开局时接近均匀策略
                last.weight.mul_(0.01)
                last.bias.zero_()

    def reset_value(self):
        """换任务时回报的含义变了，只重置价值头，策略保留。"""
        d = self.d
        self.value = nn.Sequential(nn.Linear(5 * d, d), nn.ReLU(), nn.Linear(d, 1)).to(self.sub.weight.device)

    def forward(self, x: Features) -> Output:
        cards = self.card(CARDS[x.cards]) * (x.cards < PAD)[..., None]
        hand, *piles = cards.split([N_HAND, N_DECK, N_DECK], 1)
        zones = torch.stack([hand.sum(1), *(p.sum(1) for p in piles)], 1)  # 手牌、未见、弃牌堆各自求和
        counts = torch.stack([(z < PAD).sum(1) for z in x.cards.split([N_HAND, N_DECK, N_DECK], 1)], 1)[..., None]
        fixed = torch.tensor([8, 52, 52], device=hand.device)[:, None]
        z = self.trunk(torch.cat([(zones / fixed).flatten(1), (zones / counts.clamp(min=1)).flatten(1), x.glob], 1))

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
        value = self.value(torch.cat([z, mean.flatten(1), peak.flatten(1)], 1))[:, 0]
        return Output(logits.log_softmax(-1), sub, value)


def adopt(net, state):
    """装入策略。输入列较少的旧策略，给后来加的列补 0：旧列都排在前面，对旧局面的输出不变。"""
    full = {}
    for name, now in net.state_dict().items():
        w = state[name]
        if w.shape != now.shape:
            assert w.shape[0] == now.shape[0] and w.shape[1] < now.shape[1], name
            w = torch.cat([w, w.new_zeros(len(w), now.shape[1] - w.shape[1])], 1)
        full[name] = w
    net.load_state_dict(full)
    return net
