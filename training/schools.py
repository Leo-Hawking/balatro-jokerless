"""把几个流派合成一个策略：每个局面，每个流派各估一次“照我的打法走下去能走多远”，谁估得高就照谁的打法走这一步。

每个流派都是一对单独练出来的网络（出牌、商店），价值头估的是“照自己的打法接着打”的机会。所以选估价最高的那个，等于每一步都在问：从这里起，走哪条路最好。
估得准的话，合起来不会比任何一个流派差：每一步选当下最好的路，路上还能再换（Barreto 等，2017，推广的策略改进）。估得不准就没有这个保证，差多少看误差有多大。
"""

import torch
from torch import nn
from torch.utils._pytree import tree_map

from .encoding import H
from .replay import network, store
from .runner import PLANET_HAND
from .shopnet import KINDS
from .vote import Vote

# 流派 → 商店里不给的星球牌。练的时候不给，合起来以后这个流派拿主意时也不给，不然它会碰到没见过的选项
SCHOOLS = {"main": (), "flush": ("c_saturn",), "same": ("c_saturn", "c_jupiter")}


class Barred(nn.Module):
    """商店网络外面套一层：这几张星球牌当成没有。天体包里全是不给的，就照常挑一张（和 shopnet.choices 的规矩一样）。"""

    def __init__(self, net, ban):
        super().__init__()
        self.net, self.cols = net, [len(KINDS) + H[PLANET_HAND[k]] for k in ban]

    def forward(self, x):
        take = x.item[..., KINDS["buy_and_use"]] + x.item[..., KINDS["pick"]] > 0
        valid = x.valid & ~(take & (x.item[..., self.cols].sum(-1) > 0))
        valid = torch.where(valid.any(1, keepdim=True), valid, x.valid)
        return self.net(x._replace(valid=valid, item=x.item * valid[..., None]))


class Router(nn.Module):
    """几个流派当成一个用。lead 是别的流派要比第一个（主力流派）多估多少才轮到它，免得一点点估价误差就换来换去。"""

    def __init__(self, nets, lead=0.0):
        super().__init__()
        self.nets, self.lead = nn.ModuleList(nets), lead

    def forward(self, *x):
        outs = [net(*x) for net in self.nets]
        worth = torch.stack([out.value for out in outs])
        worth[1:] -= self.lead
        who = worth.argmax(0)
        row = torch.arange(len(who), device=who.device)
        return tree_map(lambda *xs: None if xs[0] is None else torch.stack(xs)[who, row], *outs)


def pair(run, school="main"):
    """一次运行 → (出牌网络, 商店网络)，商店按这个流派的规矩少给几样。run 也可以是几次运行，一起投票。"""
    runs = [run] if isinstance(run, str) else run
    shops = [store(r, raw=True) for r in runs]
    if SCHOOLS[school]:
        shops = [Barred(s, SCHOOLS[school]) for s in shops]
    plays = [network(r) for r in runs]
    return (plays[0], shops[0]) if isinstance(run, str) else (Vote(plays).eval(), Vote(shops).eval())


def joined(runs, lead=0.0):
    """{流派: 运行名或几个运行名} → 合起来的一对网络。第一个是主力流派。"""
    both = [pair(run, school) for school, run in runs.items()]
    return tuple(Router(nets, lead).eval() for nets in zip(*both))
