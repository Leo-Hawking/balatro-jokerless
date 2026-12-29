"""专门估价的网络，和打牌的网络分开。

打牌的网络自己也有价值头，但每批牌局只看几遍就扔掉，等于只记得最近几千局。一处小改动（多一张红桃、多一张玻璃）只差零点零几个底注，
一局结果的起伏却有两个底注，几千局根本看不出来（考试见 exam.py）。所以另外养一对只管估价的网络：留住最近很多次更新的牌局，反复练。
打牌的网络学习时，每一步赚了还是亏了改由它来算；它不选动作，练得再狠也不会把打法练坏。
"""

import torch

from .encoding import DEVICE
from .former import FORMER
from .models import widen
from .ppo import judge, think
from .shopnet import Visit
from .tarot import Packed

ROOM = 24  # 商店里一个选项最多有几列不是 0


def grown(name, net):
    """从现有的网络接着练。数字是宽度；former3x128 是在它上面接一个 3 层、每个词元 128 宽的 Transformer，刚接上时估价不变。"""
    if name.startswith("former"):
        layers, token = map(int, name.removeprefix("former").split("x"))
        return FORMER[type(net)](token, len(net.far.worth), layers, base=net).to(DEVICE)
    return net if int(name) == net.d else widen(net, type(net)(int(name), len(net.far.worth)).to(DEVICE))


class Shelf:
    """留着的局面，一直放在显存里，满了就盖掉最旧的。商店的选项只记不是 0 的那几列。"""

    def __init__(self, side, room):
        self.side, self.room, self.n, self.at, self.fields = side, room, 0, 0, None

    def pack(self, x):
        if self.side == "play":
            x = x.wide()
            return [x.cards, x.nums, x.use.half(), x.can_use, x.maybe]
        value, column = x.item.abs().topk(ROOM, -1)
        assert not (value[..., -1] > 0).any(), "商店选项里不是 0 的列比 ROOM 多"
        return [x.glob.half(), column.byte(), x.item.gather(-1, column).half(), x.valid, x.cards]

    def put(self, x, y):
        new = [*self.pack(x), y.byte()]
        if self.fields is None:
            self.fields = [None if f is None else f.new_empty((self.room, *f.shape[1:])) for f in new]
        for i in torch.arange(len(y), device=DEVICE).split(self.room):
            to = (self.at + torch.arange(len(i), device=DEVICE)) % self.room
            for whole, part in zip(self.fields, new):
                if whole is not None:
                    whole[to] = part[i]
            self.at = (self.at + len(i)) % self.room
            self.n = min(self.room, self.n + len(i))

    def take(self, i):
        *x, y = (None if f is None else f[i] for f in self.fields)
        if self.side == "play":
            cards, nums, use, can, maybe = x
            return Packed(cards, nums, use.float(), can, maybe), y.float()
        glob, column, value, valid, cards = x
        item = torch.zeros(*valid.shape, self.width, device=DEVICE).scatter_(-1, column.long(), value.float())
        return Visit(glob.float(), item, valid, cards), y.float()


class Critic:
    """两方各一个估价的网络。每次更新：先用 value 给这批局面估价，再 keep 存下一部分，最后 learn 练一会儿。"""

    def __init__(self, play, shop, name="64", room=150_000, rate=1e-3, share=8):
        """name 见 grown；room 是每一方留几个局面；share 是每局每一方留几个。"""
        self.nets = {"play": grown(name, play), "shop": grown(name, shop)}
        self.share, self.shelves = share, {side: Shelf(side, room) for side in self.nets}
        self.opts = {side: torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.01, fused=DEVICE.type == "cuda") for side, net in self.nets.items()}

    @torch.no_grad()
    def value(self, side, x, size=1024):
        """每个局面打过第 1 到第 8 底注的机会。"""
        parts = (type(x)(*(None if f is None else f[i : i + size] for f in x)) for i in range(0, len(x[0]), size))
        return torch.cat([think(b, self.nets[side]).view.chance for b in parts])

    @torch.no_grad()
    def keep(self, side, x, who, outcome, done):
        """who 是每个局面属于哪一局，outcome 是每局打过了哪些底注，done 标出已经打完的局（没打完的不知道结果，不留）。"""
        who = torch.from_numpy(who).to(DEVICE)
        many = torch.bincount(who, minlength=len(outcome)).float()
        on = (torch.rand(len(who), device=DEVICE) < self.share / many[who]) & torch.from_numpy(done).to(DEVICE)[who]
        i = on.nonzero()[:, 0]
        self.shelves[side].width = x.item.shape[-1] if side == "shop" else 0
        self.shelves[side].put(type(x)(*(None if f is None else f[i] for f in x)), torch.from_numpy(outcome).to(DEVICE)[who[i]])

    def learn(self, side, steps, batch=1024, rate=None):
        """从留着的局面里随机抽，练 steps 小批。返回平均误差。"""
        net, opt, shelf, wrong = self.nets[side], self.opts[side], self.shelves[side], 0.0
        for group in opt.param_groups:
            group["lr"] = rate or group["lr"]
        for _ in range(steps):
            x, y = shelf.take(torch.randint(shelf.n, (batch,), device=DEVICE))
            loss = judge(think(x, net), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            wrong += loss.detach()
        return float(wrong) / max(steps, 1)
