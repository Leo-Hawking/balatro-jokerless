"""Transformer 版的两个网络。整副牌每张一个词元，手牌、局面、塔罗牌、货架上的东西也各是一个，互相看几层以后再给每个动作打分。

和集合网络（models.PlayNet、shopnet.ShopNet）的差别：集合网络先把所有牌加起来，只看总和，商店网络更是只看到各花色、各点数、各种强化分别有几张。
“玻璃牌在不在主花色里”“蓝封是不是多余的那几张”这类牌和牌之间的关系，在加总时就丢了。这里每样东西都能直接去看每一张牌。

base 是练好的集合网络。给了它，输出就是“旧网络的打分 + 这里的修正”。修正从 0 开始，所以刚接上时行为完全不变，之后两边一起练。
修正用半精度算，再编译（ppo.think），比全精度逐步算快 4 倍。
"""

import torch
from torch import nn

from .encoding import ANTE_COLS, CARDS, DEVICE, GRID, N_DECK, PAD, USE_F, Features, width
from .models import BLOCKED, CAND_F, CARD_F, GLOBAL_F, PLAN_COLS, Foresight, Output, PlayNet
from .shopnet import ANTE_COLS as SHOP_ANTE_COLS
from .shopnet import PLAN_COLS as SHOP_PLAN_COLS
from .shopnet import GLOB_F, ITEM_F, N_CHOICES, Choice, ShopNet, Visit

N_SPARE = 4  # 空白词元，留给网络自己记“整副牌是什么样”


def half():
    """这里面的矩阵乘法用半精度。没有显卡时照常用全精度。"""
    return torch.autocast(DEVICE.type, torch.bfloat16, enabled=DEVICE.type == "cuda")


def mlp(n_in, d, n_out):
    return nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, n_out))


class Look(nn.Module):
    """一层注意力。x 是会更新的词元，deck 是整副牌：只给 x 看，自己不更新，这样算量只有三分之一。full=True 时牌也放进 x 里一起更新。"""

    def __init__(self, d, heads, full):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(d)
        self.ask, self.tell, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.deck = None if full else nn.Linear(d, 2 * d)
        self.think = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, deck, on):
        """on：n × (x 的个数 + 牌数)，哪些位置真的有东西。"""
        y = self.norm(x)
        seen = self.tell(y) if deck is None else torch.cat([self.tell(y), self.deck(deck)], 1)
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = map(split, seen.chunk(2, -1))
        got = nn.functional.scaled_dot_product_attention(split(self.ask(y)), k, v, attn_mask=on[:, None, None])
        x = x + self.out(got.transpose(1, 2).flatten(2))
        return x + self.think(x)


class Core(nn.Module):
    """词元之间互相看 layers 层。things 是局面、手牌、货架上的东西这些会更新的词元，cards 是整副牌的编号。"""

    def __init__(self, d, layers, heads=4, full=False):
        super().__init__()
        self.full = full
        self.card, self.zone = mlp(CARD_F, d, d), nn.Parameter(torch.randn(3, d) / d**0.5)  # 在手里、没见过、弃掉了
        self.spare = nn.Parameter(torch.randn(N_SPARE, d) / d**0.5)
        self.layers, self.norm = nn.ModuleList(Look(d, heads, full) for _ in range(layers)), nn.LayerNorm(d)

    def forward(self, things, there, cards, gone):
        """返回更新后的 things 和空白词元的平均。there：things 里哪些真的有；gone：哪些牌已经弃掉了。"""
        n, spare = len(things), self.spare.expand(len(things), -1, -1)
        deck, on = self.card(CARDS[cards]) + torch.where(gone[..., None], self.zone[2], self.zone[1]), cards < PAD  # 不写成 zone[编号]，那样求导很慢
        x = torch.cat([things, spare], 1)
        on = torch.cat([there, there.new_ones(n, N_SPARE), on], 1)
        if self.full:
            x, deck = torch.cat([x, deck], 1), None
        for layer in self.layers:
            x = layer(x, deck, on)
        x = self.norm(x)
        return x[:, : things.shape[1]], x[:, things.shape[1] : things.shape[1] + N_SPARE].mean(1)


def value_only(net, name):
    """策略要保持不动时，这个参数能不能练：价值头总能练；修正还全是 0 的时候，除了打分的部分都能练，改了也不影响选动作。"""
    if name.startswith(("far.", "base.far.")):
        return True
    fresh = not any(net.get_submodule(last).weight.any() for last in net.LAST if not last.startswith("far."))
    return fresh and not name.startswith((*net.ACTOR, "base."))


def start_from(net, base):
    """有 base 时，几个打分头的最后一层从 0 开始。"""
    for last in [*map(net.get_submodule, net.LAST), *([net.far.hope] if net.far.hope else [])]:
        with torch.no_grad():
            last.weight.mul_(0.0 if base else 0.01)
            last.bias.zero_()


class PlayFormer(nn.Module):
    """出牌一方。输入和 PlayNet 一样。"""

    LAST = ("sub", "kind.2", "use.2", "far.net.2")
    ACTOR = ("taken.", "kept.", "around.", "feat.", "action_type", "mid.", "sub.", "kind.", "use.")  # 只影响选动作的部分

    def __init__(self, d=128, goal=8, layers=3, base=None, full=False, plans=False):
        super().__init__()
        self.d, c = d, d // 2
        self.base = base
        self.core, self.state, self.tarot = Core(d, layers, full=full), mlp(GLOBAL_F, 2 * d, d), nn.Linear(USE_F, d)
        self.taken, self.kept, self.around, self.feat = nn.Linear(d, c, bias=False), nn.Linear(d, c, bias=False), nn.Linear(2 * d, c), nn.Linear(CAND_F, c, bias=False)
        self.action_type = nn.Parameter(torch.randn(2, 1, c) / c**0.5)
        self.mid, self.sub = nn.Linear(c, c), nn.Linear(c, 1)
        self.kind, self.use = mlp(2 * d + 3 * c, d, 1), mlp(3 * d, d, 1)
        self.far = Foresight(2 * d + 4 * c, d, goal, plans)
        start_from(self, base)

    @half()
    def fixes(self, x):
        """各种打分要在旧网络上改多少：选哪几张、出还是弃、用不用塔罗牌、过每个底注的机会。"""
        w = width(x.cards)
        SUBS, (hand, unseen, gone) = GRID[w].subs, x.cards.split([w, N_DECK, N_DECK], 1)
        ours = self.core.card(x.hand) + self.core.zone[0]
        things = torch.cat([self.state(x.glob)[:, None], ours, self.tarot(x.use)], 1)
        there = torch.cat([hand.new_ones(len(hand), 1) > 0, hand < PAD, x.can_use], 1)
        # 没见过的从左排，弃掉的从右排。两样加起来不超过整副牌的张数，不会撞上
        seen, whole = self.core(things, there, torch.where(unseen < PAD, unseen, gone.flip(1)), unseen == PAD)
        z, ours, tarots = torch.cat([seen[:, 0], whole], 1), seen[:, 1 : 1 + w] * there[:, 1 : 1 + w, None], seen[:, 1 + w :]

        sets = SUBS @ self.taken(ours) + (1 - SUBS) @ self.kept(ours) + self.around(z)[:, None]
        h = torch.relu(self.mid(torch.relu(sets[:, None] + self.feat(x.cand.float()) + self.action_type)))
        valid = x.valid[:, None] & torch.stack([torch.ones_like(x.can_discard), x.can_discard], 1)[..., None]
        weight = valid[..., None].float()
        mean, peak = (h * weight).sum(2) / weight.sum(2).clamp(min=1), (h * weight).amax(2)
        kinds = self.kind(torch.cat([z[:, None].expand(-1, 2, -1), mean, peak, self.action_type[:, 0].expand(len(z), -1, -1)], -1))[..., 0]
        use = self.use(torch.cat([z[:, None].expand(-1, tarots.shape[1], -1), tarots], -1))[..., 0]
        return self.sub(h)[..., 0], kinds, use, self.far.logits(torch.cat([z, mean.flatten(1), peak.flatten(1)], 1))

    def forward(self, x: Features, fixes=None) -> Output:
        """fixes 是编译过的走法已经算好的修正，见 ppo.think。"""
        sub, kinds, use, far = (f.float() for f in fixes or self.fixes(x))
        old = self.base(x) if self.base else None
        sub = (sub + (old.sub if old else 0)).masked_fill(~x.valid[:, None], BLOCKED).log_softmax(-1)
        kinds = torch.stack([kinds[:, 0], kinds[:, 1].masked_fill(~x.can_discard, BLOCKED)], 1) + (old.kind if old else 0)
        use = use.masked_fill(~x.can_use, BLOCKED) + (old.use if old else 0)
        kind, use = torch.cat([kinds, use], 1).log_softmax(-1).split([2, use.shape[1]], 1)
        value, view = self.far.judge(far + (old.view.raw if old else 0), x.glob[:, ANTE_COLS], x.glob[:, PLAN_COLS])
        return Output(kind, sub, value, use, view)


class ShopFormer(nn.Module):
    """商店一方。输入和 ShopNet 一样，另外还看得到整副牌的每一张。"""

    LAST = ("score.2", "far.net.2")
    ACTOR = ("score.",)

    def __init__(self, d=128, goal=8, layers=3, base=None, full=False, plans=False):
        super().__init__()
        self.d, self.base = d, base
        self.core, self.state, self.item = Core(d, layers, full=full), mlp(GLOB_F, 2 * d, d), mlp(ITEM_F, d, d)
        self.score, self.far = mlp(3 * d, d, 1), Foresight(2 * d, d, goal, plans)
        start_from(self, base)

    @half()
    def fixes(self, x):
        things = torch.cat([self.state(x.glob)[:, None], self.item(x.item)], 1)
        there = torch.cat([x.valid.new_ones(len(x.valid), 1), x.valid], 1)
        cards = x.cards.long()
        seen, whole = self.core(things, there, cards, torch.zeros_like(x.cards, dtype=torch.bool))
        z = torch.cat([seen[:, 0], whole], 1)
        return self.score(torch.cat([seen[:, 1:], z[:, None].expand(-1, N_CHOICES, -1)], -1))[..., 0], self.far.logits(z)

    def forward(self, x: Visit, fixes=None) -> Choice:
        score, far = (f.float() for f in fixes or self.fixes(x))
        old = self.base(x) if self.base else None
        logp = (score + (old.logp if old else 0)).masked_fill(~x.valid, BLOCKED).log_softmax(-1)
        return Choice(logp, *self.far.judge(far + (old.view.raw if old else 0), x.glob[:, SHOP_ANTE_COLS], x.glob[:, SHOP_PLAN_COLS]))


FORMER = {PlayNet: PlayFormer, ShopNet: ShopFormer}


def shape(state):
    """存档里的 Transformer 多宽、几层、估几个底注、牌要不要互相看。"""
    layers = {name.split(".")[2] for name in state if name.startswith("core.layers.")}
    return {"d": state["core.zone"].shape[1], "goal": len(state["far.worth"]), "layers": len(layers), "full": "core.layers.0.deck.weight" not in state, "plans": "far.hope.weight" in state}
