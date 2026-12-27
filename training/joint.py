"""出牌和商店一起训练：每局从第一底注开始，打到第二底注的 Boss，两个网络同时更新，都不冻结。

    python -m training.joint --start A2-Ws8-s2-bigsaved --seed 30 --updates 40 --tag mine   # 约 4 分钟
    python -m training.joint --practice 0 --games 900 --tag nopractice …                    # 不做 Boss 练习
    python -m training.joint --start J-Ws2s11long-s31-final --tarot 1 --seed 41 …           # 从联合训练的策略接着练，加上塔罗牌

每次更新打完一批完整对局：
- 新局 games 局，全部决策由两个网络自己做，出牌一方和商店一方的样本都从这里来。
- Boss 练习 practice 场：从训练中自己走到第二底注 Boss 门口的局面里抽一个，换一个 Boss 再打，只产生出牌样本。
  胜负越难料的 Boss 抽得越多（权重 p(1-p)+0.02，p 是近期通过率），因为稳赢和必输的战斗学不到东西。
两方奖励相同：打过第二底注的 Boss 得 1，其余都是 0。存钱、买东西、刷新本身都不给分。

加上塔罗牌以后（--tarot 1）：商店能买塔罗牌留着、开塔罗包、当场用掉或卖掉；战斗中每次决策都可以先用掉一张。
什么时候用、用哪张由策略学；用在哪几张牌上由出牌网络的价值头往后看一步挑，训练时带一点随机（heat）。

打完整对局（--goal 8）：每打过一个底注的 Boss 给一次分，各给多少由 --curve 定，合计是 1。价值头改成分别估计过每个底注的机会。
    python -m training.joint --start T-J33-s43-main --tarot 1 --goal 8 --curve line2 --warm 3 --practice 0 --seed 51 …
加上标准包以后（--standard 1）：商店能开标准包，从里面挑游戏牌加进牌组，也可以都不要。
加上幻灵包以后（--spectral 1）：商店能开幻灵包。要选目标的幻灵牌用在哪张手牌上，也由出牌网络的价值头挑，见 spectral.py。
--recipe 2 白送的牌组里多一种“强牌”（一张叠好几种强化，再复制几张），强化一半时候只放在一类牌上。3 再多送一两张死神，学着拿它抄强牌。
--soft 0.5 开头把策略压平，让练熟的动作让出一点机会，从来不试的动作（弃牌找蓝封、开局开标准包）才会试到。
--teach 20 开头 20 次更新跟着手写规则学，见 dig.py。--topic blue 教怎么用蓝封：主力牌型的最后一击准备好以后，先不过关，弃牌、再拿多余的出牌换牌，
  把蓝封找进手里；--topic copy 教怎么用死神：留着它，等叠了几种强化的强牌、带蓝封的牌进了手，马上拿它去抄；--topic both 两招都教。
  力度逐步减到 0，之后留不留由输赢决定。规则没有意见的局面同时按住，照原来的打法来，免得这一招漏过去，见 lesson。
--gift 200 每次更新另外打 200 局开局白送一副改过的牌组的完整对局，让价值头见过各种牌组，见 decks.py。
早期很少有局能走到后面的底注，有两种办法多要一些后面的样本：
--deep 200 每次更新另外从自己走到过的第 3 底注以后的开头接着打 200 局，换一副没见过的后续；
--easy 100 每次更新另外打 100 局目标分调低的完整对局，倍数在 ease 到 1 之间随机，网络看得到倍数。
"""

import argparse
import json
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from balatro_rl import Env

from . import splits
from .ante_one import code_version
from .ante_two import DATA, snapshot
from .crew import Crew, Squad, contest, drive
from .decks import random_start
from .dig import DEATH, advise, copying, sight
from .encoding import BOSS_ANTE, DEVICE, N_SUB, Raw
from .evaluate import COUNTS, antes, greedy, run, summary2
from .former import FORMER
from .models import PlayNet, adopt, revive, widen
from .ppo import clock, pick, ratio_error, think, update
from .rewards import worths
from .runner import Game, entry_name
from .shopnet import GAIN_COL, PRICE_COL, ShopNet, shopping
from .tarot import decide, options

BOSSES = [b for b, ante in BOSS_ANTE.items() if ante <= 2]  # 第二底注会遇到的 18 种


@dataclass(frozen=True)
class Config:
    start: str = "A2-Ws7warm50k-s14-long"  # 从哪次训练的最终策略接着练。那次没有商店网络的话，商店从头学
    seed: int = 21
    tag: str = ""
    dev: str = "main"  # 最后一次评估用的清单：main 4,096 局，pilot 2,048 局。中途都用 pilot
    updates: int = 100
    check: int = 10  # 每隔几次更新评估一次
    games: int = 600  # 每次更新的新局数
    practice: int = 1200  # 每次更新的 Boss 练习场数
    lr: float = 3e-3
    epochs: int = 2
    minibatch: int = 1024
    shop_lr: float = 3e-3
    shop_epochs: int = 4
    shop_minibatch: int = 512
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad: float = 0.5
    lam: float = 0.95
    tarot: int = 0  # 1 是加上塔罗牌
    standard: int = 0  # 1 是再加上标准包，要和 --tarot 1 一起用
    spectral: int = 0  # 1 是再加上幻灵包，要和 --standard 1 一起用
    heat: float = 0.01  # 训练时挑塔罗牌目标的随机程度，见 tarot.search
    goal: int = 2  # 打到第几底注为止
    curve: str = "last"  # 打过每个底注各给多少分，见 rewards.worths
    warm: int = 0  # 开头几次更新只校准价值头，策略不动
    ramp: int = 0  # 策略开始动以后，学习率用几次更新爬到全速。大网络一上来就全速会把策略练坏
    easy: int = 0  # 每次更新另外打多少局目标分调低的对局
    ease: float = 0.05  # 目标分最低调到几成。之后自动调，让这些局有一成到两成通关
    deep: int = 0  # 每次更新另外从第 3 底注以后的开头接着打多少局
    gift: int = 0  # 每次更新另外打多少局开局白送一副随机改过的牌组的
    recipe: int = 1  # 白送的牌组按哪种配方改，见 decks.py
    soft: float = 1.0  # 开头把两个网络的打分压平到几成，练熟的动作让出一点机会，从来不试的动作才会试到。1 是不动
    teach: int = 0  # 策略开始动以后，用几次更新跟着手写规则学，力度从 1 减到 0，见 dig.py
    topic: str = "blue"  # 教哪一招：blue 是找蓝封，copy 是拿死神抄强牌，both 是两招都教
    width: int = 0  # 网络宽度，0 是和起点一样（64）。加宽和加注意力都不改变起点的行为，见 models.widen
    layers: int = 0  # 在起点上加几层注意力
    former: int = 0  # 在起点上接一个几层的 Transformer，整副牌每张一个词元，见 former.py。刚接上时行为不变
    token: int = 128  # Transformer 每个词元多宽
    former_lr: float = 6e-4  # Transformer 那部分的学习率
    crew: int = 6  # 分给几个进程推进对局，只影响快慢。Boss 练习和从半路接着打要留环境副本，那时不分
    flow: int = 0  # 一直保持多少局同时在打，打完一局补一局，没打完的下次更新接着打，快很多。0 是每次更新从头打完一批

    @property
    def goods(self):
        """商店开放到哪一类，见 shopnet。"""
        assert self.tarot >= self.standard >= self.spectral, "要按塔罗牌、标准包、幻灵包的顺序一样样加"
        return self.tarot + self.standard + self.spectral

    @property
    def name(self):
        short = self.start.removeprefix("A2-").replace("-", "")
        if self.start.startswith(("J-", "T-", "T8-")):  # 只留训练种子，免得名字越接越长
            short = self.start.split("-")[0] + self.start.split("-s")[-1].split("-")[0]
        return "-".join(x for x in ("T8" if self.goal == 8 else "T" if self.tarot else "J", short, f"s{self.seed}", self.tag) if x)


def credit(who, value, outcome, lam, waiting=None):
    """每一方只看自己的决策：同一局里相邻两次本方决策首尾相接，最后一次拿到整局结果。返回优势（γ=1）。

    who[t] 是第 t 个时刻做决策的局号；value 按同样的顺序排成一列；outcome 是每局的结果。
    两者都可以多一维（各底注分开），每一列单独算。
    waiting 标出还没打完的局：它这一批里最后一次决策的价值就当作后续，那一次本身没有后续可比，优势是 0。
    """
    after, acc = np.array(outcome, np.float32), np.zeros(np.shape(outcome), np.float32)
    adv, end, open_ = np.empty(np.shape(value), np.float32), len(value), np.zeros(len(outcome), bool) if waiting is None else np.array(waiting)
    for games in reversed(who):
        rows = slice(end - len(games), end)
        end -= len(games)
        if (last := open_[games]).any():
            after[games[last]], open_[games[last]] = value[rows][last], False
        acc[games] = after[games] - value[rows] + lam * acc[games]
        adv[rows], after[games] = acc[games], value[rows]
    return adv


class Track:
    """一方的样本，按时间顺序追加。预留一整块显存反复用。"""

    def __init__(self, room):
        self.room, self.store = room, None
        self.clear()

    def clear(self):
        self.n, self.who, self.rows = 0, [], []

    def add(self, x, out, who, free):
        joint = out.joint()
        act = torch.multinomial(joint.exp(), 1)[:, 0]
        end = self.n + len(who)
        if self.store is None or end > self.room:
            self.room = max(self.room, int(end * 1.3))
            old, self.store = self.store, type(x)(*(f.new_empty((self.room, *f.shape[1:])) for f in x))
            for whole, part in zip(self.store, old or ()):
                whole[: self.n] = part[: self.n]
        for whole, part in zip(self.store, x):
            whole[self.n : end] = part
        self.n = end
        self.who.append(np.array(who))
        self.rows.append((act, joint.gather(1, act[:, None])[:, 0], out.view.chance if out.view else out.value, free))
        return act

    def batch(self, outcome, lam, worth=None, waiting=None):
        """outcome 是每局的结果；各底注分开时是 局数 × 底注，worth 是打过每个底注给的分。waiting 标出还没打完的局，见 credit。"""
        act, logp, value, free = (torch.cat(c) for c in zip(*self.rows))
        adv = torch.from_numpy(credit(self.who, value.cpu().numpy(), outcome, lam, waiting)).to(DEVICE)
        if waiting is not None:  # 没有后续可比的那一次不进策略损失
            who = np.concatenate(self.who)
            last = len(who) - 1 - np.unique(who[::-1], return_index=True)[1]
            free = free.clone()
            free[torch.from_numpy(last[np.asarray(waiting)[who[last]]]).to(DEVICE)] = 0.0
        x = type(self.store)(*(f[: self.n] for f in self.store))
        total = adv if worth is None else adv @ worth
        return {"x": x, "act": act, "logp": logp, "adv": total, "ret": adv + value, "value": value, "free": free}


@torch.no_grad()
def rollout(play, shop, games, plays, visits, goods=0, heat=0.0, goal=2):
    """把一批对局打到第 goal 个底注，两个网络都按概率抽样。样本追加到 plays、visits，返回每局打过了第几底注的 Boss。
    games 是一批对局，或者已经开好局的 Crew（几个进程分头推进，结果一样）。"""
    squad = games if isinstance(games, Crew) else Squad(games, goods, goal)
    collect(play, shop, squad, plays, visits, heat)
    done = squad.results()
    return np.array([done[i]["stage"] // 3 for i in range(len(done))])


def roll_on(play, shop, crew, plays, visits, heat, games):
    """接着上次没打完的局往下打，再打完 games 局就停（crew 要先 flow 过）。
    返回这批样本里出现过的局号，和它们各打过了第几底注，还没打完的是 -1；样本里的局号换成在这份名单里的位置。"""
    crew.over = {}
    collect(play, shop, crew, plays, visits, heat, lambda: len(crew.over) >= games)
    ids = np.unique(np.concatenate(plays.who + visits.who))
    for track in (plays, visits):
        track.who = [np.searchsorted(ids, w) for w in track.who]
    return ids, np.array([crew.over[i]["stage"] // 3 if i in crew.over else -1 for i in ids.tolist()])


def collect(play, shop, squad, plays, visits, heat, enough=lambda: False):
    """两个网络都按概率抽样，把样本追加到 plays、visits。"""
    plays.clear(), visits.clear()

    def fight(x, who):
        act = plays.add(x, decide(x, play), who, torch.ones(len(who), device=DEVICE))
        return torch.where(act < 2 * N_SUB, act // N_SUB, act - 2 * N_SUB + 2), act % N_SUB  # 后面两列是用掉第几种塔罗牌

    drive(play, shop, squad, lambda x, who: visits.add(x, shop(x), who, (x.valid.sum(1) > 1).float()), fight, heat, enough)


class Practice:
    """Boss 限制的练习场。"""

    def __init__(self, init, keep=3000):
        self.init, self.count, self.rng = init, 0, np.random.default_rng(init)
        self.doors = deque(maxlen=keep)  # 最近走到第二底注 Boss 门口的局面
        self.recent = {b: np.array([1.0, 2.0]) for b in BOSSES}  # 近期的 (胜, 场)

    def watch(self, game, obs):
        if entry_name(obs) == "Boss2":
            self.doors.append(game.env.clone())

    def launch(self, n):
        p = np.array([won / total for won, total in self.recent.values()])
        weight = p * (1 - p) + 0.02
        bosses, games = [BOSSES[i] for i in self.rng.choice(len(BOSSES), n, p=weight / weight.sum())], []
        for boss in bosses:
            env = self.doors[self.rng.integers(len(self.doors))].clone()
            env.set_boss(boss)
            env.resample_hidden(splits.branch_seed(self.init, self.count))
            self.count += 1
            games.append(Game(env, None))
        return bosses, games

    def learn(self, bosses, won):
        for r in self.recent.values():
            r *= 0.8
        for boss, w in zip(bosses, won):
            self.recent[boss] += (w, 1)


class Deep:
    """从后面的底注接着练：自己走到第 3 底注以后的开头都存着，重抽未知的后续再打。胜负越难料的底注抽得越多，和 Boss 练习一样。"""

    def __init__(self, init, keep=500, first=3, last=8):
        self.init, self.count, self.rng = init, 1 << 25, np.random.default_rng((init, 8))  # 分支种子从中间开始数，和 Boss 练习的错开
        self.doors = {a: deque(maxlen=keep) for a in range(first, last + 1)}
        self.recent = {a: np.array([1.0, 2.0]) for a in self.doors}  # 近期从这里开始的局 (过了这个底注, 总数)

    def watch(self, game, obs):
        if obs["next_blind"] == "Small" and obs["ante"] in self.doors:
            self.doors[obs["ante"]].append(game.env.clone())

    def launch(self, n):
        ready = [a for a, d in self.doors.items() if len(d) >= 20]
        if not n or not ready:
            return [], []
        p = np.array([won / total for won, total in (self.recent[a] for a in ready)])
        weight = p * (1 - p) + 0.02
        antes, games = [ready[i] for i in self.rng.choice(len(ready), n, p=weight / weight.sum())], []
        for a in antes:
            env = self.doors[a][self.rng.integers(len(self.doors[a]))].clone()
            env.resample_hidden(splits.branch_seed(self.init, self.count))
            self.count += 1
            games.append(Game(env, None))
        return antes, games

    def learn(self, antes, passed):
        for r in self.recent.values():
            r *= 0.8
        for a, got in zip(antes, passed):
            self.recent[a] += (got >= a, 1)


def scales(cfg, ease, u):
    """这次更新的新局各把目标分调到几成：前 games 局是原样，后 easy 局在 ease 到 1 之间按对数均匀抽。"""
    return np.append(np.ones(cfg.games), ease ** np.random.default_rng((cfg.seed, u)).random(cfg.easy))


def openings(cfg, ease, u):
    """这次更新的新局各怎么开始：(开局状态, 目标分调到几成)。依次是原样的 games 局、目标分调低的 easy 局、白送牌组的 gift 局。"""
    rng = np.random.default_rng((cfg.seed, u, 9))
    return [(None, float(x)) for x in scales(cfg, ease, u)] + [(random_start(rng, cfg.recipe), 1.0) for _ in range(cfg.gift)]


def launcher(cfg):
    """第 i 局怎么开始，给一直补新局的 Crew 用。和每次更新开一批时的第 i 局完全一样。"""
    size, block = cfg.games + cfg.gift, lru_cache(4)(lambda u: openings(cfg, 1.0, u))
    return lambda i: (splits.train_root(cfg.seed, i), *block(i // size + 1)[i % size])


@torch.no_grad()
def soften(net, scale):
    """把策略的打分整体压平：每个动作的机会大致变成原来的 scale 次方，再归一。最想做的动作基本不变，机会小到不会去试的动作变得会试到。
    只改打分的最后一层，以后照常训练。Transformer 接在旧网络上时两边的打分相加，所以都要压。"""
    for name, w in net.named_parameters():
        if name.removeprefix("base.").rsplit(".", 1)[0] in ("sub", "kind.2", "use.2", "score.2", "fresh.2", "start"):
            w.mul_(scale)


@torch.no_grad()
def lend(shop):
    """标准包里的牌值多少，是后来才给商店网络看的一列。旧策略里它的权重是 0；开始新的训练时，先照抄“用了塔罗牌价值涨多少”那一列的权重，不用从头学。"""
    for net in (shop, getattr(shop, "base", None)):
        if net is not None and not (w := net.item[0].weight)[:, PRICE_COL].any():
            w[:, PRICE_COL] = w[:, GAIN_COL]


def build(start, far, cfg):
    """从起点的存档建两个网络。起点没有商店网络时，商店从头学。"""
    nets = []
    for cls, state in ((PlayNet, start["net"]), (ShopNet, start.get("shop"))):
        net = cls(goal=far).to(DEVICE) if state is None else revive(cls, state)
        if hasattr(net, "core"):  # 起点已经接了 Transformer，原样接着练
            nets.append(net)
            continue
        if state is not None and far and not net.far:  # 起点只估一个数，换成按底注分开估
            net = adopt(cls(net.d, far, len(net.mix)).to(DEVICE), state)
        d, layers = cfg.width or net.d, cfg.layers or len(net.mix)
        nets.append(net if (d, layers) == (net.d, len(net.mix)) else widen(net, cls(d, far, layers).to(DEVICE)))
        if cfg.former:
            nets[-1] = FORMER[cls](cfg.token, far, cfg.former, base=nets[-1]).to(DEVICE)
    if cfg.standard:
        lend(nets[1])
    for net in nets if cfg.soft != 1 else ():
        soften(net, cfg.soft)
    return nets


@torch.no_grad()
def lesson(old, batch, topic="blue", size=1024):
    """教材，对照还没开始练的策略 old 来出。返回要加进 batch 的三列：
    hint  规则想把 old 最想做的动作改成什么，没有意见的是 -1；
    calm  容易和 hint 混淆、规则又没有意见，应该照旧打的局面：教蓝封（blue）时是手里已经有一手必过的牌，教死神（copy）时是槽里有死神；
    old   old 在每个局面的打法（对数概率），calm 的局面拿它当目标。
    只教 hint 不管 calm，“先不过关”会漏到没有蓝封的局面里：练 20 次更新，每局白白多打 7 手小牌，每手少赚 1 元。
    另外返回 stray：照旧打的局面里，这一批实际用了这一招的占多少，看有没有漏。"""
    parts, x = [], batch["x"]
    for i in torch.arange(len(batch["act"]), device=DEVICE).split(size):
        joint, raw, act = think(pick({"x": x}, i)["x"], old).joint(), Raw(x.cards[i].long(), x.nums[i]), batch["act"][i]
        hint, near, used = torch.full_like(act, -1), torch.zeros_like(act, dtype=torch.bool), torch.zeros_like(act, dtype=torch.bool)
        if topic != "copy":
            hint, beats = advise(raw, joint.argmax(1)), sight(raw)[2]
            near, used = beats.any(1), (act < N_SUB) & ~beats.gather(1, act[:, None] % N_SUB)[:, 0]  # 必过的时候先出了小牌
        if topic != "blue":  # 两招都有意见时，先把牌抄了
            copy = copying(raw, joint)
            hint, near, used = torch.where(copy >= 0, copy, hint), near | (options(raw) == DEATH).any(1), used | (act >= 2 * N_SUB)
        calm = (hint < 0) & near
        parts.append((hint, calm, joint.half(), calm & used))
    hint, calm, joint, stray = map(torch.cat, zip(*parts))
    return {"hint": hint, "calm": calm, "old": joint}, (stray.sum() / calm.sum().clamp(min=1)).item()


@torch.no_grad()
def follow(net, batch, most=2000):
    """规则有建议的局面里抽一些，策略照建议做的概率平均多大。"""
    i = (batch["hint"] >= 0).nonzero()[:, 0][:most]
    if not len(i):
        return None
    b = pick(batch, i)
    return net(b["x"]).joint().gather(1, b["hint"][:, None]).exp().mean().item()


def adam(net, lr, former_lr):
    """优化器。接了 Transformer 时，它和旧网络各用各的学习率。"""
    new = [p for name, p in net.named_parameters() if hasattr(net, "core") and not name.startswith("base.")]
    old = [p for name, p in net.named_parameters() if not hasattr(net, "core") or name.startswith("base.")]
    groups = [{"params": ps, "lr": rate, "top": rate} for ps, rate in ((old, lr), (new, former_lr)) if ps]
    return torch.optim.Adam(groups, fused=DEVICE.type == "cuda")


def train(cfg, out):
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    start, far = snapshot(cfg.start), cfg.goal if cfg.goal > 2 else 0  # far：按底注分开给分、分开估价
    crew = Crew(cfg.goods, cfg.goal, cfg.crew) if cfg.crew and not cfg.practice and not cfg.deep else None  # 趁还没建网络就分，子进程占的内存少
    assert cfg.topic in ("blue", "copy", "both")
    assert not cfg.flow or crew and far and not cfg.easy, "--flow 要分进程，要打完整对局，不能和 Boss 练习、从半路接着打、调低目标分一起用"
    stream = Crew(cfg.goods, cfg.goal, cfg.crew, launcher(cfg)).flow(cfg.flow) if cfg.flow else None
    play, shop = build(start, far, cfg)
    before = deepcopy(play).eval() if cfg.teach else None  # 出教材要对照没开始练的策略
    worth = torch.from_numpy(worths(cfg.curve, cfg.goal)).to(DEVICE) if far else None
    for net in (play, shop) if far else ():
        net.far.worth.copy_(worth)
    spread, ease = 0.2 if far else 1.0, cfg.ease  # spread：总分的起伏是原来的几倍，挑目标的随机程度跟着它调
    sides = {"play": (play, cfg), "shop": (shop, SimpleNamespace(**{**asdict(cfg), "lr": cfg.shop_lr, "epochs": cfg.shop_epochs, "minibatch": cfg.shop_minibatch}))}
    opts = {k: adam(net, c.lr, c.former_lr) for k, (net, c) in sides.items()}
    plays, visits, begin, paused = Track(60 * cfg.games + 6 * cfg.practice), Track(40 * cfg.games), clock(), 0.0
    gym, deep = Practice(cfg.seed), Deep(cfg.seed)
    seen, launched = Counter(), 0

    def check(u, roots):
        nonlocal paused
        t = clock()
        r = contest(play, shop, crew, roots) if crew else run(roots, greedy(play), None, f"ante{cfg.goal}", shopping(shop, play, cfg.goods))
        np.savez_compressed(out / f"roots_{u}.npz", **r)
        torch.save({"net": play.state_dict(), "shop": shop.state_dict(), "config": {**asdict(cfg), "draws": True}, "seen": u}, out / f"policy_{u}.pt")
        buys = r["shop"].mean(0)
        s = {"update": u, "decisions": dict(seen), "seconds": round(t - begin - paused, 1), **dict(zip(COUNTS, buys)), **summary2(r), "antes": antes(r, cfg.goal)}
        with (out / "evals.jsonl").open("a") as f:
            f.write(json.dumps(s) + "\n")
        if far:
            print(f"  {cfg.name} 更新 {u:>3} {s['seconds']:>5.0f} 秒，出牌 {seen['play'] / 1e6:.2f}M 商店 {seen['shop'] / 1e6:.2f}M | 过各底注 {' '.join(f'{p:.1%}' for p in s['antes'])}"
                  f" | 平均过 {sum(s['antes']):.2f} 个 | 目标分最低 ×{ease:.3f}", flush=True)  # fmt: skip
        else:
            print(
                f"  {cfg.name} 更新 {u:>3} {s['seconds']:>5.0f} 秒，出牌 {seen['play'] / 1e6:.2f}M 商店 {seen['shop'] / 1e6:.2f}M | P1 {s['P1']:.1%} P2 {s['P2']:.1%}"
                f" [{s['P2_ci'][0]:.1%}, {s['P2_ci'][1]:.1%}] | 各盲 {' '.join(f'{b:.0%}' for b in s['blinds'])} | 每局星球 {buys[0]:.1f} 天体包 {buys[1]:.1f} 刷新 {buys[2]:.1f}"
                + (f" 塔罗 {buys[3]:.1f} 塔罗包 {buys[4]:.1f} 战斗中用 {buys[5]:.1f} 卖 {buys[6]:.1f}" if cfg.tarot else ""),
                flush=True,
            )
        paused += clock() - t

    check(0, splits.DEV_PILOT)
    for u in range(1, cfg.updates + 1):
        t = clock()
        watch = lambda i: gym.watch if cfg.practice else deep.watch if cfg.deep and i < cfg.games else None
        fresh = cfg.games + cfg.easy + cfg.gift
        if stream:
            ids, passed = roll_on(play, shop, stream, plays, visits, cfg.heat * spread, fresh)
            launched, place, bosses, fights = int(ids[-1]) + 1, ids % fresh, [], []
        else:
            starts = [(splits.train_root(cfg.seed, launched + i), *how) for i, how in enumerate(openings(cfg, ease, u))]
            launched += fresh
            bosses, fights = gym.launch(cfg.practice) if cfg.practice and gym.doors else ([], [])
            begun, later = deep.launch(cfg.deep)
            games = crew.start(starts) if crew else [Game(Env(*x), None, watch(i)) for i, x in enumerate(starts)] + fights + later
            passed = rollout(play, shop, games, plays, visits, cfg.goods, cfg.heat * spread, cfg.goal)
            deep.learn(begun, passed[fresh + len(fights) :])
            place = np.arange(len(passed))
        over = passed >= 0
        plain, eased, gifted = (over & (place >= a) & (place < b) for a, b in ((0, cfg.games), (cfg.games, cfg.games + cfg.easy), (cfg.games + cfg.easy, fresh)))
        won = (passed >= cfg.goal).astype(np.float32)
        gym.learn(bosses, won[fresh:] if bosses else [])
        outcome = (passed[:, None] > np.arange(cfg.goal)).astype(np.float32) if far else won
        batch = {k: track.batch(outcome, cfg.lam, worth, ~over if stream else None) for k, track in (("play", plays), ("shop", visits))}
        if far:
            spread = float((outcome[plain] @ worths(cfg.curve, cfg.goal)).std() / 0.45)
        if cfg.easy:
            through = won[eased].mean()
            ease = min(1.0, ease * 1.05 if through > 0.2 else ease / 1.05 if through < 0.1 else ease)
        t_update, row = clock(), {"update": u, "won": float(won[plain].mean()), "launched": launched}
        if u == 1 or u % cfg.check == 1:  # 按采样时的分批重算，概率比应该是 1。采样用的是编译过的代码，它要是还在用旧参数，这里会发现
            row["ratio error"] = max(ratio_error(sides[k][0], batch[k], [len(w) for w in track.who]) for k, track in (("play", plays), ("shop", visits)))
            most = 1e-3 if u == 1 else 5e-2 if hasattr(play, "core") else 1e-2  # Transformer 用半精度，打分越练越大，舍入误差跟着变大；和更新时容许的 0.2 比仍然很小
            assert row["ratio error"] < most, f"第 {u} 次更新前，概率比偏离 1 达 {row['ratio error']:.1e}"
        if far:
            row |= {"antes": outcome[plain].mean(0).round(4).tolist(), "spread": round(spread, 4)}
        if cfg.easy:
            row |= {"easy": outcome[eased].mean(0).round(4).tolist(), "ease": round(ease, 4)}
        if cfg.gift:
            row |= {"gift": outcome[gifted].mean(0).round(4).tolist()}
        if cfg.deep:  # 从第几底注开始的局：过了这个底注的局数，总局数
            row |= {"deep": {a: [sum(int(p >= a) for p, b in zip(passed[fresh + len(fights) :], begun) if b == a), n] for a in deep.doors if (n := begun.count(a))}}
        teach = max(0.0, 1 - (u - cfg.warm - 1) / cfg.teach) if cfg.teach and u > cfg.warm else 0.0
        if cfg.teach:  # 规则有建议的局面占多少，策略在那里照做的机会平均多大，不该用的时候用了多少。力度减到 0 以后还看，才知道留没留下来
            text, stray = lesson(before, batch["play"], cfg.topic)
            batch["play"] |= text
            row |= {"teach": round(teach, 3), "told": (text["hint"] >= 0).float().mean().item(), "follow": follow(play, batch["play"]), "stray": stray}
        for k, (net, c) in sides.items():
            rise = min(1.0, (u - cfg.warm) / cfg.ramp) if cfg.ramp and u > cfg.warm else 1.0
            for group in opts[k].param_groups:
                group["lr"] = group["top"] * rise * (1 - (u - 1) / cfg.updates)  # 线性降到 0
            row[k] = {"rows": len(batch[k]["act"]), "free": int(batch[k]["free"].sum()), **update(net, opts[k], batch[k], c, u > cfg.warm, teach if k == "play" else 0.0)}
            seen[k] += row[k]["free"]
        row |= {"practice": {b: [float(w), n] for b in BOSSES if (n := bosses.count(b)) for w in [sum(x for x, y in zip(won[fresh:], bosses) if y == b)]}}
        row |= {"seconds": round(clock() - begin - paused, 1), "rollout": round(t_update - t, 2), "learn": round(clock() - t_update, 2)}
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if u == cfg.updates:
            check(u, splits.DEV if cfg.dev == "main" else splits.DEV_PILOT)
        elif u % cfg.check == 0:
            check(u, splits.DEV_PILOT)


def record(cfg, out):
    lines = lambda name: [json.loads(x) for x in (out / name).read_text().splitlines()]
    evals, rows, (commit, clean, digest) = lines("evals.jsonl"), lines("metrics.jsonl"), code_version()
    share = "、".join(f"{x:.3f}" for x in worths(cfg.curve, cfg.goal))
    reward = f"每打过一个底注的 Boss 给一次分，第 1 到第 {cfg.goal} 底注各给 {share}（{cfg.curve}）。" if cfg.goal > 2 else "奖励只在打过第二底注 Boss 时给 1。"
    curve = "\n".join(
        f"| {e['update']} | {e['decisions'].get('play', 0):,} | {e['decisions'].get('shop', 0):,} | {e['n']:,} | {e['P1']:.1%} | **{e['P2']:.1%}** [{e['P2_ci'][0]:.1%}, {e['P2_ci'][1]:.1%}]"
        f" | {' / '.join(f'{e[k]:.1f}' for k in COUNTS)} |" for e in evals
    )  # fmt: skip
    (out / "run.md").write_text(f"""# {cfg.name}

- 两个网络一起训练，从 {cfg.start} 接着练{('', '，加上塔罗牌', '，加上塔罗牌和标准包', '，加上塔罗牌、标准包和幻灵包')[cfg.goods]}。{reward}
- 参数：{'、'.join(f'{k}={v}' for k, v in asdict(cfg).items())}
- 引擎提交 {commit}（engine、py/src、tables {'无改动' if clean else '有改动'}），training/*.py 的 sha256 前 12 位 {digest}
- 复现：`python -m training.joint {' '.join(f'--{f.name} {getattr(cfg, f.name)}' for f in fields(cfg) if f.name in ('start', 'seed') or getattr(cfg, f.name) != f.default)}`
- 训练 {rows[-1]['seconds']:.0f} 秒（不含评估），新局 {rows[-1]['launched']:,}，Boss 练习 {sum(n for r in rows for _, n in r['practice'].values()):,} 场。

| 更新次数 | 出牌决策 | 商店决策（有得选的） | 评估局数 | P1 | P2 与 95% 区间 | 每局买星球 / 天体包 / 刷新 / 塔罗牌 / 塔罗包 / 战斗中用掉 / 卖掉 / 标准包 / 幻灵包 |
|---:|---:|---:|---:|---:|---:|---:|
{curve}
""")  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        parser.add_argument(f"--{f.name}", type=f.type, default=f.default)
    cfg = Config(**vars(parser.parse_args()))
    out = DATA / cfg.name
    out.mkdir(parents=True)  # 已有同名结果就报错，不覆盖
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    train(cfg, out)
    record(cfg, out)


if __name__ == "__main__":
    main()
