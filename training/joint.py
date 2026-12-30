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
加上优惠券以后（--voucher 1）：商店能买优惠券；槽位里的星球牌在商店里可以用掉也可以卖掉；有导演剪辑时能重抽 Boss。买象形文字会退一个底注，成绩按退了以后的底注算。
加上跳盲以后（--skip 1）：每个小盲、大盲可以跳过拿标签。
加上拆包时用手里的牌以后（--handy 1）：拆着塔罗包、幻灵包时，手里的塔罗牌也能用在发出来的牌上，比如先贴玻璃，再用包里的死神照着抄。
加上打法条件和改造奖励以后（--plans 4,2,2,2 --bonus 0.4）：每局开局时按这个比例指定照常打、改花色、改点数、删牌中的一种，写进两个网络的输入；
  指定了改造打法的局，另外按结束时牌组改到了几成给分，前半程给足，中段降到 0，最后一段只看过了几个底注。--gift 的局里它们从改到半路的牌组开始。见 plans.py。
--critic 64 另外养一对只管估价的网络，留住最近很多次更新的牌局反复练，打牌的网络照它的估价学，见 critic.py。--ban c_saturn 是商店里不给某样东西。
--recipe 2 白送的牌组里多一种“强牌”（一张叠好几种强化，再复制几张），强化一半时候只放在一类牌上。3 再多送一两张死神，学着拿它抄强牌。
--soft 0.5 开头把策略压平，让练熟的动作让出一点机会，从来不试的动作（弃牌找蓝封、开局开标准包）才会试到。
--last 12 开头 12 次更新示范最后一家店：第 8 底注 Boss 前那家，它想走、又还有别的事可做时，接着买、不卖，见 spending。力度逐步减到 0，之后留不留由输赢决定。
--teach 20 开头 20 次更新跟着手写规则学，见 dig.py。--topic blue 教怎么用蓝封：主力牌型的最后一击准备好以后，先不过关，弃牌、再拿多余的出牌换牌，
  把蓝封找进手里；--topic copy 教怎么用死神：留着它，等叠了几种强化的强牌、带蓝封的牌进了手，马上拿它去抄；--topic both 两招都教；
  --topic room 教腾槽：这一手一定过关、留着的蓝封比空槽多时，先用掉一张塔罗牌，免得星球白丢。
  力度逐步减到 0，之后留不留由输赢决定。规则没有意见的局面同时按住，照原来的打法来，免得这一招漏过去，见 lesson。
--mentors 甲,乙,丙 请几次训练的最终策略当老师，学它们投票的打法：自己打，老师在同样的局面给出每种做法的把握和估价，自己往那边靠。
  --imitate 30 头 30 次更新只学不练，--fade 20 之后 20 次更新边学边练，力度减到 0。要和起点的商店开放到同一档。
--gift 200 每次更新另外打 200 局开局白送一副改过的牌组的完整对局，让价值头见过各种牌组，见 decks.py。
--drill door:900,ante:300 每次更新另外从存好的半路局面接着打，名目见 pool.py：练指定的 Boss，或者从适合某个流派的局面打下去。起点来自 --pool 那次训练的牌局。
早期很少有局能走到后面的底注，有两种办法多要一些后面的样本：
--deep 200 每次更新另外从自己走到过的第 3 底注以后的开头接着打 200 局，换一副没见过的后续；
--easy 100 每次更新另外打 100 局目标分调低的完整对局，倍数在 ease 到 1 之间随机，网络看得到倍数。
"""

import argparse
import itertools
import json
import re
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from functools import lru_cache, partial
from types import SimpleNamespace

import numpy as np
import torch
from balatro_rl import Env

from . import onenet, splits
from .ante_one import code_version
from .ante_two import DATA, snapshot
from .crew import Crew, Squad, contest, drive
from .critic import Critic
from .decks import random_start
from .dig import DEATH, advise, clearing, copying, sight
from .encoding import BOSS_ANTE, DEVICE, N_HAND, N_SUB, NUMS, PLAN, TICKETS, Raw, reshaped
from .evaluate import COUNTS, antes, greedy, run, summary2
from .former import FORMER
from .models import USUAL, PlayNet, adopt, revive, what, widen
from .plans import NAMES, PLANS, halfway, strength
from .pool import Pool, short
from .ppo import clock, pick, ratio_error, think, update
from .rewards import worths
from .runner import Game, Stock, entry_name
from .shopnet import ANTE_COLS, BOSS_COL, FRESH, GAIN_COL, GHOST_GLOB_F, KINDS, NEW_KINDS, PLAN_COLS, PRICE_COL, ShopNet, shopping
from .tarot import decide, merged, options

BOSSES = [b for b, ante in BOSS_ANTE.items() if ante <= 2]  # 第二底注会遇到的 18 种


@dataclass(frozen=True)
class Config:
    start: str = "A2-Ws7warm50k-s14-long"  # 从哪次训练的最终策略接着练。那次没有商店网络的话，商店从头学
    seed: int = 21
    tag: str = ""
    dev: str = "main"  # 最后一次评估用的清单：main 4,096 局，pilot 2,048 局。中途都用 pilot
    updates: int = 100
    check: int = 10  # 每隔几次更新评估一次
    first: int = 1  # 0 是开头不评估。几次训练从同一个起点出发时，起点的成绩另外量一次就够
    resume: int = 0  # 训练中途断了，从第几次更新的存档接着练。同一个运行名、同样的参数再加上它；要是 --save 存过的那一次
    save: int = 0  # 每隔几次更新另存一次策略，不评估，用来中途查它在做什么。0 是不另存
    brief: int = 0  # 1 是练完只用照常打、少测一些局，各种打法留给 confirm_plans 去比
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
    voucher: int = 0  # 1 是再加上优惠券、星球牌用掉还是卖掉、重抽 Boss，要和 --spectral 1 一起用
    skip: int = 0  # 1 是再加上跳过盲注，要和 --voucher 1 一起用
    handy: int = 0  # 1 是再加上拆塔罗包、幻灵包时用手里的消耗牌，要和 --skip 1 一起用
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
    last: int = 0  # 策略开始动以后，用几次更新示范最后一家店接着买、不卖，力度从 1 减到 0，见 spending
    topic: str = "blue"  # 教哪一招：blue 是找蓝封，copy 是拿死神抄强牌，both 是两招都教，room 是槽满时先用掉一张塔罗牌
    width: int = 0  # 网络宽度，0 是和起点一样（64）。加宽和加注意力都不改变起点的行为，见 models.widen
    layers: int = 0  # 在起点上加几层注意力
    former: int = 0  # 在起点上接一个几层的 Transformer，整副牌每张一个词元，见 former.py。刚接上时行为不变
    token: int = 128  # Transformer 每个词元多宽
    former_lr: float = 6e-4  # Transformer 那部分的学习率
    crew: int = 6  # 分给几个进程推进对局，只影响快慢。Boss 练习和从半路接着打要留环境副本，那时不分
    critic: str = ""  # 另外养一对只管估价的网络，写它多大，见 critic.grown。空的是不用，由打牌的网络自己估
    critic_steps: int = 150  # 每次更新它各练几小批
    critic_room: int = 150_000  # 每一方留几个局面反复练
    critic_lr: float = 1e-3
    ban: str = ""  # 商店里不给买、不给拿的东西，逗号分开。比如 c_saturn 是不许升顺子，逼它找别的打法
    plans: str = ""  # 指定各种打法的局数之比，顺序见 plans.PLANS。比如 4,2,2,2。空的是不指定
    bonus: float = 0.0  # 牌组改满十成给多少分（过满 8 个底注一共是 1 分）
    hold: float = 0.45  # 改造奖励给足到训练的几成
    drop: float = 0.7  # 到训练的几成时降到 0
    mentors: str = ""  # 请哪几次训练的最终策略当老师，逗号分开。几个老师投票，学的是投票的打法，见 ppo.echo、vote.py
    imitate: int = 0  # 策略开始动以后，头几次更新只学老师，不按输赢改打法
    fade: int = 0  # 再用几次更新把学老师的力度从 1 减到 0，同时按输赢练
    drill: str = ""  # 每次更新另外从半路局面接着打多少场，比如 door:900,ante:300，名目见 pool.KINDS。要和 --flow 一起用
    pool: int = 0  # 半路局面从哪次训练的牌局里取，见 pool.py
    flow: int = 0  # 一直保持多少局同时在打，打完一局补一局，没打完的下次更新接着打，快很多。0 是每次更新从头打完一批

    @property
    def goods(self):
        """商店开放到哪一类，见 shopnet。"""
        some = [self.tarot, self.standard, self.spectral, self.voucher, self.skip, self.handy]
        assert some == sorted(some, reverse=True), "要按塔罗牌、标准包、幻灵包、优惠券、跳盲、拆包时用手里的牌的顺序一样样加"
        return Stock(sum(some), self.ban)

    @property
    def drills(self):
        """每次更新的专项练习，一场一个名目。"""
        return [k for part in self.drill.split(",") if part for k, n in [part.split(":")] for _ in range(int(n))]

    @property
    def name(self):
        short = self.start.removeprefix("A2-").replace("-", "")
        if self.start.startswith(("J-", "T-", "T8-")):  # 只留训练种子，免得名字越接越长。几份取平均的没有训练种子，写成哪一代、哪一份的平均
            head, *rest = self.start.split("-")
            seeds = re.findall(r"-s(\d+)", self.start)
            short = head + seeds[-1] if seeds else "".join(rest)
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


TICK = itertools.count()  # 两方的样本谁先谁后，合成一个网络时要连成一条线，见 onelearn.chain


class Track:
    """一方的样本，按时间顺序追加。预留一整块显存反复用。"""

    def __init__(self, room):
        self.room, self.store = room, None
        self.clear()

    def clear(self):
        self.n, self.who, self.rows, self.when = 0, [], [], []

    def add(self, x, out, who, free):
        joint, x = out.joint(), x.wide() if hasattr(x, "wide") else x  # 手牌多少张都写成一样宽，才放得进同一块显存
        act = torch.multinomial(joint.exp(), 1)[:, 0]
        end = self.n + len(who)
        if self.store is None or end > self.room:
            self.room = max(self.room, int(end * 1.3))
            old, self.store = self.store, type(x)(*(f.new_empty((self.room, *f.shape[1:])) for f in x))
            for whole, part in zip(self.store, old or ()):
                whole[: self.n] = part[: self.n]
            if old:  # 换下来的旧块还给显卡，不然两个训练一起跑时显存不够
                old = part = None
                torch.cuda.empty_cache()
        for whole, part in zip(self.store, x):
            whole[self.n : end] = part
        self.n = end
        self.who.append(np.array(who))
        self.when.append(next(TICK))
        self.rows.append((act, joint.gather(1, act[:, None])[:, 0], out.view.chance if out.view else out.value, free))
        return act

    def states(self):
        return type(self.store)(*(None if f is None else f[: self.n] for f in self.store))

    def batch(self, outcome, lam, worth=None, waiting=None, judge=None, bonus=0.0):
        """outcome 是每局的结果；各底注分开时是 局数 × 底注，worth 是打过每个底注给的分。waiting 标出还没打完的局，见 credit。
        judge(局面) 给了就由它估价，不用打牌的网络自己的估价。带打法条件时 outcome 最后多一列“牌组改到了几成”，指定了改造打法的局每一成给 bonus 的十分之一。"""
        act, logp, value, free = (torch.cat(c) for c in zip(*self.rows))
        if judge:
            value = judge(self.states())
        adv = torch.from_numpy(credit(self.who, value.cpu().numpy(), outcome, lam, waiting)).to(DEVICE)
        if waiting is not None:  # 没有后续可比的那一次不进策略损失
            who = np.concatenate(self.who)
            last = len(who) - 1 - np.unique(who[::-1], return_index=True)[1]
            free = free.clone()
            free[torch.from_numpy(last[np.asarray(waiting)[who[last]]]).to(DEVICE)] = 0.0
        batch = {"x": self.states(), "act": act, "logp": logp, "adv": adv, "ret": adv + value, "value": value, "free": free}
        if worth is not None:  # 每一列给多少分，一行一份
            each = worth.expand(len(adv), -1)
            if adv.shape[1] > len(worth):
                each = torch.cat([each, bonus * planned(batch["x"])[:, None]], 1)
            batch |= {"adv": (adv * each).sum(1), "worth": each}
        return batch


def planned(x):
    """这些局面是不是指定了改造打法，1 或 0。"""
    return (x.nums[:, PLAN] > 0).float() if hasattr(x, "nums") else (x.glob[:, PLAN_COLS] > 0).any(1).float()


@torch.no_grad()
def rollout(play, shop, games, plays, visits, goods=0, heat=0.0, goal=2):
    """把一批对局打到第 goal 个底注，两个网络都按概率抽样。样本追加到 plays、visits，返回每局打过了第几底注的 Boss。
    games 是一批对局，或者已经开好局的 Crew（几个进程分头推进，结果一样）。"""
    squad = games if isinstance(games, Crew) else Squad(games, goods, goal)
    collect(play, shop, squad, plays, visits, heat)
    done = squad.results()
    squad.built = np.array([done[i]["built"] for i in range(len(done))])
    return np.array([done[i]["stage"] // 3 for i in range(len(done))])


def roll_on(play, shop, crew, plays, visits, heat, games):
    """接着上次没打完的局往下打，再打完 games 局就停（crew 要先 flow 过）。
    返回这批样本里出现过的局号，它们各打过了第几底注，牌组改到了几成，还没打完的是 -1；样本里的局号换成在这份名单里的位置。"""
    crew.over = {}
    collect(play, shop, crew, plays, visits, heat, lambda: len(crew.over) >= games)
    ids = np.unique(np.concatenate(plays.who + visits.who))
    for track in (plays, visits):
        track.who = [np.searchsorted(ids, w) for w in track.who]
    done = [crew.over.get(i) for i in ids.tolist()]
    return ids, np.array([r["stage"] // 3 if r else -1 for r in done]), np.array([r["built"] if r else -1.0 for r in done])


def collect(play, shop, squad, plays, visits, heat, enough=lambda: False):
    """两个网络都按概率抽样，把样本追加到 plays、visits。"""
    plays.clear(), visits.clear()

    def fight(x, who):
        act = plays.add(x, decide(x, play), who, torch.ones(len(who), device=DEVICE))
        return (onenet.what if merged(x) else what)(act)

    drive(play, shop, squad, lambda x, who: visits.add(x, shop(x), who, (x.valid.sum(1) > 1).float()), fight, heat, enough)


def tails(track, n):
    """这批样本里每局最后一次决策时的估价，局数 × 底注。没有这一方决策的局是 0。"""
    who, value = np.concatenate(track.who), torch.cat([row[2] for row in track.rows]).cpu().numpy()
    out = np.zeros((n, value.shape[1]), np.float32)
    out[who] = value  # 同一局写多次，留下的是最后一次
    return out


class Practice:
    """Boss 限制的练习场。"""

    def __init__(self, init, keep=3000, goods=0):
        self.init, self.count, self.rng, self.goods = init, 0, np.random.default_rng(init), goods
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
            games.append(Game(env, None, goods=self.goods))
        return bosses, games

    def learn(self, bosses, won):
        for r in self.recent.values():
            r *= 0.8
        for boss, w in zip(bosses, won):
            self.recent[boss] += (w, 1)


class Deep:
    """从后面的底注接着练：自己走到第 3 底注以后的开头都存着，重抽未知的后续再打。胜负越难料的底注抽得越多，和 Boss 练习一样。"""

    def __init__(self, init, keep=500, first=3, last=8, goods=0):
        self.init, self.count, self.rng, self.goods = init, 1 << 25, np.random.default_rng((init, 8)), goods  # 分支种子从中间开始数，和 Boss 练习的错开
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
            games.append(Game(env, None, goods=self.goods))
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
    """这次更新的新局各怎么开始：(开局状态, 目标分调到几成, 指定的打法)。依次是原样的 games 局、目标分调低的 easy 局、白送牌组的 gift 局。
    指定了改造打法的 gift 局，送的是照这种打法改到半路的牌组。"""
    rng, odds = np.random.default_rng((cfg.seed, u, 9)), np.array([float(x) for x in (cfg.plans or "1").split(",")])
    plan = np.random.default_rng((cfg.seed, u, 10)).choice(len(odds), cfg.games + cfg.easy + cfg.gift, p=odds / odds.sum()).tolist()
    plain = [(None, float(x), k) for x, k in zip(scales(cfg, ease, u), plan)]
    return plain + [(halfway(rng, k) or random_start(rng, cfg.recipe), 1.0, k) for k in plan[len(plain) :]]


def launcher(cfg, skip=0):
    """第 i 局怎么开始，给一直补新局的 Crew 用。和每次更新开一批时的第 i 局完全一样。每一批最后是专项练习，从半路接着打。
    skip 是跳过前面几批：断了接着练时，开过的局不再开。"""
    fresh, drills, block = cfg.games + cfg.gift, cfg.drills, lru_cache(4)(lambda u: openings(cfg, 1.0, u))
    size, pool = fresh + len(drills), Pool(cfg.pool, cfg.goods) if drills else None

    def launch(i):
        i += skip * size
        u, k = divmod(i, size)
        if k < fresh:
            return splits.train_root(cfg.seed, i), *block(u + 1)[k]
        return pool.start(drills[k - fresh], np.random.default_rng((cfg.seed, i, 11)), splits.branch_seed(cfg.seed, i))

    return launch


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
        net = cls(goal=far, plans=bool(cfg.plans)).to(DEVICE) if state is None else revive(cls, state)
        if hasattr(net, "core"):  # 起点已经接了 Transformer，原样接着练
            assert not cfg.plans or net.far.hope, "起点的 Transformer 没有打法条件，还不能中途加"
            nets.append(net)
            continue
        plans = bool(cfg.plans)
        if state is not None and far and not (net.far and (net.far.hope or not plans)):  # 起点只估一个数，换成按底注分开估；加打法条件时再多估一样
            net = adopt(cls(net.d, far, len(net.mix), plans).to(DEVICE), state)
        d, layers = cfg.width or net.d, cfg.layers or len(net.mix)
        nets.append(net if (d, layers) == (net.d, len(net.mix)) else widen(net, cls(d, far, layers, plans).to(DEVICE)))
        if cfg.former:
            nets[-1] = FORMER[cls](cfg.token, far, cfg.former, base=nets[-1], plans=plans).to(DEVICE)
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
    另外返回 stray：照旧打的局面里，这一批实际用了这一招的占多少，看有没有漏。
    手牌超过 8 张的局面规则不管，既没有 hint 也不算 calm。"""
    x, all_ = batch["x"], batch["act"]
    n, usual = len(all_), (batch["x"].nums[:, NUMS.index("n_hand")] <= N_HAND).nonzero()[:, 0]
    hints, calms, olds, strays = torch.full_like(all_, -1), torch.zeros(n, dtype=torch.bool, device=DEVICE), torch.zeros(n, USUAL, dtype=torch.half, device=DEVICE), 0
    for i in usual.split(size):
        joint, act = think(pick({"x": x}, i)["x"], old).joint(), all_[i]
        raw = Raw(reshaped(x.cards[i].long(), None, N_HAND)[0], x.nums[i])
        hint, near, used = torch.full_like(act, -1), torch.zeros_like(act, dtype=torch.bool), torch.zeros_like(act, dtype=torch.bool)
        if topic != "copy":
            hint, beats = advise(raw, joint.argmax(1)), sight(raw)[2]
            near, used = beats.any(1), (act < N_SUB) & ~beats.gather(1, act[:, None] % N_SUB)[:, 0]  # 必过的时候先出了小牌
        if topic != "blue":  # 两招都有意见时，先把牌抄了
            copy = copying(raw, joint)
            hint, near, used = torch.where(copy >= 0, copy, hint), near | (options(raw) == DEATH).any(1), used | (act >= 2 * N_SUB)
        calm = (hint < 0) & near
        hints[i], calms[i], olds[i], strays = hint, calm, joint.half(), strays + (calm & used).sum()
    return {"hint": hints, "calm": calms, "old": olds}, (strays / calms.sum().clamp(min=1)).item()


@torch.no_grad()
def making_room(old, batch, size=1024):
    """腾槽的教材，和 lesson 一样返回三列和 stray，见 dig.clearing。手牌几张的局面都管。
    calm 是正要过关、槽里也有塔罗牌、可是不用腾槽的局面。那里只按住“出牌、弃牌、用哪张塔罗牌”各占多大机会，出哪几张不管，所以 old 只有 4 列。"""
    x, n = batch["x"], len(batch["act"])
    hint, calm, top = torch.full((n,), -1, device=DEVICE), torch.zeros(n, dtype=torch.bool, device=DEVICE), torch.zeros(n, 4, dtype=torch.half, device=DEVICE)
    for i in torch.arange(n, device=DEVICE).split(size):
        part = pick({"x": x}, i)["x"]
        out = think(part, old)
        (hint[i], calm[i]), top[i] = clearing(part.raw(), out, old), out.top().half()
    return {"hint": hint, "calm": calm, "old": top}, ((calm & (what(batch["act"])[0] >= 2)).sum() / calm.sum().clamp(min=1)).item()


CALM = 0.3


@torch.no_grad()
def spending(old, batch, size=8192):
    """最后一家店的教材，和 lesson 一样返回 hint、calm、old 三列。old 是还没开始练的商店网络。
    hint  第 8 底注、下一个就是 Boss，old 想离店、又还有别的事可做：剩下的事里它最想做的那件，不走也不卖。打过这个 Boss 就通关，剩下的钱没有用；
          不让走又让它卖的话，它会把手里留着的牌卖光，反而更差，见 lastshop.more。有能重抽 Boss 的优惠券时钱还有用，不管；
    calm  第 7、8 底注的其他店：照 old 的打法轻轻按住（CALM 的力度），免得一路买到底。不按死：那里走得也偏早，见 nextstep.credits。"""
    x, n = batch["x"], len(batch["act"])
    does = lambda at: x.valid & (x.item[..., at] > 0)
    leave, ante = does(KINDS["leave_shop"]), x.glob[:, ANTE_COLS]
    free = x.valid & ~leave & ~does(FRESH + 1 + NEW_KINDS["sell"])
    again = (x.glob[:, [GHOST_GLOB_F + TICKETS.index(v) for v in ("v_directors_cut", "v_retcon")]] > 0).any(1)
    last = leave.any(1) & (ante[:, 7] > 0) & (x.glob[:, BOSS_COL] > 0)
    hint, calm, olds = torch.full((n,), -1, device=DEVICE), leave.any(1) & (ante[:, 6:] > 0).any(1) & ~last, torch.zeros(x.valid.shape, dtype=torch.half, device=DEVICE)
    for i in ((last & ~again & free.any(1)) | calm).nonzero()[:, 0].split(size):
        olds[i] = (joint := think(pick({"x": x}, i)["x"], old).joint()).half()
        stop = last[i] & leave[i].gather(1, joint.argmax(1)[:, None])[:, 0]
        hint[i] = torch.where(stop, joint.masked_fill(~free[i], -1e9).argmax(1), -1)
    return {"hint": hint, "calm": calm * CALM, "old": olds}


@torch.no_grad()
def follow(net, batch, most=2000):
    """规则有建议的局面里抽一些，策略照建议做的概率平均多大。"""
    i = (batch["hint"] >= 0).nonzero()[:, 0][:most]
    if not len(i):
        return None
    b = pick(batch, i)
    return think(b["x"], net).joint().gather(1, b["hint"][:, None]).exp().mean().item()


def adam(net, lr, former_lr):
    """优化器。接了 Transformer 时，它和旧网络各用各的学习率。"""
    new = [p for name, p in net.named_parameters() if hasattr(net, "core") and not name.startswith("base.")]
    old = [p for name, p in net.named_parameters() if not hasattr(net, "core") or name.startswith("base.")]
    groups = [{"params": ps, "lr": rate, "top": rate} for ps, rate in ((old, lr), (new, former_lr)) if ps]
    return torch.optim.Adam(groups, fused=DEVICE.type == "cuda")


def rewind(cfg, out):
    """回到第 --resume 次更新：(存档, 那时的记录, 要跳过几批开局)。存档以后的记录删掉。"""
    if not cfg.resume:
        return None, {}, 0
    assert cfg.flow and not cfg.critic and not cfg.practice and not cfg.deep, "--resume 只支持 --flow 这种训练"
    f = out / "metrics.jsonl"
    rows = [x for x in map(json.loads, f.read_text().splitlines()) if x["update"] <= cfg.resume]
    assert rows and rows[-1]["update"] == cfg.resume, "没有这次更新的记录"
    f.write_text("".join(json.dumps(x) + "\n" for x in rows))
    size = cfg.games + cfg.gift + len(cfg.drills)
    skip = (rows[-1]["launched"] + cfg.flow) // size + 2  # 存档以后又开过几局不知道，多跳一点，免得重复
    return torch.load(out / f"policy_{cfg.resume}.pt", map_location=DEVICE), rows[-1], skip


def train(cfg, out):
    torch.manual_seed(cfg.seed + 1_000 * cfg.resume)
    torch.use_deterministic_algorithms(True)
    saved, last, skip = rewind(cfg, out)
    start, far = saved or snapshot(cfg.start), cfg.goal if cfg.goal > 2 else 0  # far：按底注分开给分、分开估价
    crew = Crew(cfg.goods, cfg.goal, cfg.crew) if cfg.crew and not cfg.practice and not cfg.deep else None  # 趁还没建网络就分，子进程占的内存少
    assert cfg.topic in ("blue", "copy", "both", "room")
    assert not cfg.plans or far and crew and not cfg.critic and len(cfg.plans.split(",")) <= len(PLANS), "--plans 要打完整对局，要分进程，不能和 --critic 一起用"
    kinds = range(len(cfg.plans.split(",")) if cfg.plans else 1)  # 有哪几种打法
    assert not cfg.flow or crew and far and not cfg.easy, "--flow 要分进程，要打完整对局，不能和 Boss 练习、从半路接着打、调低目标分一起用"
    assert not cfg.drill or cfg.flow and cfg.pool, "--drill 要和 --flow、--pool 一起用"
    launcher_ = launcher(cfg, skip)
    stream = Crew(cfg.goods, cfg.goal, cfg.crew, launcher_).flow(cfg.flow) if cfg.flow else None
    play, shop = build(start, far, cfg)
    before = deepcopy(play).eval() if cfg.teach else None  # 出教材要对照没开始练的策略
    early = deepcopy(shop).eval() if cfg.last else None
    leads = {}
    if cfg.mentors:
        from .vote import pool  # vote 要用到这个文件的下游，只能到这里才导入

        leads = dict(zip(("play", "shop"), pool(cfg.mentors.split(","))))
    worth = torch.from_numpy(worths(cfg.curve, cfg.goal)).to(DEVICE) if far else None
    for net in (play, shop) if far else ():
        net.far.worth.copy_(worth)
        if cfg.plans:
            # 往后看一步时，始终告诉它按指定的打法又改了多少；到时候撤掉的只是得分（见下面的 bonus）。两样一起撤的话，网络分辨打法的线索也没了，
            # 四种打法当场变回同一种，就看不出持续改造划不划算。留着线索，它可以照做，也可以学会不理
            net.far.bonus.fill_(cfg.bonus)
    spread, ease = last.get("spread", 0.2 if far else 1.0), cfg.ease  # spread：总分的起伏是原来的几倍，挑目标的随机程度跟着它调
    sides = {"play": (play, cfg), "shop": (shop, SimpleNamespace(**{**asdict(cfg), "lr": cfg.shop_lr, "epochs": cfg.shop_epochs, "minibatch": cfg.shop_minibatch}))}
    opts = {k: adam(net, c.lr, c.former_lr) for k, (net, c) in sides.items()}
    for k, state in (saved or {}).get("adam", {}).items():
        opts[k].load_state_dict(state)
    whole, drills = cfg.games + cfg.easy + cfg.gift, cfg.drills
    fresh = whole + len(drills)
    room = 120 * whole + sum(12 if short(k) else 60 for k in drills)
    # 一直补新局时，第一次更新样本最多，每局一百多行，一次留够
    plays, visits, begin, paused = Track(room if stream else 60 * cfg.games + 6 * cfg.practice), Track(room if stream else 40 * cfg.games), clock(), 0.0
    gym, deep = Practice(cfg.seed, goods=cfg.goods), Deep(cfg.seed, goods=cfg.goods)
    critic = Critic(deepcopy(play), deepcopy(shop), cfg.critic, cfg.critic_room, cfg.critic_lr) if cfg.critic else None
    seen, launched = Counter(), 0
    begin -= last.get("seconds", 0.0)
    seen.update({k: sum(x[k]["free"] for x in map(json.loads, (out / "metrics.jsonl").read_text().splitlines())) for k in sides} if saved else {})

    def keep(u):
        state = {"net": play.state_dict(), "shop": shop.state_dict(), "config": {**asdict(cfg), "draws": True}, "seen": u}
        torch.save(state | ({"adam": {k: o.state_dict() for k, o in opts.items()}} if 0 < u < cfg.updates else {}), out / f"policy_{u}.pt")  # 中途的存档带上优化器，断了好接着练

    def check(u, roots):
        nonlocal paused
        t = clock()
        r = contest(play, shop, crew, roots) if crew else run(roots, greedy(play), None, f"ante{cfg.goal}", shopping(shop, play, cfg.goods), cfg.goods)
        np.savez_compressed(out / f"roots_{u}.npz", **r)
        for k in kinds[1:] if u and not cfg.brief else ():  # 同样的开局，换一种打法再打一遍。起点还不认得条件，不用打
            other = contest(play, shop, crew, roots, [(x, None, 1.0, k) for x in roots])
            np.savez_compressed(out / f"roots_{u}_{PLANS[k]}.npz", **other)
            p = antes(other, cfg.goal)
            print(f"    {NAMES[k]}：过各底注 {' '.join(f'{x:.1%}' for x in p)} | 平均过 {sum(p):.2f} 个 | 牌组改到 {other['built'].mean():.1%}", flush=True)
            with (out / "plans.jsonl").open("a") as f:
                f.write(json.dumps({"update": u, "plan": PLANS[k], "antes": p, "built": float(other["built"].mean())}) + "\n")
        keep(u)
        if critic and u == cfg.updates:
            torch.save({k: net.state_dict() for k, net in critic.nets.items()}, out / f"critic_{u}.pt")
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

    midway = splits.DEV_PILOT[:1024] if cfg.plans else splits.DEV_PILOT  # 每种打法都要打一遍，中途各打一半就够看趋势
    if not saved:
        check(0, midway) if cfg.first else keep(0)
    elif not leads:  # 刚续上时先打完的都是短的局，这一批不用，和平时第二次更新起的样本才一样
        roll_on(play, shop, stream, plays, visits, cfg.heat * spread, fresh)
    for u in range(cfg.resume + 1, cfg.updates + 1):
        t, bonus = clock(), cfg.bonus * strength(u, cfg.updates, cfg.hold, cfg.drop)
        watch = lambda i: gym.watch if cfg.practice else deep.watch if cfg.deep and i < cfg.games else None
        if stream:
            ids, passed, made = roll_on(play, shop, stream, plays, visits, cfg.heat * spread, fresh)
            launched, place, bosses, fights = skip * fresh + int(ids[-1]) + 1, ids % fresh, [], []
        else:
            starts = [(splits.train_root(cfg.seed, launched + i), *how) for i, how in enumerate(openings(cfg, ease, u))]
            launched += fresh
            bosses, fights = gym.launch(cfg.practice) if cfg.practice and gym.doors else ([], [])
            begun, later = deep.launch(cfg.deep)
            games = crew.start(starts) if crew else [Game(Env(*x[:3]), None, watch(i), goods=cfg.goods) for i, x in enumerate(starts)] + fights + later
            passed = rollout(play, shop, games, plays, visits, cfg.goods, cfg.heat * spread, cfg.goal)
            made = games.built if crew else np.zeros(len(passed))
            deep.learn(begun, passed[fresh + len(fights) :])
            place = np.arange(len(passed))
        over = passed >= 0
        plain, eased, gifted = (over & (place >= a) & (place < b) for a, b in ((0, cfg.games), (cfg.games, cfg.games + cfg.easy), (cfg.games + cfg.easy, whole)))
        stopped = np.array([bool(stream and stream.over.get(i, {}).get("stopped")) for i in ids.tolist()]) if stream else np.zeros(len(passed), bool)
        won = (passed >= cfg.goal).astype(np.float32)
        gym.learn(bosses, won[fresh:] if bosses else [])
        outcome = (passed[:, None] > np.arange(cfg.goal)).astype(np.float32) if far else won
        ends = np.concatenate([outcome, made[:, None].astype(np.float32)], 1) if cfg.plans else outcome
        # 提前停下的练习没有输赢：出牌一方拿下一家店的估价当结果；商店一方最后那次决策就是那家店，当成没打完，不进策略损失
        after = np.where(stopped[:, None], tails(visits, len(passed)), ends) if stopped.any() else ends
        batch = {
            k: track.batch(end, cfg.lam, worth, ~over | cut if stream else None, critic and partial(critic.value, k), bonus)
            for k, track, end, cut in (("play", plays, after, False), ("shop", visits, ends, stopped))
        }
        if far:
            spread = float((outcome[plain] @ worths(cfg.curve, cfg.goal)).std() / 0.45)
        if cfg.easy:
            through = won[eased].mean()
            ease = min(1.0, ease * 1.05 if through > 0.2 else ease / 1.05 if through < 0.1 else ease)
        t_update, row = clock(), {"update": u, "won": float(won[plain].mean()), "launched": launched}
        if u == cfg.resume + 1 or u % min(cfg.check, cfg.save or cfg.check) == 1:  # 按采样时的分批重算，概率比应该是 1。采样用的是编译过的代码，它要是还在用旧参数，这里会发现
            row["ratio error"] = max(ratio_error(sides[k][0], batch[k], [len(w) for w in track.who]) for k, track in (("play", plays), ("shop", visits)))
            most = 1e-3 if u == cfg.resume + 1 else 5e-2 if hasattr(play, "core") else 1e-2  # Transformer 用半精度，打分越练越大，舍入误差跟着变大；和更新时容许的 0.2 比仍然很小
            assert row["ratio error"] < most, f"第 {u} 次更新前，概率比偏离 1 达 {row['ratio error']:.1e}"
        if far:
            row |= {"antes": outcome[plain].mean(0).round(4).tolist(), "spread": round(spread, 4)}
        if cfg.plans:  # 原样开局的局里，每种打法：几局，过各底注的比例，牌组改到几成
            chose = np.array([launcher_(int(i))[3] for i in ids]) if stream else np.array([x[3] for x in starts])
            row |= {"bonus": round(bonus, 4), "plans": {PLANS[k]: [int(on.sum()), outcome[on].mean(0).round(4).tolist(), round(float(made[on].mean()), 4)] for k in kinds if (on := plain & (chose == k)).any()}}
        if cfg.easy:
            row |= {"easy": outcome[eased].mean(0).round(4).tolist(), "ease": round(ease, 4)}
        if cfg.gift:
            row |= {"gift": outcome[gifted].mean(0).round(4).tolist()}
        if drills:  # 每个名目：{Boss: [过了的, 总数]}；一直打到底的名目记平均过几个底注和通关几局
            kinds_, told = np.array([drills[k - whole] if k >= whole else "" for k in place.tolist()]), {}
            for k in dict.fromkeys(drills):
                mine = np.flatnonzero(over & (kinds_ == k))
                if short(k):
                    met = [(stream.over[int(ids[j])]["boss"], bool(stopped[j] or passed[j] >= cfg.goal)) for j in mine]
                    told[k] = {b: [sum(w for x, w in met if x == b), sum(x == b for x, _ in met)] for b in sorted({x for x, _ in met})}
                else:
                    told[k] = [len(mine), round(float(passed[mine].mean()), 3), int((passed[mine] >= cfg.goal).sum())] if len(mine) else [0, 0.0, 0]
            row |= {"drill": told}
        if cfg.deep:  # 从第几底注开始的局：过了这个底注的局数，总局数
            row |= {"deep": {a: [sum(int(p >= a) for p, b in zip(passed[fresh + len(fights) :], begun) if b == a), n] for a in deep.doors if (n := begun.count(a))}}
        teach = max(0.0, 1 - (u - cfg.warm - 1) / cfg.teach) if cfg.teach and u > cfg.warm else 0.0
        if cfg.teach:  # 规则有建议的局面占多少，策略在那里照做的机会平均多大，不该用的时候用了多少。力度减到 0 以后还看，才知道留没留下来
            text, stray = making_room(before, batch["play"]) if cfg.topic == "room" else lesson(before, batch["play"], cfg.topic)
            batch["play"] |= text
            row |= {"teach": round(teach, 3), "told": (text["hint"] >= 0).float().mean().item(), "follow": follow(play, batch["play"]), "stray": stray}
        push = max(0.0, 1 - (u - cfg.warm - 1) / cfg.last) if cfg.last and u > cfg.warm else 0.0
        if cfg.last:  # 该接着买的时候，照做的机会平均多大
            batch["shop"] |= spending(early, batch["shop"])
            row |= {"last": round(push, 3), "stay": follow(shop, batch["shop"])}
        n = u - cfg.warm  # 学老师的力度：头 imitate 次更新是 1，只学不练；之后 fade 次减到 0，边学边练
        led = 0.0 if not leads or n < 1 else 1.0 if n <= cfg.imitate else max(0.0, 1 - (n - cfg.imitate) / (cfg.fade + 1))
        if leads:
            row |= {"led": round(led, 3)}
        if critic:  # 先估价再练，免得它已经看过这批牌局的结果
            for k, track in (("play", plays), ("shop", visits)):
                critic.keep(k, track.states(), np.concatenate(track.who), outcome, over)
            row["judge"] = {k: round(critic.learn(k, min(cfg.critic_steps, 3 * critic.shelves[k].n // 1024 + 1)), 4) for k in sides}
        torch.cuda.empty_cache()  # 采样留下的碎块还给显卡。不还的话一个训练占着 4 GB，实际只用 2 GB
        for k, (net, c) in sides.items():
            rise = min(1.0, (u - cfg.warm) / cfg.ramp) if cfg.ramp and u > cfg.warm else 1.0
            for group in opts[k].param_groups:
                group["lr"] = group["top"] * rise * (1 - (u - 1) / cfg.updates)  # 线性降到 0
            row[k] = {"rows": len(batch[k]["act"]), "free": int(batch[k]["free"].sum()), **update(net, opts[k], batch[k], c, u > cfg.warm, teach if k == "play" else push, leads.get(k), led, n > cfg.imitate)}
            seen[k] += row[k]["free"]
        row |= {"practice": {b: [float(w), n] for b in BOSSES if (n := bosses.count(b)) for w in [sum(x for x, y in zip(won[fresh:], bosses) if y == b)]}}
        row |= {"seconds": round(clock() - begin - paused, 1), "rollout": round(t_update - t, 2), "learn": round(clock() - t_update, 2)}
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if u == cfg.updates:
            check(u, midway if cfg.brief else splits.DEV if cfg.dev == "main" else splits.DEV_PILOT)
        elif u % cfg.check == 0:
            check(u, midway)
        elif cfg.save and u % cfg.save == 0:
            keep(u)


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

- 两个网络一起训练，从 {cfg.start} 接着练{('', '，加上塔罗牌', '，加上塔罗牌和标准包', '，加上塔罗牌、标准包和幻灵包', '，加上塔罗牌、标准包、幻灵包和优惠券', '，加上塔罗牌、标准包、幻灵包、优惠券和跳盲', '，加上塔罗牌、标准包、幻灵包、优惠券、跳盲，拆包时能用手里的牌')[cfg.goods]}。{reward}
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
    if not cfg.resume:
        out.mkdir(parents=True)  # 已有同名结果就报错，不覆盖
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    train(cfg, out)
    record(cfg, out)


if __name__ == "__main__":
    main()
