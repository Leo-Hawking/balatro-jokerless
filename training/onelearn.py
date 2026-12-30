"""训练合成一个的网络（onenet.py）。三步：先模仿第一版，再放开全部动作，然后接着强化训练。

    python -m training.onelearn copy T8-r1-mean-new --seed 211 --tag copy              # 模仿，默认设置约 65 分钟，存成 T8-one-s211-copy
    python -m training.onelearn open T8-one-mean --seed 216 --tag open                 # 放开全部动作、示范天文台，约 8 分钟，存成 T8-one-s216-open
    python -m training.onelearn train T8-one-s215-copy --seed 212 --pool 111 --tag a   # 强化训练 22 次更新，约 23 分钟，存成 T8-one-s212-a。三次训练、取平均、考试一起跑，用 python -m training.rounds go

现在用的 T8-one-s215-copy 是分两段学的，一共 45 分钟：先按默认设置学 6 轮就停下（每轮 2 到 3 分钟，比预计的慢），再从那里接着学 14 轮，每轮少打一半的局：
    python -m training.onelearn copy T8-r1-mean-new --begin T8-one-s211-copy --seed 215 --tag copy --updates 14 --led 0 --games 240 --steps 360 --pairs 256 --keep 6 --lr 0.0012 --save 7

模仿（copy）：新网络从零开始，参数和旧网络对不上，不能照抄，只能照着学。老师（两个旧网络）在每个局面给出每种做法的把握和各底注的机会，学生往那边靠。
- 头几轮由老师来打，局面从一开始就像样；后面换学生自己打，它自己会走到的局面才学得到。
- 塔罗牌用在哪几张上，靠价值头比较“用了以后”的局面。这种差别很小，所以另外拿“随便改一张牌”的局面，专门对价值差。
- 老师没有的新动作（盲注里卖牌、用愚者等），一共给 NEW 的机会，不然以后永远试不到。星球牌老师是进盲注前自动用掉的，照着写成“马上用掉”。

放开（open）：引擎允许的动作全部给它选（shopnet.unrestricted）。新选项它没见过，打分是乱的，所以先照着放开以前的自己学一小段：
- 原来的选项之间比例不变，新选项一共给 NEW 的机会，好都试到。只有货架、槽位的打分和从没出现过的那几列输入能动（loosened），盲注里怎么出牌、怎么估价一点不变。
- 天文台另外示范，因为平时能买到的局只有 4%：能买就买；主力牌型的星球买来留着，留到槽位放满；槽位里的不急着用、不卖。
  只在主力牌型到了 STEADY 级以后才这样教：顺子 4 级升 5 级，分数约 ×1.45，已经不如留着的 ×1.5。示范只在这里做，之后留几张、什么时候用掉，全看输赢。

强化训练（train）：只奖励通关，打过第 8 底注得 1，其余都是 0。每次更新的牌局配比和 joint 一样，另加一样天文台练习（pool 的 scope）。和 joint 的差别是：
- 价值头照旧估“打过每个底注的机会”，但只有最后一个底注的算进奖惩，别的只是帮它看懂局面。
- 一局的全部决定按真实先后连成一条线算奖惩（chain）。过关的下一步就是进店，不再各跳各的。
- 出牌和商店的样本混在同一批里更新同一个网络。
- 打法一次改动超过第二轮训练见过的最大幅度（CAP）时，学习率减半。
"""

import argparse
import json
from collections import deque
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
from torch import nn

from . import onenet
from .ante_one import code_version
from .ante_two import DATA, snapshot
from .crew import Crew, priced
from .encoding import (
    CODE, DEVICE, FIELDS, HOLD, N_DECK, N_HAND, N_HOLD, N_LEVELS, N_SUB, NUMS, OBSERVATORY, OUTLOOK, PAD, SLOT_F, T, TAROTS, TICKETS, Raw, by_width, one_hot, quick_features, rows, upload, width,
)  # fmt: skip
from .joint import Config, Track, credit, launcher, roll_on
from .models import BLOCKED
from .onenet import OneNet, aim, trimmed, what
from .ppo import clock, judge, pick, plainly, ratio_error, value_only
from .rewards import worths
from .runner import FREE, HANDY, Stock
from .schools import pair
from .shopnet import AWAY_COL, BOSS_COL, CARDS, DOOR_COL, FRESH, KINDS, LAST, LAST_KINDS, NEW_KINDS, OWNED_COLS, TICKET_COLS
from .tarot import AIMED, Packed, allowed, apply, decide, dressed, nothing, options, pack, settled, worth

ONE, OPENED = Stock(HANDY, one=True), Stock(FREE, one=True)  # 模仿时商店开放到哪一档；放开以后
ALL = {k: 1 for k in ("tarot", "standard", "spectral", "voucher", "skip", "handy")}
COPIED, CURVE, GOAL = "exp1.5", "last", 8  # 模仿时价值按第一版的曲线加权，和老师一样；放开以后只奖励通关
NEW = 0.02  # 模仿、放开时，老师没有的新动作一共占多大机会
CAP = {"play": 0.009, "shop": 0.014}  # 第二轮三次训练里，打法一次改动最大的幅度（KL）


class Mix(Config):
    """每次更新开哪些局，写法和 joint 一样，只是出牌和商店是同一个网络。"""

    goods = property(lambda self: ONE)


class Wide(Mix):
    """全部动作都放开的。"""

    goods = property(lambda self: OPENED)


# ---------------------------------------------------------------- 模仿


def as_teacher_sees(x):
    """同一批盲注局面，写成旧的出牌网络看的样子：没有后面三段，最多两种塔罗牌。"""
    return Packed(x.cards, x.nums[:, : HOLD.start], x.use[:, :2], x.can_use[:, :2], x.maybe)


def translated(x, joint):
    """老师（旧出牌网络）对每种动作的对数概率 → 学生动作次序下的概率。

    老师说“用第几种塔罗牌”，学生说“用第几个槽位”，有两张一样的算在前一张上。槽位里有星球牌时，老师那边会自动用掉，所以写成马上用掉第一张。
    新动作一共占 NEW：卖掉任何一张、用掉老师不会用的那些。没有新动作可做的局面不分。"""
    n, old = len(joint), joint.exp().float()
    key = x.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F))[..., 0].long()
    kinds = options(Raw(x.cards, x.nums))[:, :2]
    use = old.new_zeros(n, N_HOLD)
    for k in range(2):
        same = (key - 1 == kinds[:, k, None]) & (kinds[:, k, None] >= 0)
        use += torch.where(same & (same.long().cumsum(1) == 1), old[:, 2 * N_SUB + k, None], 0.0)
    want = torch.cat([old[:, : 2 * N_SUB], use, torch.zeros_like(use), old[:, 2 * N_SUB + 2 :]], 1)
    planet = key > len(TAROTS)
    first = planet & (planet.long().cumsum(1) == 1)
    has = planet.any(1, keepdim=True)
    want = torch.where(has, 0.0, want)
    want[:, 2 * N_SUB : 2 * N_SUB + N_HOLD] += first.float()
    facts, (kinds3, can) = x.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F)), (options(Raw(x.cards, x.nums)), x.can_use)
    ready = ((key[:, :, None] - 1 == kinds3[:, None]) & (kinds3 >= 0)[:, None] & can[:, None]).any(-1) | (facts[..., 5] > 0)
    fresh = torch.cat([ready, key > 0], 1) & (want[:, 2 * N_SUB : 2 * N_SUB + 2 * N_HOLD] == 0)
    count = fresh.sum(1, keepdim=True)
    want = want / want.sum(1, keepdim=True).clamp(min=1e-9) * torch.where(count > 0, 1 - NEW, 1.0)
    want[:, 2 * N_SUB : 2 * N_SUB + 2 * N_HOLD] += fresh * NEW / count.clamp(min=1)
    return want


TOP = 48  # 老师的概率只存最大的这么多种动作，剩下的合起来通常不到千分之一


class Lessons:
    """一轮采样得到的教材。盲注：局面、老师最想做的 TOP 种动作和各占多大机会、老师估的各底注机会；商店同理，20 格全存。"""

    def __init__(self):
        self.fights, self.shops = [], []

    def done(self):
        cat = lambda xs: type(xs[0])(*(None if f[0] is None else torch.cat(f) for f in zip(*xs)))
        self.fight, self.shop = (tuple(cat(part) if isinstance(part[0], tuple) else torch.cat(part) for part in zip(*side)) for side in (self.fights, self.shops))
        self.fights = self.shops = None
        return self


def plain(now):
    """一批局面里给出牌网络看的部分，写成旧网络看的样子。"""
    cut = lambda raw: (raw[0], raw[1][:, : HOLD.start], raw[2])
    return now._replace(opening=cut(now.opening), tried=cut(now.tried))


@torch.no_grad()
def lead(net, teachers, squad, games, heat, mine):
    """打 games 局，每个局面都问老师。mine 是学生自己打：它按自己的概率抽、自己挑目标；不然由老师打，商店里估价也用老师的。返回教材。"""
    play, shop = teachers
    out, agree = Lessons(), {"play": [], "shop": []}
    squad.over = {}
    draw = lambda p: torch.multinomial(p, 1)[:, 0]
    while (now := squad.look()) and len(squad.over) < games:
        shops, hands = [], []
        if len(now.shops):
            told, at = priced(play, plain(now), heat)
            lesson = shop(told)
            want = lesson.logp.exp().float()
            x, spot = priced(net, now, heat) if mine else (told, at)
            choice = net(x)
            act = draw(choice.logp.exp()) if mine else draw(want)
            open_ = x.valid.sum(1) > 1
            agree["shop"].append((choice.logp.argmax(1) == want.argmax(1))[open_].float())
            out.shops.append((x._replace(item=x.item.half()), want, lesson.view.chance[:, :GOAL].float()))
            shops = list(zip(act.tolist(), spot.gather(1, act[:, None])[:, 0].tolist()))
        if len(now.hands):
            raw = upload(*now.raw)
            x = pack(raw)
            lesson = decide(as_teacher_sees(x), play)
            want, choice = translated(x, lesson.joint()), decide(x, net)
            joint = choice.joint()
            act = draw(joint.exp()) if mine else draw(want)
            agree["play"].append((joint.argmax(1) == want.argmax(1)).float())
            p, i = want.topk(TOP, 1)
            out.fights.append((x.wide(), i.int(), p.half(), lesson.view.chance[:, :GOAL].float()))
            kind, sub = what(act)
            sub = aim(net, raw, kind, sub, heat) if mine else aim(play, raw, kind, sub, heat, trimmed)
            hands = list(zip(kind.tolist(), sub.tolist()))
        squad.act(shops, hands)
    return out.done(), {k: torch.cat(v).mean().item() for k, v in agree.items()}


_AIMED = torch.tensor([T[k] for k in AIMED], device=DEVICE)


def tweaked(raw, rng):
    """每个盲注局面改一处，返回改过的局面和改成了的是哪些行。七成是随便用一张塔罗牌：槽位里有的一半机会用槽位里的，别的当成包里的；三成是往牌组里加一张随便的牌。"""
    n, w = len(raw.cards), width(raw.cards)
    held = options(raw)
    tarot = torch.where((held[:, 0] >= 0) & (torch.rand(n, device=DEVICE, generator=rng) < 0.5), held[:, 0], _AIMED[torch.randint(len(_AIMED), (n,), device=DEVICE, generator=rng)])
    ok = allowed(raw.cards[:, :w], tarot[:, None], raw.nums[:, NUMS.index("forced")])[:, 0]
    some = ok.any(1)
    target = torch.multinomial(torch.where(some[:, None], ok.float(), 1.0), 1, generator=rng)[:, 0]
    mine = torch.where((held == tarot[:, None]).any(1), tarot, -1)
    new = apply(raw, tarot, torch.where(some, target, 0), mine)
    add = torch.rand(n, device=DEVICE, generator=rng) < 0.3
    free = (raw.cards[:, w : w + N_DECK] >= PAD).sum(1) > 0
    spot = w + (raw.cards[:, w : w + N_DECK] < PAD).sum(1).clamp(max=N_DECK - 1)
    cards, nums = raw.cards.clone(), raw.nums.clone()
    cards[torch.arange(n, device=DEVICE), spot] = _RANDOM_CARDS[torch.randint(len(_RANDOM_CARDS), (n,), device=DEVICE, generator=rng)]
    nums[:, NUMS.index("n_unseen")] += 1
    nums[:, NUMS.index("n_deck")] += 1
    use = add & free
    return Raw(torch.where(use[:, None], cards, new.cards), torch.where(use[:, None], nums, new.nums), raw.maybe), torch.where(use, True, some)


def _random_cards(n=20_000):
    """标准包里会出的那种牌：四成带强化，一成带版本，两成带蜡封。"""
    rng = np.random.default_rng(5)
    some = lambda names, p: names[1 + rng.integers(len(names) - 1)] if rng.random() < p else None
    return torch.tensor([CODE[FIELDS[0][rng.integers(4)], int(rng.integers(2, 15)), some(FIELDS[2], 0.4), some(FIELDS[3], 0.1), some(FIELDS[4], 0.2), False, False] for _ in range(n)], device=DEVICE)


_RANDOM_CARDS = _random_cards()


def shares(joint, idx, p):
    """学老师的损失：Σ 老师的机会 × (老师的对数机会 − 学生的)。"""
    p = p.float()
    return (p * (p.clamp(min=1e-6).log() - joint.gather(1, idx.long()).clamp(min=-50))).sum(1)


def price_gap(net, teacher, some, dice):
    """价值差的损失：手牌 8 张以内、没有暗牌的，改一处，前后各估一次。返回损失、误差的平方、老师的差的平方。"""
    raw = next(part for _, part in by_width(settled(some._replace(cards=some.cards.long()))) if width(part.cards) == N_HAND)
    new, ok = tweaked(raw, dice)
    both = Raw(torch.cat([raw.cards, new.cards]), torch.cat([raw.nums, new.nums]))
    t0, t1 = worth(teacher, trimmed(both)).chunk(2)
    s0, s1 = net(dressed(both, quick_features(both), *nothing(both))).value.chunk(2)
    d_s, d_t = (s1 - s0)[ok], (t1 - t0)[ok]
    usual = d_t.square().mean().sqrt().clamp(min=1e-4)  # 改一处，老师的估价一般变多少。差别按它来量，所以不用另定刻度
    gap = nn.functional.smooth_l1_loss(d_s / usual, d_t / usual) + nn.functional.smooth_l1_loss(s1[ok] / 0.1, t1[ok] / 0.1)
    return gap, (d_s - d_t).square().mean(), d_t.square().mean()


def study(net, opt, teacher, shelf, steps, size, rng, dice, pairs):
    """从最近几轮的教材里抽小批来学。pairs 是每批另外比几对价值差，0 是不比。返回各项损失的平均。"""
    logs = []
    for _ in range(steps):
        a, b = shelf[rng.integers(len(shelf))], shelf[rng.integers(len(shelf))]
        x, idx, p, chance = a.fight
        i = torch.randint(len(idx), (size,), device=DEVICE, generator=dice)
        out = plainly(type(x)(*(None if f is None else f[i] for f in x)), net)
        apart = shares(out.joint(), idx[i], p[i]).mean()
        view = lambda o, c: (nn.functional.binary_cross_entropy_with_logits(o.view.logit, c.clamp(0, 1), reduction="none") * o.view.ahead * (c >= 0)).sum(1).mean()  # 写成 -1 的是老师不懂的
        far = view(out, chance[i])
        v, want, told = b.shop
        j = torch.randint(len(want), (size,), device=DEVICE, generator=dice)
        got = net(type(v)(*(f[j].float() for f in v[:2]), *(f[j] for f in v[2:])))
        shop = (want[j] * (want[j].clamp(min=1e-6).log() - got.logp.clamp(min=-50))).sum(1).mean()
        seen = view(got, told[j])
        gap, off, usual = price_gap(net, teacher, rows(Raw(x.cards, x.nums, x.maybe), torch.randint(len(idx), (pairs,), device=DEVICE, generator=dice)), dice) if pairs else apart.new_zeros(3)
        loss = apart + shop + 0.5 * (far + seen + gap)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        logs.append(torch.stack([apart, shop, far, seen, gap, off, usual]).detach())
    x = torch.stack(logs).mean(0).tolist()
    return dict(zip(("apart", "shop", "far", "seen", "gap"), x)) | {"gain_error": (x[5] / max(x[6], 1e-12)) ** 0.5}


@dataclass(frozen=True)
class Copy:
    start: str
    seed: int = 211
    tag: str = "copy"
    begin: str = ""  # 从哪次模仿的最后一份存档接着学，空的是从零开始
    updates: int = 30
    led: int = 8  # 头几轮由老师打
    games: int = 480  # 每轮打完几局，其中 1/8 开局白送牌组
    steps: int = 300
    size: int = 1024
    pairs: int = 320
    keep: int = 5  # 留最近几轮的教材
    lr: float = 1.5e-3
    heat: float = 0.01
    flow: int = 1024
    crew: int = 8
    save: int = 6


def settings(cfg):
    """存进存档的设置：考试时照它决定商店开放到哪一档。"""
    old = isinstance(cfg, Copy)
    return {**ALL, "one": 1, "open": int(not old), "draws": True, "goal": GOAL, "curve": COPIED if old else CURVE, **asdict(cfg)}


def copy(cfg):
    out = DATA / f"T8-one-s{cfg.seed}-{cfg.tag}"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    torch.manual_seed(cfg.seed)
    fresh, gift = cfg.games - cfg.games // 8, cfg.games // 8
    launch = launcher(Mix(seed=cfg.seed, games=fresh, gift=gift, recipe=3, goal=GOAL, flow=cfg.flow, **ALL))
    crew = Crew(ONE, GOAL, cfg.crew, launch).flow(cfg.flow)
    teachers = pair(cfg.start)
    net = onenet.load(snapshot(cfg.begin)["one"]) if cfg.begin else OneNet(goal=GOAL).to(DEVICE)
    net.far.worth.copy_(torch.from_numpy(worths(COPIED, GOAL)))
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, fused=DEVICE.type == "cuda")
    shelf, rng, dice, begun = deque(maxlen=cfg.keep), np.random.default_rng(cfg.seed), torch.Generator(DEVICE).manual_seed(cfg.seed), clock()
    for u in range(1, cfg.updates + 1):
        t = clock()
        some, same = lead(net, teachers, crew, cfg.games, cfg.heat, u > cfg.led)
        shelf.append(some)
        t1 = clock()
        for group in opt.param_groups:
            group["lr"] = cfg.lr * min(1.0, u / 2) * (1 - 0.97 * (u - 1) / (cfg.updates - 1))
        row = study(net, opt, teachers[0], shelf, cfg.steps, cfg.size, rng, dice, cfg.pairs)
        over = np.array([r["stage"] for i, r in crew.over.items() if i % cfg.games < fresh])
        row = {"update": u, "mine": u > cfg.led, "won": float((over == 24).mean()), "cleared": float((over // 3).mean()), "same": same, "rows": [len(some.fight[1]), len(some.shop[1])], **row,
               "rollout": round(t1 - t, 1), "learn": round(clock() - t1, 1), "seconds": round(clock() - begun, 1), "peak": round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEVICE.type == "cuda" else 0}  # fmt: skip
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"第 {u} 轮，{'学生' if row['mine'] else '老师'}打：打完的局平均过 {row['cleared']:.2f} 个底注，通关 {row['won']:.1%} | 选的和老师一样：出牌 {same['play']:.1%} 商店 {same['shop']:.1%}"
              f" | 差距：出牌 {row['apart']:.4f} 商店 {row['shop']:.4f}，价值差的误差 {row['gain_error']:.0%} | {row['seconds']:.0f} 秒", flush=True)  # fmt: skip
        if u % cfg.save == 0 or u == cfg.updates:
            torch.save({"one": net.state_dict(), "config": settings(cfg), "seen": u}, out / f"policy_{u}.pt")
    crew.close()


# ---------------------------------------------------------------- 放开全部动作

NOVEL = ("v_magic_trick", "v_illusion", "v_omen_globe", OBSERVATORY)  # 这次才让买的优惠券
STEADY = 4  # 主力牌型到了几级，天文台才示范留着
HELD_BACK, KEEP, TICKET = 0.02, 0.8, 0.6  # 示范时：槽位里的主力星球用掉、卖掉一共留多少机会；货架上的买来留着占多少；天文台摆出来时买它占多少
RARE = 8  # 少见又要紧的局面，教材里多抄几遍
EYE = OWNED_COLS.start + TICKETS.index(OBSERVATORY)  # 全局输入里“有天文台”那一列


def unseen(net):
    """从来没有出现过的输入（以前不让买的几张优惠券）清成 0：它们的权重还是随机的初始值，一打开就会乱推一把。"""
    with torch.no_grad():
        for v in NOVEL:
            k = TICKETS.index(v)
            net.trunk[0].weight[:, 10 * net.d + OWNED_COLS.start + k] = 0
            net.item[0].weight[:, TICKET_COLS.start + k] = 0
    return net


def loosened(net):
    """放开动作时能动的参数：货架上的东西怎么看、怎么打分，槽位里的牌怎么打分，主干里从没出现过的那几列。整个网络一起学的话，40 步就有 8% 的出牌和以前不一样。"""
    mask, first = torch.zeros_like(net.trunk[0].weight), net.trunk[0].weight
    mask[:, [10 * net.d + OWNED_COLS.start + TICKETS.index(v) for v in NOVEL]] = 1
    first.register_hook(lambda grad: grad * mask)
    return [first, *net.item.parameters(), *net.pick.parameters(), *net.keep.parameters()]


def fresh(x):
    """n × 选项：哪些是这次才放开的。从输入里认，不用另外带一份。"""
    kind = lambda table, name, at: x.item[..., at + table[name]] > 0
    buy, use, sell, skip = (kind(NEW_KINDS, k, FRESH + 1) for k in ("buy_card", "use", "sell", "skip_pack"))
    planet, card, pick = (x.item[..., len(KINDS) : len(KINDS) + N_LEVELS] > 0).any(-1), x.item[..., CARDS.stop - 1] > 0, kind(KINDS, "pick", 0)
    door = x.glob[:, DOOR_COL, None] > 0
    pack = (x.glob[:, AWAY_COL, None] > 0) & ~door
    stars, cards = ((pick & some).any(1, keepdim=True) for some in (planet, card))  # 拆的是星球包、标准包
    early = kind(LAST_KINDS, "reroll_boss", LAST.start) & (x.glob[:, BOSS_COL, None] == 0)
    ticket = (x.item[..., [TICKET_COLS.start + TICKETS.index(v) for v in NOVEL]] > 0).any(-1)
    return x.valid & (buy & (planet | card) | door & (use | sell) | pack & sell | (stars | cards) & use | stars & skip | early | ticket)


def main_hand(level, played):
    """主力牌型：等级最高的，一样高的看打过几次。返回是哪一种、到没到 STEADY 级。level 是等级减 1。"""
    main = (level * 1000 + played).argmax(1)
    return main, level.gather(1, main[:, None])[:, 0] > STEADY - 1.5


def held_back(logp, cut):
    """cut 标出来的几种动作一共只留 HELD_BACK 的机会，别的按原来的比例分。没有标的局面不变。"""
    rest, n = logp.masked_fill(cut, BLOCKED).log_softmax(1).exp().float(), cut.sum(1, keepdim=True)
    return torch.where(n > 0, rest * (1 - HELD_BACK) + cut * HELD_BACK / n.clamp(min=1), logp.exp().float())


def shop_lesson(x, logp, new):
    """店里、拆包时、选盲注时该照着学的概率。logp 是放开以前的自己（只看得到旧选项），new 是新选项。"""
    main, steady = main_hand(x.glob[:, :N_LEVELS] * 3, x.glob[:, N_LEVELS : 2 * N_LEVELS])
    on = ((x.glob[:, EYE] > 0) & steady)[:, None]
    star = x.valid & (x.item[..., len(KINDS) : len(KINDS) + N_LEVELS].gather(2, main[:, None, None].expand(-1, x.item.shape[1], 1))[..., 0] > 0)
    of = lambda name: x.item[..., FRESH + 1 + NEW_KINDS[name]] > 0
    want = held_back(logp, on & star & (of("use") | of("sell")) & ~new)
    new, some = new & ~(on & star), lambda which, share: (which / which.sum(1, keepdim=True).clamp(min=1), torch.where(which.any(1, keepdim=True), share, 0.0))
    ticket = x.valid & (x.item[..., TICKET_COLS.start + TICKETS.index(OBSERVATORY)] > 0)
    for part, share in (some(new, NEW), some(on & star & of("buy_card"), KEEP), some(ticket, TICKET)):
        want = want * (1 - share) + part * share
    return want


def main_stars(x):
    """盲注局面里，哪几个槽位放着该留的主力星球（n × N_HOLD）；哪些局面有天文台、主力牌型也到了 STEADY 级。"""
    glob, key = x.nums[:, OUTLOOK], x.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F))[..., 0].long()
    main, steady = main_hand(glob[:, :N_LEVELS] * 3, glob[:, N_LEVELS : 2 * N_LEVELS])
    on = (glob[:, EYE] > 0) & steady
    return on[:, None] & (onenet.HAND_OF[key] == main[:, None]), on


def fight_lesson(star, logp):
    """盲注里该照着学的概率：放开以前的自己怎么打就怎么打，只是 star 标出来的主力星球不急着用、不卖。"""
    cut = torch.zeros_like(logp, dtype=torch.bool)
    cut[:, 2 * N_SUB : 2 * N_SUB + 2 * N_HOLD] = torch.cat([star, star], 1)
    return held_back(logp, cut & (logp > -50))


def offered(x):
    """有望远镜、店里正摆着买得起的优惠券的局面各抄一份，把那张换成天文台。真遇到它的二十几局才有一局，几百局里凑不出几个教材。"""
    at = x.valid & (x.item[..., LAST.start + LAST_KINDS["buy_voucher"]] > 0)
    i = (at.any(1) & (x.glob[:, OWNED_COLS.start + TICKETS.index("v_telescope")] > 0) & (x.glob[:, EYE] == 0)).nonzero()[:, 0]
    some = type(x)(*(f[i] for f in x))
    item = some.item.clone()
    item[torch.arange(len(i)), at[i].int().argmax(1), TICKET_COLS] = one_hot(torch.tensor(TICKETS.index(OBSERVATORY)), len(TICKETS)).float().to(item)
    return some._replace(item=item)


@torch.no_grad()
def review(net, old, squad, games, heat, led=False):
    """学生自己打 games 局，每个局面都问放开以前的自己。led 是有天文台的局面改由示范来打：不这样的话，星球一到手就被它用掉，“手里留着星球打盲注”的局面一个也见不到。

    返回教材（写法和 lead 一样）和几个数：旧选项里选的和以前一样、新选项占多少机会；天文台摆出来时买它的机会；有天文台、主力牌型到了 STEADY 级时，摆出来的主力星球买来留着的机会、打盲注时手里平均留着几张主力星球。"""
    out, told = Lessons(), {"same": [], "new": [], "ticket": [], "keep": [], "play": [], "held": []}
    squad.over = {}
    draw = lambda p: torch.multinomial(p, 1)[:, 0]

    def teach(x):
        """老师在这些局面里该给的机会，记进教材。摆着主力星球的局面少，多记 RARE 遍。返回它、哪些选项是新的、哪些局面有天文台。"""
        new, eye = fresh(x), x.glob[:, EYE, None] > 0
        lesson = old(x._replace(valid=x.valid & ~new, item=x.item * ~new[..., None]))
        want = shop_lesson(x, lesson.logp, new)
        keep = eye & new & (x.item[..., FRESH + 1 + NEW_KINDS["buy_card"]] > 0) & (want > 0.3)
        i = torch.cat([torch.arange(len(want), device=DEVICE), keep.any(1).nonzero()[:, 0].repeat(RARE)])
        rows_ = x._replace(item=x.item.half()), want, torch.where(eye, -1.0, lesson.view.chance[:, :GOAL].float())
        out.shops.append((type(x)(*(f[i] for f in rows_[0])), rows_[1][i], rows_[2][i]))
        return want, new, eye, keep, lesson

    while (now := squad.look()) and len(squad.over) < games:
        shops, hands = [], []
        if len(now.shops):
            x, spot = priced(net, now, heat)
            p, (want, new, eye, keep, lesson) = net(x).logp.exp().float(), teach(x)
            told["same"].append(((p * ~new).argmax(1) == lesson.logp.argmax(1))[((x.valid & ~new).sum(1) > 1) & ~eye[:, 0]].float())
            told["new"].append((p * new).sum(1)[new.any(1)])
            told["keep"].append((p * keep).sum(1)[keep.any(1)])
            act = draw(torch.where(eye & led, want, p))
            if len((some := offered(x)).glob):
                teach(some)
                told["ticket"].append((net(some).logp.exp().float() * (some.item[..., TICKET_COLS.start + TICKETS.index(OBSERVATORY)] > 0)).sum(1))
            shops = list(zip(act.tolist(), spot.gather(1, act[:, None])[:, 0].tolist()))
        if len(now.hands):
            raw = upload(*now.raw)
            x = pack(raw)
            lesson, joint = decide(x, old), decide(x, net).joint()
            star, steady = main_stars(x)
            want, eye = fight_lesson(star, lesson.joint()), x.nums[:, OUTLOOK][:, EYE, None] > 0
            told["play"].append((joint.argmax(1) == want.argmax(1))[~eye[:, 0]].float())
            told["held"].append(star.sum(1)[steady].float())
            p, i = want.topk(TOP, 1)
            out.fights.append((x.wide(), i.int(), p.half(), torch.where(eye, -1.0, lesson.view.chance[:, :GOAL].float())))
            kind, sub = what(draw(torch.where(eye & led, want, joint.exp().float())))
            hands = list(zip(kind.tolist(), aim(net, raw, kind, sub, heat).tolist()))
        squad.act(shops, hands)
    return out.done(), {k: torch.cat(v).mean().item() for k, v in told.items()}


@dataclass(frozen=True)
class Open:
    start: str
    seed: int = 216
    tag: str = "open"
    pool: int = 112
    updates: int = 5
    games: int = 240  # 每轮打完几局，其中 1/8 开局白送牌组
    drill: str = "scope:120"
    steps: int = 300
    size: int = 1024
    keep: int = 3
    lr: float = 5e-4
    column: float = 1e-2  # 从没出现过的那几列从 0 学起，学习率单独给，不然几百步里几乎不动
    heat: float = 0.01
    flow: int = 768
    crew: int = 8


def told_off(told):
    return (f"旧选项里选的和以前一样 {told['same']:.1%}，出牌 {told['play']:.1%}；新选项一共占 {told['new']:.1%}；"
            f"摆出天文台时买它 {told['ticket']:.1%}，有了以后主力星球买来留着 {told['keep']:.1%}，打盲注时手里平均 {told['held']:.2f} 张")  # fmt: skip


def open_up(cfg):
    out = DATA / f"T8-one-s{cfg.seed}-{cfg.tag}"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    torch.manual_seed(cfg.seed)
    share = Wide(seed=cfg.seed, games=cfg.games - cfg.games // 8, gift=cfg.games // 8, recipe=3, goal=GOAL, flow=cfg.flow, drill=cfg.drill, pool=cfg.pool, **ALL)
    crew = Crew(OPENED, GOAL, cfg.crew, launcher(share)).flow(cfg.flow)
    old, net = (unseen(onenet.load(snapshot(cfg.start)["one"])) for _ in range(2))
    net.far.worth.copy_(torch.from_numpy(worths(CURVE, GOAL)))
    old.far.worth.copy_(net.far.worth)
    first, *rest = loosened(net)
    opt = torch.optim.Adam([{"params": [first], "top": cfg.column}, {"params": rest, "top": cfg.lr}], lr=cfg.lr, fused=DEVICE.type == "cuda")
    shelf, rng, dice, begun = deque(maxlen=cfg.keep), np.random.default_rng(cfg.seed), torch.Generator(DEVICE).manual_seed(cfg.seed), clock()
    for u in range(1, cfg.updates + 1):
        some, told = review(net, old, crew, cfg.games + len(share.drills), cfg.heat, led=True)
        shelf.append(some)
        for group in opt.param_groups:
            group["lr"] = group["top"] * (1 - 0.95 * (u - 1) / (cfg.updates - 1))
        row = {"update": u, **told, "rows": [len(some.fight[1]), len(some.shop[1])], **study(net, opt, old, shelf, cfg.steps, cfg.size, rng, dice, 0), "seconds": round(clock() - begun, 1)}
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"第 {u} 轮（学之前）：{told_off(told)} | 差距：出牌 {row['apart']:.4f} 商店 {row['shop']:.4f} | {row['seconds']:.0f} 秒", flush=True)
    _, told = review(net, old, crew, cfg.games, cfg.heat)
    crew.close()
    print(f"学完，完全自己打：{told_off(told)}", flush=True)
    (out / "run.md").write_text(f"从 {cfg.start} 放开全部动作、示范天文台，见 training/onelearn.py 的 open。学完时：{told}\n参数：{asdict(cfg)}\n")
    torch.save({"one": net.state_dict(), "config": settings(cfg), "seen": cfg.updates}, out / f"policy_{cfg.updates}.pt")


# ---------------------------------------------------------------- 强化训练


@dataclass(frozen=True)
class Train:
    start: str
    seed: int
    tag: str
    pool: int = 111  # 半路局面从哪次训练的牌局里取
    updates: int = 33
    warm: int = 4  # 头几次只校准价值头，打法不动
    ramp: int = 5
    games: int = 200
    gift: int = 40
    drill: str = "door:1600,ante:400,blue:60,scope:80"
    lr: float = 1e-3
    epochs: int = 3
    minibatch: int = 2048
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad: float = 0.5
    lam: float = 0.95
    heat: float = 0.0025  # 挑目标的随机程度。只奖励通关以后，照原来的 0.01 挑，每次平均白丢 0.50 个百分点，挑对了也才涨 0.89；这样大约丢 0.17
    flow: int = 1024
    crew: int = 8
    save: int = 11
    resume: int = 0


def chain(plays, visits, outcome, lam, worth, waiting):
    """把两方的样本按真实先后连成一条线算奖惩，再各自分开放回去。

    同一局里，过关那一手的下一步就是进店的第一个决定，离店的下一步就是下个盲注的第一手，中间不再跳过。waiting 是没打完的局（见 joint.credit）：
    它的最后一个决定没有后续可比，只当作前面的后续，不进策略损失。返回 {"play": 一批, "shop": 一批}。"""
    sides = {"play": plays, "shop": visits}
    calls = sorted((when, side, k) for side, track in sides.items() for k, when in enumerate(track.when))
    value = {side: [r[2] for r in track.rows] for side, track in sides.items()}
    who = [sides[side].who[k] for _, side, k in calls]
    line = torch.cat([value[side][k] for _, side, k in calls])
    adv = torch.from_numpy(credit(who, line.cpu().numpy(), outcome, lam, waiting)).to(DEVICE)
    whole = np.concatenate(who)
    last = len(whole) - 1 - np.unique(whole[::-1], return_index=True)[1]
    cut = np.zeros(len(whole), bool)
    cut[last[np.asarray(waiting)[whole[last]]]] = True
    cut, parts = torch.from_numpy(cut).to(DEVICE), {"play": [], "shop": []}
    for (_, side, _), a, c in zip(calls, adv.split([len(w) for w in who]), cut.split([len(w) for w in who])):
        parts[side].append((a, c))
    out = {}
    for side, track in sides.items():
        act, logp, told, free = (torch.cat(c) for c in zip(*track.rows))
        mine, stop = (torch.cat(c) for c in zip(*parts[side]))
        out[side] = {"x": track.states(), "act": act, "logp": logp, "adv": mine @ worth, "ret": mine + told, "value": told, "free": free * ~stop}
    return out


def update(net, opt, batches, cfg, actor_on):
    """两方的样本混在一起，一小批里出牌、商店按各自的多少来。优势各按自己的起伏归一。"""
    sizes, logs = [len(b["act"]) for b in batches.values()], {k: [] for k in batches}
    for b in batches.values():
        real = b["adv"][b["free"] > 0]
        b["norm"] = (b["adv"] - real.mean()) / (real.std() + 1e-8) * b["free"]
    still = [] if actor_on else [p for name, p in net.named_parameters() if not value_only(net, name)]
    for _ in range(cfg.epochs):
        for i in torch.randperm(sum(sizes), device=DEVICE).split(cfg.minibatch):
            opt.zero_grad()
            for (side, batch), rows_ in zip(batches.items(), (i[i < sizes[0]], i[i >= sizes[0]] - sizes[0])):
                if not len(rows_):
                    continue
                b = pick(batch, rows_)
                out = plainly(b["x"], net)
                joint = out.joint()
                log_ratio = joint.gather(1, b["act"][:, None])[:, 0] - b["logp"]
                ratio = log_ratio.exp()
                actor = -torch.min(ratio * b["norm"], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b["norm"]).sum() / b["free"].sum().clamp(min=1)
                critic, entropy = judge(out, b["ret"]), out.entropy().mean()
                loss = actor + cfg.value_coef * critic - cfg.entropy_coef * entropy if actor_on else critic
                (loss * len(rows_) / len(i)).backward()
                logs[side].append(torch.stack([(ratio - 1 - log_ratio).mean(), entropy, critic]).detach())
            for p in still:
                p.grad = None
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad)
            opt.step()
    told = {}
    for side, batch in batches.items():
        kl, entropy, critic = torch.stack(logs[side]).mean(0).tolist()
        assert np.isfinite([kl, entropy, critic]).all(), "损失出现非有限值"
        ret, value = batch["ret"] @ net.far.worth, batch["value"] @ net.far.worth
        told[side] = {"rows": len(batch["act"]), "free": int(batch["free"].sum()), "kl": kl, "entropy": entropy, "critic": critic,
                      "explained": (1 - (ret - value).var() / ret.var().clamp(min=1e-8)).item(), "swing": batch["adv"][batch["free"] > 0].std().item()}  # fmt: skip
    return told


def train(cfg):
    out = DATA / f"T8-one-s{cfg.seed}-{cfg.tag}"
    if not cfg.resume:
        out.mkdir(parents=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    torch.manual_seed(cfg.seed + 1_000 * cfg.resume)
    kept = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()][: cfg.resume] if cfg.resume else []
    if kept:
        (out / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in kept))
    share = Wide(seed=cfg.seed, games=cfg.games, gift=cfg.gift, recipe=3, goal=GOAL, flow=cfg.flow, drill=cfg.drill, pool=cfg.pool, **ALL)
    block = cfg.games + cfg.gift + len(share.drills)
    skip = (kept[-1]["launched"] + cfg.flow) // block + 2 if kept else 0  # 断了接着练时，开过的局不再开
    crew = Crew(OPENED, GOAL, cfg.crew, launcher(share, skip)).flow(cfg.flow)
    saved = torch.load(out / f"policy_{cfg.resume}.pt", map_location=DEVICE) if cfg.resume else snapshot(cfg.start)
    net = onenet.load(saved["one"])
    worth = torch.from_numpy(worths(CURVE, GOAL)).to(DEVICE)
    net.far.worth.copy_(worth)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, fused=DEVICE.type == "cuda")
    if "adam" in saved:
        opt.load_state_dict(saved["adam"])
    slow, begun = (kept[-1]["slow"], clock() - kept[-1]["seconds"]) if kept else (1.0, clock())
    plays, visits = Track(60_000), Track(60_000)
    if kept:
        roll_on(net, net, crew, plays, visits, cfg.heat, block)  # 刚续上时先打完的都是短的局，这一批不用
    for u in range(cfg.resume + 1, cfg.updates + 1):
        t = clock()
        ids, passed, _ = roll_on(net, net, crew, plays, visits, cfg.heat, block)
        t1, place, over = clock(), ids % block, passed >= 0
        stopped = np.array([bool(crew.over.get(i, {}).get("stopped")) for i in ids.tolist()])
        plainly_ = over & (place < cfg.games)
        outcome = (passed[:, None] > np.arange(GOAL)).astype(np.float32)
        batches = chain(plays, visits, outcome, cfg.lam, worth, ~over | stopped)
        row = {"update": u, "launched": int(ids[-1]) + 1 + skip * block, "won": float((passed[plainly_] == GOAL).mean()), "antes": outcome[plainly_].mean(0).round(4).tolist()}
        if u == cfg.resume + 1 or u % cfg.save == 1:
            row["ratio error"] = max(ratio_error(net, batches[k], [len(w) for w in track.who]) for k, track in (("play", plays), ("shop", visits)))
            assert row["ratio error"] < 1e-2, f"第 {u} 次更新前，概率比偏离 1 达 {row['ratio error']:.1e}"
        torch.cuda.empty_cache()
        rise = min(1.0, (u - cfg.warm) / cfg.ramp) if u > cfg.warm else 1.0
        for group in opt.param_groups:
            group["lr"] = cfg.lr * slow * rise * (1 - (u - 1) / cfg.updates)
        row |= update(net, opt, batches, cfg, u > cfg.warm)
        if u > cfg.warm and any(row[k]["kl"] > CAP[k] for k in CAP):
            slow /= 2
        done = [r for i, r in crew.over.items() if i % block < cfg.games]
        row |= {"slow": slow, "count": {k: round(float(np.mean([r["count"][k] for r in done])), 3) for k in ("used", "used_planet", "sell", "sell_planet", "sold_in_blind", "use_in_pack", "hold_planet", "card", *NOVEL)},
                "seconds": round(clock() - begun, 1), "rollout": round(t1 - t, 1), "learn": round(clock() - t1, 1)}  # fmt: skip
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"第 {u} 次更新：普通开局通关 {row['won']:.1%} | KL {row['play']['kl']:.4f} {row['shop']['kl']:.4f} | 解释 {row['play']['explained']:.1%} {row['shop']['explained']:.1%} | 学习率 ×{slow} | {row['seconds']:.0f} 秒", flush=True)
        if u % cfg.save == 0 or u == cfg.updates:
            torch.save({"one": net.state_dict(), "config": settings(cfg), "seen": u} | ({"adam": opt.state_dict()} if u < cfg.updates else {}), out / f"policy_{u}.pt")
    crew.close()
    commit, clean, digest = code_version()
    (out / "run.md").write_text(f"合成一个网络（onenet.py），从 {cfg.start} 接着练 {cfg.updates} 次更新。引擎提交 {commit}（{'无' if clean else '有'}改动），代码 {digest}。\n参数：{asdict(cfg)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["copy", "open", "train"])
    parser.add_argument("start")
    kinds = {"copy": Copy, "open": Open, "train": Train}
    for name, kind in {f.name: f.type for k in kinds.values() for f in fields(k) if f.name != "start"}.items():
        parser.add_argument(f"--{name}", type=kind, default=None)
    args = {k: v for k, v in vars(parser.parse_args()).items() if v is not None}
    what_ = args.pop("what")
    {"copy": copy, "open": open_up, "train": train}[what_](kinds[what_](**args))


if __name__ == "__main__":
    main()
