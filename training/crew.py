"""几个进程分头推进对局，主进程只管网络。

采样有三分之二的时间花在纯 Python 上：走一步、列出选项、把局面变成数字。各局互不相干，分给几个进程就能同时做。
子进程是 fork 出来的，共用已经载入的内容，每个只多占几十 MB；它们从不碰显卡。主进程按局号拼好各进程交来的数字再过网络，
所以抽到的动作和只用一个进程时逐个相同（tests/training/test_crew.py 核对）。

另外的三分之一花在和显卡来回上：一批 600 局要走约 350 轮，后面大多数轮只剩几十局，每轮却和满员时差不多贵。
Crew.flow 让同时在打的局数保持不变，打完一局就补一局，轮数能降到五分之一。
"""

import gc
import itertools
import multiprocessing
import traceback
import warnings
from collections import Counter
from typing import NamedTuple

import numpy as np
import torch
from balatro_rl import Env

from .dig import advise, copying
from .encoding import DEVICE, N_HAND, N_SUB, PICKS, TAROTS, Raw, T, digits, reshaped, upload, width
from .evaluate import COUNTS, aimed, place
from .models import what
from .plans import built, whole
from .runner import Game
from .shopnet import AIM_COLS, CARDS, FRESH, GAIN_COL, GHOST_COLS, KINDS, LOOKED, N_CHOICES, NEW_KINDS, PENDING, PRICE_COL, Visit, choices, scout, tally, wanted
from .spectral import CHOSEN, choose, dealt, to_try, trials
from .tarot import AIMS, decide, options, pack


CHOSEN_COLS = slice(GHOST_COLS.start + 1, GHOST_COLS.start + 1 + len(CHOSEN))  # 要选目标的幻灵牌
TAROT_COLS = slice(FRESH + 1 + len(NEW_KINDS), FRESH + 1 + len(NEW_KINDS) + len(TAROTS))  # 这个选项是哪张塔罗牌


class Now(NamedTuple):
    """还在打的对局现在的样子，按要做的决定分成两批。全是 numpy 数组，局号从小到大。"""

    shops: np.ndarray  # 局号
    visit: tuple  # 见 shopnet.tally，和 shops 一行对一行
    packs: np.ndarray  # 其中哪些局正拆着塔罗包（或者拆着幻灵包、手里有塔罗牌），要先请出牌网络挑目标
    opening: tuple  # 这些局发的牌，当成首手
    tarot: np.ndarray  # 要挑目标的塔罗牌、用了以后手里少掉哪张、拿了一张以后包还开不开着，见 shopnet.wanted
    gone: np.ndarray
    more: np.ndarray
    tries: np.ndarray  # 有幻灵牌、游戏牌可拿的局（见 spectral.to_try），每张牌挨个试一遍，一行一种结果：局号
    tried: tuple  # 试出来的局面
    spots: np.ndarray  # 试的是哪张牌、用在哪张上、有多大机会，见 spectral.trials
    hands: np.ndarray
    raw: tuple  # 见 encoding.digits，和 hands 一行对一行
    over: dict  # 刚打完、已经换上新局的那些局的结果，内容见 Squad.results


def together(parts):
    """几份 Now 拼成一份，仍按局号排好。"""

    def join(ids, *fields):
        order = np.concatenate([getattr(p, ids) for p in parts]).argsort(kind="stable")
        pick = lambda xs: tuple(map(pick, zip(*xs))) if isinstance(xs[0], tuple) else np.concatenate(xs)[order]
        return [pick(even([getattr(p, f) for p in parts]) if f in ("opening", "tried", "raw") else [getattr(p, f) for p in parts]) for f in (ids, *fields)]

    def even(xs):
        """有的进程里有手牌超过 8 张的局面，写成了 12 格；别的也跟着补成 12 格。"""
        w = max(width(cards) for cards, *_ in xs)
        return [(cards, nums, maybe) for (_, nums, _), (cards, maybe) in zip(xs, (reshaped(x[0], x[2], w) for x in xs))]

    return Now(*join("shops", "visit"), *join("packs", "opening", "tarot", "gone", "more"), *join("tries", "tried", "spots"), *join("hands", "raw"), {i: r for p in parts for i, r in p.over.items()})


HOLD, CROWD = 6, 12  # 要另外算的局面每隔几轮才交一次；一个进程里攒够这么多就不等了


def odd(obs):
    """要另外算的战斗局面：手牌超过 8 张，或者手里有暗牌。这种局面只占百分之几，每轮都交的话，每轮都要为几行多跑几千个小计算；攒几轮一起算，采样快得多。
    各局互不相干，谁先走谁后走不影响结果。"""
    return obs["phase"] == "hand" and (len(obs["hand"]) > N_HAND or None in obs["hand"])


class Squad:
    """一组对局。look 把现在的局面变成数字，act 各走一步，results 是每局到现在的结果。

    goods 给了，每一局的商店都开放到这一档；不给就各用各的（Game.goods）。
    给了 more（不断给出“局号, 新局”的迭代器）就一直打下去：打完一局马上补一局，结果放进 Now.over。"""

    def __init__(self, games, goods=None, goal=2, index=None, more=None):
        self.one = any(getattr(g.goods if goods is None else goods, "one", False) for g in games)  # 出牌和商店是不是同一个网络，见 onenet.py
        self.goods, self.task, self.more, self.games, self.done, self.turn = goods, f"ante{goal}", more, {}, {}, 0
        for i, g in zip(range(len(games)) if index is None else index, games):
            self.add(i, g)

    def add(self, i, g):
        self.games[i], g.goods = g, g.goods if self.goods is None else self.goods
        first = {"stage": 3 * (g.obs["ante"] - 1), "boss": g.obs["blinds"][2]} if g.obs else {"stage": getattr(g, "ended", 0), "boss": ""}  # 从半路接着打的，前面的底注已经过了
        self.done[i] = {"boss2": "", "plays": 0, "discards": 0, "blue": 0, "hands": {}, "built": 0.0, "stopped": False, "held": 0, "door": -1, **first}

    def look(self):
        """都打完了就返回 None。"""
        over = {}
        if self.more:
            for i in [i for i, g in self.games.items() if not g.obs]:
                over[i] = self.result(i)
                del self.games[i], self.done[i]
                self.add(*next(self.more))
        live = sorted(((i, g) for i, g in self.games.items() if g.obs), key=lambda x: x[0])
        self.shops, self.slots, self.hands = [], [], []
        if not live:
            return None
        usual = [(i, g) for i, g in live if not odd(g.obs)]
        if self.turn % HOLD and usual and len(live) - len(usual) < CROWD:
            live = usual
        self.turn += 1
        self.shops, self.hands = ([(i, g) for i, g in live if (g.obs["phase"] == "hand") == at] for at in (False, True))
        obs, packs = [g.obs for _, g in self.shops], [(i, g.obs, x) for i, g in self.shops if (x := wanted(g.obs, g.goods))]
        self.slots = [choices(g.obs, g.env, g.goods, PENDING) for _, g in self.shops]
        want = lambda k, w=len(LOOKED): np.array([x[k] for *_, x in packs], int).reshape(-1, w)
        ghosts = [(i, trials(g.obs)) for i, g in self.shops if to_try(g.obs)]
        tries, spots = [i for i, (s, _) in ghosts for _ in s], np.array([x for _, (s, _) in ghosts for x in s], float).reshape(-1, 3)
        ids = lambda some: np.array([i for i, *_ in some], int)
        read, visit = digits, tally(obs, self.slots)
        if self.one:
            from . import onenet  # onenet 要用到商店网络那边的代码，只能到这里才导入

            read, visit = onenet.digits, (*visit, onenet.shop_facts(obs))
        return Now(ids(self.shops), visit, ids(packs), read([dealt(o) for _, o, _ in packs]), want(0), want(1), want(2, 1),
                   np.array(tries, int), read([o for _, (_, some) in ghosts for o in some]), spots,
                   ids(self.hands), read([g.obs for _, g in self.hands]), over)  # fmt: skip

    def act(self, shops, hands):
        """shops：每个商店局面选第几格，和塔罗牌用在哪几张上（AIMS 的下标，不用选的是 -1）；hands：每个出牌局面的 kind、sub。"""
        for (i, g), row, (a, aim) in zip(self.shops, self.slots, shops, strict=True):
            if g.until and g.obs["ante"] > g.until:  # 专项练习到这里为止：这家店只用来估价，不真的走
                g.obs, self.done[i]["stopped"] = None, True
            else:
                g.shop((*row[a][:2], AIMS[aim]) if aim >= 0 else row[a])
        for (i, g), (kind, sub) in zip(self.hands, hands, strict=True):
            before, r = g.obs, self.done[i]
            r["stage"] = place(before, False)  # 象形文字会退一个底注，所以按现在的底注重新数
            if before["next_blind"] == "Boss" and r["door"] != r["stage"]:  # 刚进 Boss 门，第一次拿主意
                r["door"], r["held"] = r["stage"], len(before["consumables"])
            r["plays"] += kind == 0
            r["discards"] += kind == 1
            r["hands"] = before["times_played"]
            if before["ante"] == 2:
                r["boss2"] = before["blinds"][2]
            if g.play(self.task, kind, sub)[2]:
                r["stage"] = place(before, True)
                kept = sum(c is not None and c[4] == "Blue" and not c[6] and not PICKS[sub] >> p & 1 for p, c in enumerate(before["hand"]))
                r["blue"] += min(kept, before["consumable_slots"] - len(before["consumables"]))
            if not g.obs:  # 打完了，看牌组按指定的打法改到了几成
                r["built"] = built(whole(before), g.plan)

    def results(self):
        """{局号: 打过几个盲注、出牌弃牌各几次、前两个底注的 Boss、商店里各做了几次什么、过关时一共留住几张蓝封（放得下的才算）、各种牌型打过几手、最近一次走进 Boss 门时槽里有几张（door 是那时在第几个盲注）}。"""
        return {i: self.result(i) for i in self.games}

    def result(self, i):
        return {**self.done[i], "count": Counter(self.games[i].count)}


def begin(x, goods=0):
    """开一局。x 是 Env 的参数，后面可以再加指定的打法、商店开放到第几档；或者 (这几样, 走过的动作, 种子, 下一步)：先照着走到那个局面，按种子重抽还没看到的牌（种子是 None 就不重抽，后面和原来那局一样），
    再走这一步（None 是停在那里）。后面还可以加两样：这个底注的 Boss 换成哪个（空的是不换）、打过第几底注就停（0 是打到底，见 Game.until）。"""
    plan = lambda start: start[3] if len(start) > 3 else 0
    if isinstance(x[0], int | str):  # 字符串是原版的种子
        return Game(Env(*x[:3]), None, goods=x[4] if len(x) > 4 else goods, plan=plan(x))
    env, (boss, until) = Env(*x[0][:3]), x[4:] or ("", 0)
    for action in x[1]:
        env.step(action)
    if boss:
        env.set_boss(boss)
    if x[2] is not None:
        env.resample_hidden(x[2])
    before = env.observe()
    if x[3]:
        env.step(x[3])
    game = Game(env, None, goods=x[0][4] if len(x[0]) > 4 else goods, plan=plan(x[0]), until=until)
    if not game.obs:  # 指定的这一步就打完了整局（最后一个 Boss 一手打过，或者输了），后面不会再出手，成绩在这里记
        game.ended = place(before, env.observe()["phase"] == "won")
    return game


def _work(pipe, goods, goal, k, n, launch):
    """第 k 个子进程，一共 n 个。收到一批新局或者一步动作，做完把新的局面交回去。"""
    squad, more = None, ((i, begin(launch(i), goods)) for i in itertools.count(k, n))  # 不停补新局时，它管第 k、k+n、k+2n……局
    while (job := pipe.recv()) is not None:
        try:
            if job == "results":
                pipe.send(squad.results())
                continue
            if job == "logs":
                pipe.send({i: g.log for i, g in squad.games.items()})
                continue
            if job[0] == "start":
                squad = Squad([begin(x, goods) for x in job[2]], None, goal, job[1])
            elif job[0] == "flow":
                index, games = zip(*itertools.islice(more, job[1]))
                squad = Squad(games, None, goal, index, more)
            else:
                squad.act(*job[1:])
            pipe.send(squad.look())
        except Exception:
            pipe.send(traceback.format_exc())


class Crew:
    """把对局分给 n 个子进程，用法和 Squad 一样，只是开局要给种子，不能给现成的对局。

    两种用法：start 开一批新局，全部打完为止；flow 一直保持 size 局同时在打，第 i 局怎么开始由 launch(i) 给出。"""

    def __init__(self, goods=0, goal=2, n=6, launch=None):
        fork = multiprocessing.get_context("fork")
        gc.collect(), gc.freeze()  # 免得子进程回收垃圾时把共用的内存都复制一份
        self.pipes, self.now, self.over = [], None, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # 提醒多线程时 fork 可能卡住。子进程只跑 Python 和 numpy，用不到那些线程的锁
            for k in range(n):
                mine, theirs = fork.Pipe()
                fork.Process(target=_work, args=(theirs, goods, goal, k, n, launch), daemon=True).start()
                self.pipes.append(mine)

    def start(self, starts):
        """开一批新局。starts 是 [Env 的参数]：种子、开局状态、目标分调到几成；也可以从走过的局面接着打，见 begin。"""
        for k, pipe in enumerate(self.pipes):
            pipe.send(("start", range(k, len(starts), len(self.pipes)), starts[k :: len(self.pipes)]))
        self.now, self.over = None, {}
        return self

    def flow(self, size):
        for k, pipe in enumerate(self.pipes):
            pipe.send(("flow", len(range(k, size, len(self.pipes)))))
        return self

    def _hear(self):
        heard = [pipe.recv() for pipe in self.pipes]
        if wrong := [x for x in heard if isinstance(x, str)]:
            raise RuntimeError(f"子进程出错：\n{wrong[0]}")
        return heard

    def look(self):
        """上次看完还没走的话，再看还是同一个局面。"""
        if self.now is None and (parts := [x for x in self._hear() if x is not None]):
            self.now = together(parts)
            self.over |= self.now.over
        return self.now

    def act(self, shops, hands):
        turn = lambda ids, k, xs: [x for i, x in zip(ids.tolist(), xs, strict=True) if i % len(self.pipes) == k]
        for k, pipe in enumerate(self.pipes):
            pipe.send(("act", turn(self.now.shops, k, shops), turn(self.now.hands, k, hands)))
        self.now = None

    def _ask(self, what):
        for pipe in self.pipes:
            pipe.send(what)
        return {i: r for part in self._hear() for i, r in part.items()}

    def results(self):
        return self._ask("results")

    def logs(self):
        """每局从开局（或接着打的地方）起走过的动作。"""
        return self._ask("logs")

    def close(self):
        for pipe in self.pipes:
            pipe.send(None)


@torch.no_grad()
def priced(play, now, heat=0.0):
    """这一批商店局面的网络输入，和每一格的目标（AIMS 的下标，不用选的是 -1）。拆开的包先请出牌网络给每张牌挑目标、估价。"""
    parts = [torch.from_numpy(f).to(DEVICE) for f in now.visit]
    if len(parts) > len(Visit._fields):  # 出牌和商店是同一个网络，多带一段
        from .onenet import Stop as kind
    else:
        kind = Visit
    x = kind(*parts)
    aim = torch.full((len(now.shops), N_CHOICES), -1, device=DEVICE)
    if len(now.packs):  # 拆开的塔罗包、幻灵包：请出牌网络给每张塔罗牌挑目标，能不能用、用了价值涨多少补进商店网络的输入
        row = torch.from_numpy(np.searchsorted(now.shops, now.packs)).to(DEVICE)[:, None], torch.tensor(LOOKED, device=DEVICE)
        aim[row], gain, can = scout(play, upload(*now.opening), now.tarot, now.gone, now.more, heat)
        x.item[(*row, GAIN_COL)] = (gain.double() * 10).float()
        x.valid[row] &= can
    if len(now.tries):
        games, owner = np.unique(now.tries, return_inverse=True)
        target, gain = choose(play, upload(*now.tried), owner, now.spots, len(games), heat)
        row, at, on = torch.from_numpy(np.searchsorted(now.shops, games)).to(DEVICE), now.spots[:, 0].astype(int), np.zeros(target.shape, bool)
        on[owner[at >= 0], at[at >= 0]] = True  # 试过的是哪几格。塔罗包里混着幻灵牌时，塔罗牌那几格上面已经挑好目标了
        on, target, gain = torch.from_numpy(on).to(DEVICE), torch.from_numpy(target).to(DEVICE), torch.from_numpy((gain * 10).astype(np.float32)).to(DEVICE)
        most = on.shape[1]
        cards = x.item[row, :most, CARDS.stop - 1] > 0
        aim[row, :most] = torch.where(on, target, aim[row, :most])
        x.item[row, :most, GAIN_COL] = torch.where(on & ~cards, gain, x.item[row, :most, GAIN_COL])
        x.item[row, :most, PRICE_COL] = torch.where(on & cards, gain, x.item[row, :most, PRICE_COL])
        x.valid[row, :most] &= (x.item[row, :most][..., CHOSEN_COLS] == 0).all(-1) | (aim[row, :most] >= 0)
    if len(now.packs) or len(now.tries):
        x = x._replace(item=x.item * x.valid[..., None])
    return x, aim


@torch.no_grad()
def drive(play, shop, squad, buy, fight, heat=0.0, enough=lambda: False):
    """推进一组对局，直到全部打完或者 enough()。buy(网络输入, 局号) 返回每个商店局面选第几格，fight(网络输入, 局号) 返回每个出牌局面的 (kind, sub)。"""
    while (now := squad.look()) and not enough():
        shops, hands = [], []
        if len(now.shops):
            x, aim = priced(play, now, heat)
            a = buy(x, now.shops)
            shops = list(zip(a.tolist(), aim.gather(1, a[:, None])[:, 0].tolist()))
        if len(now.hands):
            raw = upload(*now.raw)
            kind, sub = fight(pack(raw), now.hands)
            hands = list(zip(kind.tolist(), aimed(play, raw, kind, sub, heat).tolist()))
        squad.act(shops, hands)


def tour(play, shop, goods, roots, block=2048):
    """几个进程一起把每个种子打到输或者通关。返回每局的完整动作记录和打过的盲注数，和 replay.play 一样，只是快。"""
    crew, logs, stage = Crew(goods, 8), [], []
    for i in range(0, len(roots), block):
        some = roots[i : i + block]
        stage.append(contest(play, shop, crew, some)["stage"])
        done = crew.logs()
        logs += [done[j] for j in range(len(some))]
    crew.close()
    return logs, np.concatenate(stage)


def always(keys):
    """一条固定的改牌规则：塔罗包里、货架上有这几种塔罗牌就一定拿，拿到手不卖，战斗中一能用就用，用在哪几张上仍由价值头挑。
    改花色的只认能改成牌组里最多那种花色的。返回 (改商店的选择, 改战斗的选择)。"""
    which = torch.zeros(len(TAROTS), dtype=torch.bool, device=DEVICE)
    which[[T[k] for k in keys]] = True

    def buy(x, act):
        mine = (x.item[..., TAROT_COLS] @ which.float() > 0) & (x.item[..., AIM_COLS.start] > 0 if "c_star" in keys else True)
        does = lambda *names: sum(x.item[..., at] for at in names) > 0
        take, sell = x.valid & mine & does(KINDS["pick"], FRESH + 1 + NEW_KINDS["buy_card"]), mine & does(FRESH + 1 + NEW_KINDS["sell"])
        act = torch.where(take.any(1), take.long().argmax(1), act)
        leave = x.item[..., KINDS["leave_shop"]] > 0  # 想卖掉它的时候，改成离店
        return torch.where(sell.gather(1, act[:, None])[:, 0], leave.long().argmax(1), act)

    def fight(x, kind):
        held = options(Raw(x.cards.long(), x.nums))
        go = x.can_use & (held >= 0) & which[held.clamp(min=0)]
        return torch.where(go.any(1), 2 + go.long().argmax(1), kind)

    return buy, fight


HELPERS = {"suit": ("c_star", "c_moon", "c_sun", "c_world"), "thin": ("c_hanged_man",)}


def contest(play, shop, crew, roots, starts=None, rule=None, helper=None):
    """每个种子打一局普通开局，两个网络都取最好的动作。返回的内容和 evaluate.run 一样。starts 见 Crew.start，给了就照它开局。
    rule 不是 None 时，出牌网络外面套手写规则："copy" 是拿死神抄强牌（dig.copying），字典是找蓝封那条规则（dig.advise）的几个开关，函数是整个换掉，见 formed.specialist。
    helper 是一直照着做的改牌规则，见 HELPERS 和 always。"""
    buy_rule, fight_rule = always(HELPERS[helper]) if helper else (lambda _, act: act, lambda _, kind: kind)

    def fight(x, _):
        out = decide(x, play)
        if helper:
            kind, sub = out.greedy()
            return fight_rule(x, kind), sub
        if callable(rule):
            return rule(x)
        if rule == "copy":
            joint = out.joint()
            new = copying(Raw(x.cards.long(), x.nums), joint)
            act = torch.where(new >= 0, new, joint.argmax(1))
            return what(act)
        kind, sub = out.greedy()
        if rule is not None:
            new = advise(Raw(x.cards.long(), x.nums), kind.clamp(max=2) * N_SUB + sub * (kind < 2), **rule)  # 手牌超过 8 张的它不管
            kind, sub = torch.where(new >= 0, new // N_SUB, kind), torch.where(new >= 0, new % N_SUB, sub)
        return kind, sub

    crew.start(starts or [(r,) for r in roots])
    drive(play, shop, crew, lambda x, _: buy_rule(x, shop(x).logp.argmax(1)), fight)
    done = crew.results()
    column = lambda k: np.array([done[i][k] for i in range(len(roots))])
    return {"root": np.array(roots), **{k: column(k) for k in ("boss", "boss2", "stage", "plays", "discards", "built")},
            "shop": np.array([[done[i]["count"][k] for k in COUNTS] for i in range(len(roots))])}  # fmt: skip
