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
from .encoding import DEVICE, MASKS, N_SUB, SLOTS, Raw, T, digits, upload
from .evaluate import COUNTS, aimed
from .runner import Game
from .shopnet import CARDS, GAIN_COL, GHOST_COLS, LATER, N_PICKS, PRICE_COL, Visit, choices, tally
from .spectral import CHOSEN, MOST, choose, trials
from .tarot import AIMED, AIMS, as_opening, decide, pack, search


CHOSEN_COLS = slice(GHOST_COLS.start + 1, GHOST_COLS.start + 1 + len(CHOSEN))  # 要选目标的幻灵牌


class Now(NamedTuple):
    """还在打的对局现在的样子，按要做的决定分成两批。全是 numpy 数组，局号从小到大。"""

    shops: np.ndarray  # 局号
    visit: tuple  # 见 shopnet.tally，和 shops 一行对一行
    packs: np.ndarray  # 其中哪些局刚拆开塔罗包，要先请出牌网络挑目标
    opening: tuple  # 这些局发的牌，当成首手
    tarot: np.ndarray  # 包里要选目标的塔罗牌，局数 × N_PICKS。不用选的是 -1，没有这一张的是 -2
    tries: np.ndarray  # 刚拆开幻灵包、标准包的局，每张牌挨个试一遍，一行一种结果：局号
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
        return [pick([getattr(p, f) for p in parts]) for f in (ids, *fields)]

    return Now(*join("shops", "visit"), *join("packs", "opening", "tarot"), *join("tries", "tried", "spots"), *join("hands", "raw"), {i: r for p in parts for i, r in p.over.items()})


class Squad:
    """一组对局。look 把现在的局面变成数字，act 各走一步，results 是每局到现在的结果。

    给了 more（不断给出“局号, 新局”的迭代器）就一直打下去：打完一局马上补一局，结果放进 Now.over。"""

    def __init__(self, games, goods=0, goal=2, index=None, more=None):
        self.goods, self.task, self.more, self.games, self.done = goods, f"ante{goal}", more, {}, {}
        for i, g in zip(range(len(games)) if index is None else index, games):
            self.add(i, g)

    def add(self, i, g):
        self.games[i] = g
        first = {"stage": 3 * (g.obs["ante"] - 1), "boss": g.obs["blinds"][2]} if g.obs else {"stage": 0, "boss": ""}  # 从半路接着打的，前面的底注已经过了
        self.done[i] = {"boss2": "", "plays": 0, "discards": 0, "blue": 0, "hands": {}, **first}

    def look(self):
        """都打完了就返回 None。"""
        over = {}
        if self.more:
            for i in [i for i, g in self.games.items() if not g.obs]:
                over[i] = self.result(i)
                del self.games[i], self.done[i]
                self.add(*next(self.more))
        live = sorted(((i, g) for i, g in self.games.items() if g.obs), key=lambda x: x[0])
        self.shops, self.hands = ([(i, g) for i, g in live if (g.obs["phase"] == "hand") == at] for at in (False, True))
        if not live:
            return None
        obs, packs = [g.obs for _, g in self.shops], [(i, g.obs) for i, g in self.shops if g.obs["phase"] == "tarot_pack"]
        self.slots = [choices(g.obs, g.env, self.goods, [(LATER, 0.0)] * N_PICKS) for _, g in self.shops]
        tarot = [([T[k] if k in AIMED else -1 for k in o["pack"]] + [-2] * N_PICKS)[:N_PICKS] for _, o in packs]
        ghosts = [(i, trials(g.obs)) for i, g in self.shops if g.obs["phase"] in ("spectral_pack", "standard_pack")]
        tries, spots = [i for i, (s, _) in ghosts for _ in s], np.array([x for _, (s, _) in ghosts for x in s], float).reshape(-1, 3)
        ids = lambda some: np.array([i for i, _ in some], int)
        return Now(ids(self.shops), tally(obs, self.slots), ids(packs), digits([as_opening(o) for _, o in packs]), np.array(tarot, int).reshape(-1, N_PICKS),
                   np.array(tries, int), digits([o for _, (_, some) in ghosts for o in some]), spots,
                   ids(self.hands), digits([g.obs for _, g in self.hands]), over)  # fmt: skip

    def act(self, shops, hands):
        """shops：每个商店局面选第几格，和塔罗牌用在哪几张上（AIMS 的下标，不用选的是 -1）；hands：每个出牌局面的 kind、sub。"""
        for (_, g), row, (a, aim) in zip(self.shops, self.slots, shops, strict=True):
            g.shop((*row[a][:2], AIMS[aim]) if aim >= 0 else row[a])
        for (i, g), (kind, sub) in zip(self.hands, hands, strict=True):
            before, r = g.obs, self.done[i]
            r["plays"] += kind == 0
            r["discards"] += kind == 1
            r["hands"] = before["times_played"]
            if before["ante"] == 2:
                r["boss2"] = before["blinds"][2]
            if g.play(self.task, kind, sub)[2]:
                r["stage"] = 3 * (before["ante"] - 1) + SLOTS[before["next_blind"]] + 1
                kept = sum(c is not None and c[4] == "Blue" and not c[6] and not MASKS[sub] >> p & 1 for p, c in enumerate(before["hand"]))
                r["blue"] += min(kept, before["consumable_slots"] - len(before["consumables"]))

    def results(self):
        """{局号: 打过几个盲注、出牌弃牌各几次、前两个底注的 Boss、商店里各做了几次什么、过关时一共留住几张蓝封（放得下的才算）、各种牌型打过几手}。"""
        return {i: self.result(i) for i in self.games}

    def result(self, i):
        return {**self.done[i], "count": Counter(self.games[i].count)}


def begin(x):
    """开一局。x 是 Env 的参数；或者 (Env 的参数, 走过的动作, 种子, 下一步)：先照着走到那个局面，按种子重抽还没看到的牌，再走这一步。"""
    if isinstance(x[0], int):
        return Game(Env(*x), None)
    env = Env(*x[0])
    for action in x[1]:
        env.step(action)
    env.resample_hidden(x[2])
    env.step(x[3])
    return Game(env, None)


def _work(pipe, goods, goal, k, n, launch):
    """第 k 个子进程，一共 n 个。收到一批新局或者一步动作，做完把新的局面交回去。"""
    squad, more = None, ((i, Game(Env(*launch(i)), None)) for i in itertools.count(k, n))  # 不停补新局时，它管第 k、k+n、k+2n……局
    while (job := pipe.recv()) is not None:
        try:
            if job == "results":
                pipe.send(squad.results())
                continue
            if job == "logs":
                pipe.send({i: g.log for i, g in squad.games.items()})
                continue
            if job[0] == "start":
                squad = Squad([begin(x) for x in job[2]], goods, goal, job[1])
            elif job[0] == "flow":
                index, games = zip(*itertools.islice(more, job[1]))
                squad = Squad(games, goods, goal, index, more)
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
def drive(play, shop, squad, buy, fight, heat=0.0, enough=lambda: False):
    """推进一组对局，直到全部打完或者 enough()。buy(网络输入, 局号) 返回每个商店局面选第几格，fight(网络输入, 局号) 返回每个出牌局面的 (kind, sub)。"""
    while (now := squad.look()) and not enough():
        shops, hands = [], []
        if len(now.shops):
            x = Visit(*(torch.from_numpy(f).to(DEVICE) for f in now.visit))
            aim = torch.full((len(now.shops), N_PICKS), -1, device=DEVICE)
            if len(now.packs):  # 拆开的塔罗包：请出牌网络给每张牌挑目标，能不能用、用了价值涨多少补进商店网络的输入
                k = int((now.tarot > -2).any(0).sum())  # 最大的包有几张
                row, tarot = torch.from_numpy(np.searchsorted(now.shops, now.packs)).to(DEVICE), torch.from_numpy(now.tarot[:, :k]).to(DEVICE)
                aim[row, :k], gain = search(play, upload(*now.opening), tarot, heat, held=False)
                x.item[row, :k, GAIN_COL] = (gain.double() * 10).float()
                x.valid[row, :k] &= (tarot < 0) | (aim[row, :k] >= 0)
            if len(now.tries):
                games, owner = np.unique(now.tries, return_inverse=True)
                target, gain = choose(play, upload(*now.tried), owner, now.spots, len(games), heat)
                row = torch.from_numpy(np.searchsorted(now.shops, games)).to(DEVICE)
                aim[row, :MOST] = torch.from_numpy(target).to(DEVICE)
                gain, cards = torch.from_numpy((gain * 10).astype(np.float32)).to(DEVICE), x.item[row, :MOST, CARDS.stop - 1] > 0
                x.item[row, :MOST, GAIN_COL], x.item[row, :MOST, PRICE_COL] = gain * ~cards, gain * cards
                x.valid[row, :MOST] &= (x.item[row, :MOST][..., CHOSEN_COLS] == 0).all(-1) | (aim[row, :MOST] >= 0)
            if len(now.packs) or len(now.tries):
                x = x._replace(item=x.item * x.valid[..., None])
            a = buy(x, now.shops)
            shops = list(zip(a.tolist(), torch.where(a < N_PICKS, aim.gather(1, a.clamp(max=N_PICKS - 1)[:, None])[:, 0], -1).tolist()))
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


def contest(play, shop, crew, roots, starts=None, rule=None):
    """每个种子打一局普通开局，两个网络都取最好的动作。返回的内容和 evaluate.run 一样。starts 见 Crew.start，给了就照它开局。
    rule 不是 None 时，出牌网络外面套手写规则："copy" 是拿死神抄强牌（dig.copying），字典是找蓝封那条规则（dig.advise）的几个开关。"""

    def fight(x, _):
        out = decide(x, play)
        if rule == "copy":
            joint = out.joint()
            new = copying(Raw(x.cards.long(), x.nums), joint)
            act = torch.where(new >= 0, new, joint.argmax(1))
            return torch.where(act < 2 * N_SUB, act // N_SUB, act - 2 * N_SUB + 2), act % N_SUB
        kind, sub = out.greedy()
        if rule is not None:
            new = advise(Raw(x.cards.long(), x.nums), kind.clamp(max=2) * N_SUB + sub * (kind < 2), **rule)
            kind, sub = torch.where(new >= 0, new // N_SUB, kind), torch.where(new >= 0, new % N_SUB, sub)
        return kind, sub

    crew.start(starts or [(r,) for r in roots])
    drive(play, shop, crew, lambda x, _: shop(x).logp.argmax(1), fight)
    done = crew.results()
    column = lambda k: np.array([done[i][k] for i in range(len(roots))])
    return {"root": np.array(roots), **{k: column(k) for k in ("boss", "boss2", "stage", "plays", "discards")},
            "shop": np.array([[done[i]["count"][k] for k in COUNTS] for i in range(len(roots))])}  # fmt: skip
