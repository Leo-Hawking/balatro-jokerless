"""推进一批并行对局。选盲默认每个都打；商店由固定规则处理，或者停下来交给商店网络（build=None）。"""

import json
from collections import Counter
from typing import NamedTuple

import numpy as np
from balatro_rl import HANDS, Env

from .encoding import N_USE, PICKS, WIDE, T, table
from .rewards import settle
from .splits import branch_seed, train_root
from .tarot import AIMED, AIMS

# ---------------------------------------------------------------- 固定构筑规则（training-plan 05）。返回在这家店里依次做的动作


def b0(obs, env):
    """不购物：进店就走。"""
    return [("leave_shop",)]


PLANET_HAND = {p["key"]: p["config"]["hand_type"] for p in table("planets")}


def b1(obs, env):
    """明牌星球：有打得最多的牌型对应的星球，就即买即用一张，再离店。"""
    played, legal = obs["times_played"], env.legal_actions()
    main = max(HANDS, key=lambda h: played[h])  # 并列取 HANDS（即 handlist）靠前的
    fits = [
        (cost, i) for i, (item, cost) in enumerate(obs["shop"])
        if played[main] and PLANET_HAND.get(item) == main and ("buy_and_use", i) in legal
    ]  # fmt: skip
    return [("buy_and_use", i) for _, i in sorted(fits)[:1]] + [("leave_shop",)]


# 实测每种牌型升一级对过第二底注的帮助，从大到小。c_black_hole 给所有牌型各升一级
_VALUE = ("c_black_hole", "Flush", "Pair", "Two Pair", "Straight", "Full House", "Three of a Kind", "High Card")
_WORTH = 6  # 三条、高牌的明牌星球不值得花钱，天体包里没有更好的才拿


def by_value(obs, env):
    """按价值买星球：先买明牌的同花星球，再开买得起的天体包，再买别的明牌星球，最后离店。一次返回一步。"""
    rank = lambda item: _VALUE.index(h) if (h := PLANET_HAND.get(item, item)) in _VALUE else 99
    if obs["phase"] == "planet_pack":
        return [("pick", min(range(len(obs["pack"])), key=lambda i: rank(obs["pack"][i])), None)]
    legal = env.legal_actions()
    planets = sorted((rank(item), i) for i, (item, _) in enumerate(obs["shop"]) if ("buy_and_use", i) in legal and rank(item) < _WORTH)
    packs = [("open_pack", i) for i, (pack, _) in enumerate(obs["shop_packs"]) if "celestial" in pack and ("open_pack", i) in legal]
    if packs and not (planets and planets[0][0] <= 1):
        return packs[:1]
    return [("buy_and_use", planets[0][1])] if planets else [("leave_shop",)]


BUILDS = {"b0": b0, "b1": b1, "value": by_value}

# ---------------------------------------------------------------- 一局


class Stock(int):
    """商店开放到哪一档（就是一个整数），另外记着哪几样不给买、不给拿、不给做：逗号分开的名字，比如 "c_saturn"、"reroll"，见 shopnet.called。
    one：出牌和商店是同一个网络（onenet.py）。那时槽位里的每张牌，不管在哪里、是不是星球牌，留着、用掉还是卖掉都由它决定。"""

    def __new__(cls, level, ban="", one=False):
        self = super().__new__(cls, level)
        self.ban, self.one = frozenset(ban.split(",")) - {""}, bool(one)
        return self


USE, SELL = 10, 20  # 合成一个网络时，盲注里动作的 kind：USE + i 是用掉第 i 个槽位里的牌，SELL + i 是卖掉。0、1 照旧是出牌、弃牌


VOUCHERS, SKIPS, HANDY, FREE = 4, 5, 6, 7  # goods 到 4：优惠券、星球牌用掉还是卖掉、重抽 Boss 都由商店网络决定；到 5：每个小盲、大盲打还是跳也由它决定；
# 到 6：拆塔罗包、幻灵包时，手里的消耗牌也能当场用掉，要选目标的用在发出来的牌上；到 7：引擎允许的动作全部放开，见 shopnet.unrestricted，只有合成一个的网络用


JUGGLE = next(t["config"]["h_size"] for t in table("tags") if t["key"] == "tag_juggle")  # 杂耍标签让下一个盲注多几张手牌


def roomy(obs, more):
    """手牌上限再加 more 张以后，最多会有几张手牌，网络看不看得下。攒着的杂耍标签到下一个盲注才生效，也要算上。"""
    return obs["hand_size"] + more + JUGGLE * sum(k == "tag_juggle" for k, _ in obs["tags"]) <= WIDE


def doors(obs, env, goods):
    """选盲注时能做什么：打、跳过拿标签、花钱重抽 Boss（全部放开以后，选小盲、大盲时就能重抽）。只能打的时候就一项。杂耍标签拿多了手牌会超过网络看得下的张数，那时才不让跳。"""
    out = [("play_blind",)]
    if goods >= SKIPS and obs["next_blind"] != "Boss":
        double = sum(k == "tag_double" for k, _ in obs["tags"])  # 双倍标签会把下一个拿到的标签再抄一份
        if obs["skip_tags"][("Small", "Big").index(obs["next_blind"])] != "tag_juggle" or roomy(obs, JUGGLE * (1 + double)):
            out.append(("skip_blind",))
    if goods >= VOUCHERS and (goods >= FREE or obs["next_blind"] == "Boss") and {"v_directors_cut", "v_retcon"} & set(obs["vouchers"]) and ("reroll_boss",) in env.legal_actions():
        out.append(("reroll_boss",))
    return out


class Game:
    """停在下一个出牌决策前；build=None 时也停在商店和拆包的决策前。obs 为 None 表示任务或整局已经结束。
    槽位里的星球牌（女祭司、愚者、蓝封给的）拿到就用掉；goods 到 4 以后，在商店里先问商店网络用掉还是卖掉，离店时还剩的再自动用掉。
    skip(观察) 返回真就跳过这个盲注、拿标签，不给就从不跳。plan 是这局指定的打法，写在每个观察里，见 plans.py。
    until 不是 0 时，打过第 until 底注的 Boss、到了下一家店就停（由 crew.Squad 来停），那时的估价当作这一局的结果。"""

    def __init__(self, env, build=b0, watch=None, skip=None, goods=0, plan=0, until=0):
        self.env, self.build, self.watch, self.skip, self.goods, self.plan, self.until = env, build, watch, skip, goods, plan, until
        self.log = []  # 从这个 env 的起点开始执行过的动作
        self.count = Counter()  # 商店里各做了几次什么，名目见 bookkeep
        self._advance()

    def _do(self, action):
        self.log.append(action)
        return self.env.step(action)[2]

    def bookkeep(self, action):
        """按买的是什么记一笔。"""
        kind, obs = action[0], self.obs
        if kind == "open_pack":
            kind = obs["shop_packs"][action[1]][0].split("_")[1]
        elif kind in ("buy_and_use", "buy_card"):
            item = obs["shop"][action[1]][0]
            kind = "card" if isinstance(item, tuple) else ("planet" if kind == "buy_and_use" else "hold_planet") if item in PLANET_HAND else "tarot"
        elif kind == "buy_voucher":
            self.count[obs["shop_vouchers"][action[1]][0]] += 1
        elif kind == "sell" and obs["consumables"][action[1]][0] in PLANET_HAND:
            kind = "sell_planet"
        elif kind == "use" and obs["phase"].endswith("_pack"):
            kind = "use_in_pack"
        self.count[kind] += 1

    def _advance(self):
        while True:
            obs = self.env.observe()
            if obs["phase"] in ("won", "lost"):
                obs = None
                break
            planet = next((i for i, (k, _) in enumerate(obs["consumables"]) if k in PLANET_HAND), None)
            if planet is not None and not getattr(self.goods, "one", False) and not (self.goods >= VOUCHERS and obs["phase"] != "hand" and obs["phase"] != "blind_select"):
                self._do(("use", planet, None))
            elif obs["phase"] == "hand":
                break
            elif obs["phase"] == "blind_select":
                if self.watch:
                    self.watch(self, obs)
                if self.build is None and (len(doors(obs, self.env, self.goods)) > 1 or self.goods >= FREE and obs["consumables"]):
                    break
                self._do(("skip_blind",) if self.skip and obs["next_blind"] != "Boss" and self.skip(obs) else ("play_blind",))
            elif self.build is None:
                break
            else:  # 商店和拆包
                self.obs = obs
                for a in self.build(obs, self.env):
                    self.bookkeep(a)
                    self._do(a)
        if obs and self.plan:
            obs["plan"] = self.plan
        self.obs = obs

    def shop(self, action):
        """商店网络选的一步。"""
        self.bookkeep(action)
        self._do(action)
        self._advance()

    def play(self, task, kind, sub):
        """kind：0 出牌、1 弃牌，sub 是 PICKS 的下标；2、3 用掉手里第几种塔罗牌，sub 是 AIMS 的下标；USE + i、SELL + i 见上面，不用选目标的 sub 是 -1。
        返回（奖励，任务是否结束，是否打过当前盲注）。"""
        if kind >= USE:
            sell, i = kind >= SELL, kind % USE
            planet = self.obs["consumables"][i][0] in PLANET_HAND
            self.count[("sell_planet" if planet else "sell") if sell else "used_planet" if planet else "used"] += 1
            self.count["sold_in_blind"] += sell
            self._do(("sell", i) if sell else ("use", i, AIMS[sub] if sub >= 0 else None))
            self._advance()
            return 0.0, self.obs is None, False
        if kind >= 2:
            held = [k for k, _ in self.obs["consumables"]]
            key = sorted({T[k] for k in held if k in AIMED})[:N_USE][kind - 2]
            self.count["used"] += 1
            self._do(("use", held.index(list(T)[key]), AIMS[sub]))
            self._advance()
            return 0.0, self.obs is None, False
        events = self._do(("discard" if kind else "play", PICKS[sub]))
        reward, over, cleared = settle(task, self.obs, events)
        if over:
            self.obs = None
        else:
            self._advance()  # 选盲当步就输的话 obs 也是 None，失败归入这一步
        return reward, self.obs is None, cleared


def play_all(games, choose, task="ante", shop=None):
    """把一批对局打到任务结束。choose(观察列表) → (kinds, subs)；shop(观察列表, 环境列表) → 商店动作，只在 build=None 时用到。
    逐局产出每次出牌、弃牌、用塔罗牌的 (局号, 执行前观察, kind, sub, cleared)。"""
    live = [i for i, g in enumerate(games) if g.obs]
    while live:
        visits = [i for i in live if games[i].obs["phase"] != "hand"]
        hands = [i for i in live if games[i].obs["phase"] == "hand"]
        if visits:
            for i, a in zip(visits, shop([games[i].obs for i in visits], [games[i].env for i in visits])):
                games[i].shop(a)
        kinds, subs = choose([games[i].obs for i in hands]) if hands else ((), ())
        for i, k, s in zip(hands, kinds, subs):
            before = games[i].obs
            _, _, cleared = games[i].play(task, k, s)
            yield i, before, k, s, cleared
        live = [i for i in live if games[i].obs]


# ---------------------------------------------------------------- 练习入口（training-plan 06）


class Anchor(NamedTuple):
    root: int
    slot: str  # 入口名：第一底注是 Big、Boss，第二底注是 Small2、Big2、Boss2
    offset: int  # 动作前缀的长度，停在开打这个盲注之前
    env: Env


def entry_name(obs):
    return obs["next_blind"] + (str(obs["ante"]) if obs["ante"] > 1 else "")


def build_anchors(roots, choose, path=None, build=b0, task="ante"):
    """用固定策略和固定商店走 Train 根，到达即存，不看之后的胜负。

    存在选盲界面：恢复时先重抽未知的未来再发牌，得到的首手和自然到达时同分布，又不会反复练同一手牌。
    """
    anchors, rows, games = [], [], []

    def start(root):
        row = {"root": root, "entries": []}

        def watch(game, obs):
            name = entry_name(obs)
            if name == "Small":  # skip_tags 也记下：E20c 要从这里找投资标签的入口
                row.update(boss=obs["blinds"][2], skip_tags=obs["skip_tags"])
            else:
                row["entries"].append([name, len(game.log)])
                anchors.append(Anchor(root, name, len(game.log), game.env.clone()))

        game = Game(Env(root), build, watch)
        row["prefix"] = game.log
        return row, game

    for root in roots:
        row, game = start(root)
        rows.append(row)
        games.append(game)
    for _ in play_all(games, choose, task):
        pass
    if path:
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return anchors


class Launcher:
    """开新局。mixed 时按启动局数轮流用 cycle 里的入口，默认是新局、大盲、新局、Boss，即 50% / 25% / 25%。"""

    def __init__(self, init, anchors=(), build=b0, cycle=("new", "Big", "new", "Boss")):
        self.init, self.build, self.cycle = init, build, cycle
        self.count = dict.fromkeys(("new", *cycle), 0)
        self.pool = {s: [a for a in anchors if a.slot == s] for s in self.count if s != "new"}
        for pool in self.pool.values():
            np.random.default_rng(init).shuffle(pool)

    def __call__(self, mixed):
        total = sum(self.count.values())
        entry = self.cycle[total % len(self.cycle)] if mixed else "new"
        i = self.count[entry]
        self.count[entry] += 1
        if entry == "new":
            return entry, Game(Env(train_root(self.init, i)), self.build)
        env = self.pool[entry][i % len(self.pool[entry])].env.clone()
        env.resample_hidden(branch_seed(self.init, total))
        return entry, Game(env, self.build)
