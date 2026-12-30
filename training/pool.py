"""起点库：训练时不只从头开局，也从牌局的半路接着打（joint 的 --drill）。这里存着那些半路的局面。

    python -m training.pool 111 112 113    # 每次训练一份，从它自己的策略存好的 1 万多局里取，约 20 秒

存的是“开局种子 + 走过的动作”，要用时照着走一遍再重抽没看到的牌，几毫秒。每一局的每个底注记两处：底注开头的第一家店、Boss 门口。

专项练习（--drill）从这里取起点，一样一个名目，名目后面是每次更新练几场：
door   从 Boss 门口开打，打完就停。练的是手法：先出哪手、弃几张、什么时候用塔罗牌。
ante   从底注的第一家店开始，打过这个底注的 Boss 就停。练的是准备：知道这个底注要碰上谁，提前囤什么。
flush  从底注的第一家店一直打到底，只挑同花占优的局面：同花的等级不低于顺子，或者最多的两种花色占到六成半。
same   一直打到底，只挑适合三条、葫芦、四条的局面：有一张叠了两种以上强化的牌，或者同一个点数有 7 张以上。
strong 一直打到底，局面是照真的牌局改出来的：一张牌叠上几种强化，再抄几份，越靠后抄得越多，见 strong_start。真的牌局里这种局面太少（走到第 8 底注的局，4% 有三张同样的强牌），靠自己碰学不到。
scope  一直打到底，也是照真的牌局改的：送上望远镜和天文台，槽位里先放 0 到几张主力牌型的星球，见 scope_start。平时能买到天文台的局只有 4%。
blue   一直打到底，也是照真的牌局改的：给 1 到 4 张牌盖上蓝色蜡封，见 blue_start。平时八成的盲注手里一张蓝封都没有，两张一起留住的只有 2%，样本太少。
any    一直打到底，什么局面都要。流派的价值头要见过不适合自己的局面，才知道什么时候不该轮到它。

door、ante 后面可以加 @Boss，只练这一种，比如 door@bl_eye:1600。不加就几种 Boss 一起练：

door、ante 两样会换掉这个底注的 Boss：ante 按“最近的牌局里因为它少赢多少”来抽，见 HARD；door 还看手法有多少余地，见 DOOR。停下来时没有输赢，拿下一家店的估价当结果，所以把塔罗牌和钱都用光来过关并不划算。
"""

import argparse
import gzip
import multiprocessing
import pickle
import zlib
from typing import NamedTuple

import numpy as np
from balatro_rl import Env

from .ante_two import DATA
from .encoding import BOSS_ANTE, OBSERVATORY
from .runner import PLANET_HAND

OUT = DATA / "pool"
FINAL = tuple(b for b in BOSS_ANTE if "final" in b)  # 只在第 8 底注出现
# 每种 Boss 抽到的机会之比。先算“它要是和没有限制的 Boss 一样容易，通关率高几个百分点”（2026-12-28 量的，单个策略 2.5 万局），再开平方，免得全练头两种。
# 巨蟒按平方根是 0.4，另外调高：换一种弃法就能多过 7 个百分点，说明手法还没学到
HARD = {
    "bl_final_vessel": 1.7, "bl_flint": 1.45, "bl_water": 1.0, "bl_wall": 0.95, "bl_eye": 0.8, "bl_hook": 0.7, "bl_manacle": 0.65, "bl_mouth": 0.65,
    "bl_needle": 0.6, "bl_arm": 0.6, "bl_fish": 0.6, "bl_serpent": 0.7,
}  # fmt: skip
# 从门口开打时另有一份：练的是手法，所以手法还有余地的多练。每一步把几种打法各往后试打 12 遍再选，60 场里眼睛多过 15 个百分点、燧石 11、巨蟒 7、水 5，别的看不出差别
DOOR = {
    "bl_flint": 2.0, "bl_eye": 2.0, "bl_final_vessel": 1.2, "bl_water": 1.2, "bl_serpent": 1.2, "bl_manacle": 0.6, "bl_mouth": 0.6, "bl_wall": 0.6,
    "bl_hook": 0.5, "bl_arm": 0.5, "bl_needle": 0.4, "bl_fish": 0.4,
}  # fmt: skip
OTHER = 0.15  # 别的 Boss 也偶尔练到
SHORT = ("door", "ante")
KINDS = (*SHORT, "flush", "same", "strong", "blue", "scope", "any")
short = lambda kind: kind.split("@")[0] in SHORT  # 这个名目是不是打过这个底注就停
SAME = {"Full House": 0.4, "Four of a Kind": 0.35, "Three of a Kind": 0.25}  # 靠同一个点数的几种牌型，和它们当主力的机会
# 强牌叠哪几样（强化、版本、蜡封）→ 抽到的机会之比。标准包里红封比多彩常见，玻璃靠正义，所以玻璃加红封最多
STAR = {
    ("m_glass", None, "Red"): 5, ("m_glass", "polychrome", None): 2, ("m_glass", "polychrome", "Red"): 2, ("m_glass", "holo", "Red"): 1, ("m_glass", "foil", "Red"): 1,
    ("m_glass", "holo", None): 1, (None, "polychrome", "Red"): 1, ("m_mult", None, "Red"): 1,
}  # fmt: skip


class Spot(NamedTuple):
    """库里的一个局面。前两项说在哪一局的第几步，后面几项用来挑。"""

    game: int
    step: int
    ante: int
    door: int  # 1 是 Boss 门口，0 是底注的第一家店
    straight: int
    flush: int
    suits: float  # 最多的两种花色占几成
    ranks: int  # 最多的点数有几张
    strong: int  # 叠了两种以上强化的牌有几张


def spots_of(job):
    """一局里每个底注的开头和 Boss 门口。第 1 底注的开头没有店，不算。"""
    game, root, log = job
    env, out, seen = Env(root), [], set()
    for step, action in enumerate(log):
        o = env.observe()
        at_door = action == ("play_blind",) and o["next_blind"] == "Boss"
        if (key := (o["ante"], at_door)) not in seen and (at_door or o["phase"] == "shop" and o["next_blind"] == "Small" and o["ante"] > 1):
            seen.add(key)
            deck = [c for zone in ("hand", "unseen", "discard") for c in o[zone] if c]
            suits, ranks = np.unique([c[0] for c in deck], return_counts=True)[1], np.unique([c[1] for c in deck], return_counts=True)[1]
            out.append(Spot(game, step, o["ante"], int(at_door), o["levels"]["Straight"], o["levels"]["Flush"], np.sort(suits)[-2:].sum() / len(deck), ranks.max(), sum(sum(x is not None for x in c[2:5]) > 1 for c in deck)))
        env.step(action)
    return out


def games(seed):
    """这次训练存好的牌局：它自己的两个版本、两个版本合成的那个，还有三个策略投票打的。每项是 (开局种子, 动作)。"""
    from .studies import confirm_curve  # 它们都要用到训练的代码，训练的代码又要用到这里，所以建库时才导入
    from . import vote  # 它们都要用到训练的代码，训练的代码又要用到这里，所以建库时才导入

    roots = confirm_curve.openings(seed)
    paths = [confirm_curve.path(seed, name, "-logs.pkl.gz") for name in (confirm_curve.PLAIN, confirm_curve.STEEP)] + [vote.OUT / who / f"{seed}-logs.pkl.gz" for who in ("mix", "plain", "steep", "both")]
    return [x for path in paths for x in zip(roots, pickle.loads(gzip.decompress(path.read_bytes())))]


def build(seed, workers=16):
    some = games(seed)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        spots = [x for part in pool.imap(spots_of, [(i, *x) for i, x in enumerate(some)], chunksize=64) for x in part]
    OUT.mkdir(exist_ok=True)
    logs = [zlib.compress(pickle.dumps(log), 1) for _, log in some]
    (OUT / f"{seed}.pkl").write_bytes(pickle.dumps({"root": np.array([r for r, _ in some]), "logs": logs, "spots": np.array(spots, float)}))
    x = np.array(spots, float)
    print(f"{seed}：{len(some):,} 局，{len(x):,} 个局面，各底注开头 {[int(((x[:, 2] == a) & (x[:, 3] == 0)).sum()) for a in range(2, 9)]}，Boss 门口 {[int(((x[:, 2] == a) & (x[:, 3] == 1)).sum()) for a in range(1, 9)]}", flush=True)


def strong_start(o, rng, star=None):
    """照一个真的局面（底注的第一家店）改出“手里有一张超强的牌”的开局：从这个底注的小盲开始，牌组、钱、优惠券、槽位照旧，只改三样。

    1. 挑一张牌叠上几种强化，再抄 0 到 2 × (底注 − 1) 份，平均抄三成半，盖掉没有强化的牌；
    2. 槽位还有空的话，三成机会给一张死神、两成给两张；
    3. 三分之二的机会把顺子、同花多升的等级挪给三条、葫芦、四条，像是早就改走这条路；不挪的像是现在才改道。"""
    deck, plain = [c[:5] for zone in ("hand", "unseen", "discard") for c in o[zone] if c], lambda c: c[2] is None and c[3] is None and c[4] is None
    star = star or list(STAR)[rng.choice(len(STAR), p=np.array(list(STAR.values())) / sum(STAR.values()))]
    spare = [i for i in rng.permutation(len(deck)).tolist() if deck[i][2] != "m_stone"]
    first = spare[0]
    deck[first] = (*deck[first][:2], *star)
    for i in [i for i in spare[1:] if plain(deck[i])][: rng.binomial(2 * (o["ante"] - 1), 0.35)]:
        deck[i] = deck[first]
    held, levels = [k for k, _ in o["consumables"]], dict(o["levels"])
    held += ["c_death"] * min(int(rng.choice([0, 1, 2], p=[0.5, 0.3, 0.2])), o["consumable_slots"] - len(held))
    if rng.random() < 2 / 3:
        extra = sum(levels[h] - 1 for h in ("Straight", "Flush"))
        levels["Straight"] = levels["Flush"] = 1
        main = str(rng.choice(list(SAME), p=list(SAME.values())))
        for h in rng.choice([main, *SAME], extra, p=[0.7, *[0.1] * len(SAME)]):  # 七成升主力，其余分给三种
            levels[str(h)] += 1
    return {"deck": deck, "levels": levels, "dollars": o["dollars"], "vouchers": list(o["vouchers"]), "consumables": held, "ante": o["ante"]}


def blue_start(o, rng):
    """照一个真的局面改出“牌组里有几张蓝封”的开局：给 1 到 4 张还没有蜡封的牌盖上，别的都照旧。槽位还有空的话，三成机会给一张死神，可以再抄一张。"""
    deck, held = [c[:5] for zone in ("hand", "unseen", "discard") for c in o[zone] if c], [k for k, _ in o["consumables"]]
    for i in rng.permutation([i for i, c in enumerate(deck) if c[4] is None])[: 1 + rng.binomial(3, 0.5)].tolist():
        deck[i] = (*deck[i][:4], "Blue")
    held += ["c_death"] * int(rng.random() < 0.3 and len(held) < o["consumable_slots"])
    return {"deck": deck, "levels": dict(o["levels"]), "dollars": o["dollars"], "vouchers": list(o["vouchers"]), "consumables": held, "ante": o["ante"]}


def weights(kind="ante"):
    """每种 Boss 抽到的机会，合计是 1。"""
    w = np.array([(DOOR if kind == "door" else HARD).get(b, OTHER) for b in BOSS_ANTE])
    return dict(zip(BOSS_ANTE, w / w.sum()))


def scope_start(o, rng):
    """照一个真的局面改出“有天文台”的开局：买好望远镜和天文台，槽位里放 0 张到放满为止的主力牌型星球（等级最高的那种，一样高的看打过几次），剩下的格子还是原来的牌。"""
    deck, levels = [c[:5] for zone in ("hand", "unseen", "discard") for c in o[zone] if c], dict(o["levels"])
    main, most = max(levels, key=lambda h: (levels[h], o["times_played"][h])), o["consumable_slots"]
    held = [next(k for k, h in PLANET_HAND.items() if h == main)] * int(rng.integers(most + 1)) + [k for k, _ in o["consumables"]]
    tickets = [*o["vouchers"], *(v for v in ("v_telescope", OBSERVATORY) if v not in o["vouchers"])]
    return {"deck": deck, "levels": levels, "dollars": o["dollars"], "vouchers": tickets, "consumables": held[:most], "ante": o["ante"]}


MADE = {"strong": strong_start, "blue": blue_start, "scope": scope_start}  # 照真的局面改出来的名目


class Pool:
    """从库里抽起点。start(名目, 随机数, 重抽种子) 返回 crew.begin 认得的写法，同样的随机数抽到同一个。"""

    def __init__(self, seed, goods):
        x = pickle.loads((OUT / f"{seed}.pkl").read_bytes())
        self.root, self.logs, s, self.goods = x["root"], x["logs"], x["spots"], goods
        ante, door, open_ = s[:, 2], s[:, 3] == 1, s[:, 3] == 0
        self.spots, self.boss = s, {k: weights(k) for k in SHORT}
        fit = {
            "flush": open_ & ((s[:, 5] >= s[:, 4]) & (s[:, 5] > 1) | (s[:, 6] >= 0.65)),
            "same": open_ & ((s[:, 8] > 0) | (s[:, 7] >= 7)),
            "strong": open_,
            "blue": open_,
            "scope": open_,
            "any": open_,
            "door": door,
            "ante": open_,
        }
        self.rows = {k: {a: np.flatnonzero(on & (ante == a)) for a in range(2, 9)} for k, on in fit.items()}
        self.rows = {k: {a: r for a, r in v.items() if len(r) >= 20} for k, v in self.rows.items()}

    def pick(self, kind, rng, antes):
        """先随便挑一个底注，再在里面随便挑一个局面：(开局种子, 走过的动作, 第几底注)。"""
        a = int(antes[rng.integers(len(antes))])
        rows = self.rows[kind][a]
        game, step = self.spots[rows[rng.integers(len(rows))]][:2].astype(int)
        return int(self.root[game]), pickle.loads(zlib.decompress(self.logs[game]))[:step], a

    def start(self, kind, rng, reseed):
        kind, _, boss = kind.partition("@")
        ready = self.rows[kind]
        if kind in SHORT:  # 先抽 Boss，再在它会出现的底注里抽一个
            odds = self.boss[kind]
            meets = {b: [a for a in ([8] if b in FINAL else range(max(2, BOSS_ANTE[b]), 8)) if a in ready] for b in ([boss] if boss else odds)}
            names = [b for b in meets if meets[b]]
            odds = np.array([odds[b] for b in names])
            boss = names[rng.choice(len(names), p=odds / odds.sum())]
            antes = meets[boss]
        else:
            antes = [a for a in ready if a < (6 if kind == "blue" else 8)]  # 最后一个底注才换流派没有意义；蓝封要靠攒，更要早
        root, actions, a = self.pick(kind, rng, antes)
        if kind in MADE:
            env = Env(root)
            for action in actions:
                env.step(action)
            return reseed, MADE[kind](env.observe(), rng), 1.0, 0, self.goods
        return (root, None, 1.0, 0, self.goods), actions, reseed, None, boss, a if kind in SHORT else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seeds", type=int, nargs="+")
    for seed in parser.parse_args().seeds:
        build(seed)


if __name__ == "__main__":
    main()
