"""牌力尺子：给一副牌组和牌型等级，按一个流派的简单打法把一个盲注打很多遍，看总分平均够过到第几底注的 Boss。

    python -m training.ruler steps    # 尺子觉得每一步值多少：升级、改花色、玻璃、钢铁、删牌、死神，前期和后期各多少，约 20 秒
    python -m training.ruler shape    # 改到第几张才开始值钱，约 15 秒
    python -m training.ruler check    # 和“条件到了再换流派”的真实结果对一对，要先跑过 training.switch walk，约 30 秒

用来回答两件事：换流派的好处能不能从牌组和等级里算出来；中间步骤的分能不能按“牌力涨了多少”来给。
打法：凑成就打（先打玻璃，钢铁尽量留在手里）；没凑成就把用不上的弃掉；弃牌用完就拿一次出牌去换牌。只看牌，不看网络，所以比网络打得笨：
玻璃会碎、Boss 的限制、凑不成时改打别的牌型，都没有算。四条流因此明显偏低。只适合比较同一个流派里哪一步更值。
"""

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from balatro_rl import SUITS, Env

from .branches import spread
from .confirm_plans import RUNS
from .decks import PLAIN
from .headstart import MIDDLE
from .plans import whole
from .report import table

BASE = {h["key"]: h for h in json.loads((Path(__file__).resolve().parent.parent / "tables/hands.json").read_text())}
NEED = np.log([60.0] + [2 * Env(0, {"ante": a}).observe()["targets"][0] for a in range(1, 9)] + [300_000.0])  # 每个底注 Boss 要多少分；最后一格是紫色容器
SCHOOLS = {"Straight": "顺子", "Flush": "同花", "Four of a Kind": "四条"}
WINDOWS = torch.zeros(10, 15, dtype=torch.bool)
for low in range(9):
    WINDOWS[low, low + 2 : low + 7] = True
WINDOWS[9, [14, 2, 3, 4, 5]] = True


def pack(decks):
    """一批牌组 → 每张牌的几个数，最后补一张空牌：筹码、加的倍率、打出去和留在手里各乘多少（取对数）。"""
    n = max(map(len, decks)) + 1
    out = {k: np.zeros((len(decks), n), np.float32) for k in ("chips", "add", "played", "held")}
    out |= {"suit": np.full((len(decks), n), -1), "rank": np.zeros((len(decks), n), np.int64), "wild": np.zeros((len(decks), n), bool)}
    for i, deck in enumerate(decks):
        for j, card in enumerate(deck):
            marks = [x for x in card[2:5] if x]
            twice = 2 if "Red" in marks else 1
            if "m_stone" in marks:
                out["chips"][i, j] = 50
                continue
            out["suit"][i, j], out["rank"][i, j], out["wild"][i, j] = SUITS.index(card[0]), card[1], "m_wild" in marks
            out["chips"][i, j] = twice * ((11 if card[1] == 14 else min(card[1], 10)) + 30 * ("m_bonus" in marks)) + 50 * ("foil" in marks)
            out["add"][i, j] = twice * 4 * ("m_mult" in marks) + 10 * ("holo" in marks)
            out["played"][i, j] = np.log(2) * twice * ("m_glass" in marks) + np.log(1.5) * ("polychrome" in marks)
            out["held"][i, j] = np.log(1.5) * twice * ("m_steel" in marks)
    return {k: torch.from_numpy(v) for k, v in out.items()} | {"size": torch.tensor([len(d) for d in decks])}


def top(score, ok, k):
    """每行在 ok 里挑 score 最高的 k 张。"""
    place = torch.where(ok, score, torch.full_like(score, -1e9)).argsort(1, descending=True).argsort(1)
    return ok & (place < (k if isinstance(k, int) else k[:, None]))


def chosen(school, g, live, worth):
    """这手牌里该留哪几张、凑成没有、凑成了打哪几张。"""
    n, room = live.shape
    if school == "Flush":
        each = torch.stack([((g["suit"] == s) | g["wild"]) & live for s in range(4)], 2)
    elif school == "Straight":  # 同一个点数只留最好的一张
        same = (g["rank"][:, :, None] == g["rank"][:, None, :]) & live[:, :, None] & live[:, None, :]
        order = worth + torch.arange(room)[None] * 1e-5
        first = live & ~(same & (order[:, None, :] > order[:, :, None])).any(2)
        each = WINDOWS[:, g["rank"]].permute(1, 2, 0) & first[..., None]
    else:
        count = ((g["rank"][:, :, None] == g["rank"][:, None, :]) & live[:, :, None] & live[:, None, :]).sum(2)
        keep = (g["rank"] == g["rank"].gather(1, (count * 100 + g["rank"]).argmax(1, keepdim=True))) & live
        return keep, keep.sum(1) >= 4, top(worth, keep, 4)
    best = (each.sum(1) + (each * worth[..., None]).sum(1) / 100).argmax(1)
    keep = each.gather(2, best[:, None, None].expand(n, room, 1))[..., 0]
    return keep, keep.sum(1) >= 5, top(worth, keep, 5)


def measure(decks, levels, school, room=8, hands=4, discards=3, trials=400, seed=0, chunk=60_000):
    """每副牌组打 trials 遍，返回 牌组 × trials 的总分。levels 每副一个 {牌型: 几级}；手牌数、出牌、弃牌次数可以是一个数，也可以每副一个。"""
    cards, n = pack(decks), len(decks)
    room, hands, discards = (torch.as_tensor(np.broadcast_to(np.asarray(x), (n,)).copy()) for x in (room, hands, discards))
    value = lambda hand, k: torch.tensor([float(BASE[hand]["s_" + k] + BASE[hand]["l_" + k] * (lv.get(hand, 1) - 1)) for lv in levels])
    main, five = [(value(h, "chips"), value(h, "mult")) for h in (school, "Five of a Kind")]
    gen, out = torch.Generator().manual_seed(seed), []
    for part in torch.arange(n).repeat_interleave(trials).split(chunk):
        rows, size, wide = len(part), cards["suit"].shape[1], int(room.max())
        key = torch.rand(rows, size, generator=gen)
        key[torch.arange(size)[None] >= cards["size"][part][:, None]] = 9.0  # 空牌排在最后
        order, blank = torch.cat([key.argsort(1), torch.full((rows, 12), size - 1)], 1), size + 11
        drawn = {k: v[part].gather(1, order) for k, v in cards.items() if k != "size"}
        at, held = room[part].clone(), torch.arange(wide)[None].repeat(rows, 1)
        held[held >= at[:, None]] = blank
        left, tosses, total = hands[part].clone(), discards[part].clone(), torch.zeros(rows)
        for _ in range(int((hands + discards).max())):
            g = {k: v.gather(1, held) for k, v in drawn.items()}
            live = g["rank"] > 0
            worth = g["played"] - g["held"] + g["chips"] / 1000
            score = lambda play, base: (base[0][part] + (g["chips"] * play).sum(1)) * (base[1][part] + (g["add"] * play).sum(1)) * ((g["played"] * play).sum(1) + (g["held"] * (live & ~play)).sum(1)).exp()
            keep, made, play = chosen(school, g, live, worth)
            points, going = score(play, main), left > 0
            if school == "Four of a Kind":  # 有 5 张时，打 4 张算四条，打 5 张算五条，挑分高的
                both = top(worth, keep, 5)
                better = (keep.sum(1) >= 5) & (score(both, five) > points)
                play, points = torch.where(better[:, None], both, play), torch.where(better, score(both, five), points)
            total += torch.where(going & made, points, torch.zeros(()))
            spare = top(-g["held"] * 10 - g["chips"] / 1000, live & ~keep, torch.where(made, 5 - play.sum(1), torch.full((rows,), 5)))
            gone = torch.where(made[:, None], play | (spare & (g["held"] == 0)), spare) & going[:, None]
            tosses, left = tosses - (going & ~made & (tosses > 0)).long(), left - (going & (made | (tosses == 0))).long()
            held = torch.where(gone, (at[:, None] + gone.long().cumsum(1) - 1).clamp(max=blank), held)
            at = at + gone.sum(1)
        out.append(total)
    return torch.cat(out).view(n, trials).numpy()


def antes(score):
    """总分够过到第几底注的 Boss，中间按对数内插。"""
    return np.interp(np.log(np.maximum(score, 60)), NEED, np.arange(len(NEED)))


OURS = {"Flush": lambda c: c[0] == "Hearts", "Straight": lambda c: c[1] in MIDDLE, "Four of a Kind": lambda c: c[1] == 9}  # 每个流派的主力牌


class Deck:
    """从 52 张开始，照一个流派一步步改。"""

    def __init__(self, school, rng, changed=0, glass=0, steel=0):
        self.school, self.rng, self.ours, self.cards = school, rng, OURS[school], list(PLAIN)
        self.put("m_glass", glass, True), self.put("m_steel", steel, False), self.change(changed)

    def copy(self):
        new = object.__new__(Deck)
        new.school, new.rng, new.ours, new.cards = self.school, self.rng, self.ours, list(self.cards)
        return new

    def some(self, ok, n):
        return self.rng.permutation([i for i, c in enumerate(self.cards) if ok(c) and not any(c[2:5])])[:n].tolist()

    def put(self, mark, n, on):
        for i in self.some(lambda c: self.ours(c) == on, n):
            self.cards[i] = (*self.cards[i][:2], mark, None, None)
        return self

    def change(self, n):
        """n 张别的牌改成主力牌：换花色，或者换点数。"""
        for i in self.some(lambda c: not self.ours(c), n):
            suit, rank = self.cards[i][:2]
            self.cards[i] = ("Hearts" if self.school == "Flush" else suit, rank if self.school == "Flush" else 9 if self.school == "Four of a Kind" else int(self.rng.choice(list(MIDDLE))), None, None, None)
        return self

    def drop(self, n):
        gone = set(self.some(lambda c: not self.ours(c), n))
        self.cards = [c for i, c in enumerate(self.cards) if i not in gone]
        return self

    def death(self):
        strong = [c for c in self.cards if self.ours(c) and c[2] == "m_glass"] or [c for c in self.cards if self.ours(c)]
        for i in self.some(lambda c: not self.ours(c), 1):
            self.cards[i] = strong[self.rng.integers(len(strong))]
        return self


# 阶段 → (主力牌型几级, 同花已改几张花色, 玻璃, 钢铁)。等级、玻璃、钢铁照现在的策略走到那个底注时的平均
STAGES = {"第 2 底注": (3, 0, 0, 0), "第 3 底注": (5, 3, 1, 0), "第 5 底注": (9, 9, 2, 1), "第 7 底注": (16, 15, 3, 3), "第 8 底注": (19, 15, 4, 4)}
STEPS = {"升 1 级": lambda d: d, "改 3 张花色": lambda d: d.change(3), "1 张玻璃": lambda d: d.put("m_glass", 1, True), "1 张钢铁": lambda d: d.put("m_steel", 1, False), "删 2 张": lambda d: d.drop(2), "死神抄 1 张": Deck.death}


def steps(decks=60, trials=700):
    """每个阶段再走一步，够过的底注多几个。同花和顺子各一张表。"""
    for school in ("Flush", "Straight"):
        rows, rng = [], np.random.default_rng(0)
        names = [s for s in STEPS if school == "Flush" or s != "改 3 张花色"]
        for stage, (level, changed, glass, steel) in STAGES.items():
            some = [Deck(school, rng, changed if school == "Flush" else 0, glass, steel) for _ in range(decks)]
            far = lambda make, up=0: antes(measure([make(d.copy()).cards for d in some], [{school: level + up}] * decks, school, trials=trials, seed=1)).mean(1)
            base = far(lambda d: d)
            rows.append([f"{stage}（{level} 级）", f"{base.mean():.2f}", *(f"{(far(STEPS[s], s == '升 1 级') - base).mean():+.2f}" for s in names)])
        yield SCHOOLS[school], table(["什么时候", "现在够过几个", *names], rows)


def shape(decks=40, trials=600, most=21):
    """别的都不变，只看改了几张牌：第 3、5、7 底注的家底各一张表。"""
    for stage in ("第 3 底注", "第 5 底注", "第 7 底注"):
        (level, _, glass, steel), rows = STAGES[stage], []
        for school, name in SCHOOLS.items():
            rng = np.random.default_rng(0)
            far = [antes(measure([Deck(school, rng, n, glass, steel).cards for _ in range(decks)], [{school: level}] * decks, school, trials=trials, seed=1)).mean() for n in range(0, most + 1, 3)]
            rows.append([name, *(f"{x:.2f}" for x in far)])
        yield f"{stage}的家底，主力牌型 {level} 级", table(["流派", *(f"改 {n} 张" for n in range(0, most + 1, 3))], rows)


def _home(seed):
    from .switch import pick

    out = []
    for root, prefix, about in pick(seed):
        env = Env(root)
        for action in prefix:
            env.step(action)
        obs = env.observe()
        out.append((root, seed, whole(obs), dict(obs["levels"]), obs["hand_size"], obs["round_hands"], obs["round_discards"], about["ante"]))
    return out


def check(seeds=RUNS, trials=400):
    """换流派测试的局面：尺子说同花比顺子强多少，和真打出来的对一对；再看它补不补得上价值头漏掉的。"""
    from . import switch

    with multiprocessing.get_context("spawn").Pool(len(seeds)) as pool:
        some = [x for part in pool.map(_home, seeds) for x in part]
    found = switch.gather(seeds)
    roots, seed, decks, levels, room, hands, discards, ante = map(list, zip(*some))
    roots, seed, ante = np.array(roots), np.array(seed), np.array(ante)
    assert (roots == np.concatenate([x["root"] for x in found])).all()
    far, head = np.concatenate([x["stage"] for x in found]) // 3, np.concatenate([x["value"] for x in found])
    power = {s: antes(measure(decks, levels, s, room, hands, discards, trials)).mean(1) for s in SCHOOLS}
    gain = {w: (far[:, i] - far[:, 0]).astype(float) for i, w in enumerate(switch.WAYS)}
    gap, rows = power["Flush"] - power["Straight"], []
    say = lambda x, on: "{:+.2f} ±{:.2f}".format(*spread(x.mean(1)[on], roots[on]))
    for lo, hi in ((-9, -2), (-2, -1), (-1, 0), (0, 0.5), (0.5, 9)):
        on = (gap >= lo) & (gap < hi)
        rows.append([f"{lo} 到 {hi}", f"{on.sum()}", f"{far[on, 0].mean():.2f}", say(gain["同花流"], on), say(gain["顺子流"], on), say(gain["同花流"] - gain["顺子流"], on)])
    yield "尺子说同花比顺子多够过几个底注", table(["同花减顺子", "几个局面", "照它自己的", "同花流多过几个", "顺子流多过几个", "同花流减顺子流"], rows)

    def explained(columns, y):
        """拿两次训练的局面拟合，考第三次的：解释了多少方差。"""
        x, guess = np.column_stack([np.ones(len(y)), *columns]), np.zeros(len(y))
        for s in seeds:
            guess[seed == s] = x[seed == s] @ np.linalg.lstsq(x[seed != s], y[seed != s], rcond=None)[0]
        return f"{1 - ((y - guess) ** 2).mean() / y.var():.1%}"

    best, when, rows = np.maximum(power["Straight"], power["Flush"]), [(ante == a).astype(float) for a in sorted(set(ante))[1:]], []
    for name, y, plan, mine in [("照它自己的，过几个底注", far[:, 0].astype(float), None, None), ("改走同花流，多过几个", gain["同花流"], 1, "Flush"), ("改走四条流，多过几个", gain["四条流"], 2, "Four of a Kind")]:
        luck, mean = (y.var(1, ddof=1) / y.shape[1]).mean(), y.mean(1)
        value = head[:, 0] if plan is None else head[:, plan] - head[:, 0]
        ruler = [best, *when] if mine is None else [power[mine] - (power["Straight"] if mine == "Flush" else best), best, *when]
        rows.append([name, f"{1 - luck / mean.var():.1%}", explained([value], mean), explained(ruler, mean), explained([value, *ruler], mean)])
    yield "能解释多少", table(["要猜的数", "除去运气，最多能解释", "价值头", "尺子和第几底注", "两个一起"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["steps", "shape", "check"])
    for title, lines in {"steps": steps, "shape": shape, "check": check}[parser.parse_args().what]():
        print(f"\n{title}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
