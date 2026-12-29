"""牌局解剖：确认局里每打一个盲注记一行，回答四个问题：输在哪、为什么输、什么样的局走得远、运气占多少。

    python -m training.studies.anatomy 91 92      # 重打这两次训练的确认开局，存下动作记录和每个盲注一行的明细，每次训练约 3 分钟
    python -m training.studies.anatomy            # 只看存好的明细，打印统计

重打的结果必须和确认实验逐局相同。之后的统计全部从动作记录逐步重放得到，不用显卡。
“大牌”指顺子、同花和更大的牌型。
"""

import gzip
import json
import pickle
import sys
from collections import Counter

import numpy as np
import torch
from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env

from ..crew import tour
from ..dig import sight
from ..encoding import CHIPS, GRID, SLOTS, TAROTS, C, encode, width
from ..encoding import table as original
from ..replay import goods, item_of, network, store
from ..runner import PLANET_HAND
from ..splits import CONFIRM6
from ..text import table
from .confirm import interval
from .confirm_deck import OUT, cases
from .confirm_full import FULL, GAMES, START, load
from .journey import ANTES, main_hand, whole_deck
from .study import BOSS

_HAND = {h["key"]: h for h in original("hands")}
BIG = set(HANDS[: HANDS.index("Straight") + 1])
AVERAGE = 5 * np.mean(CHIPS)  # 五张普通牌平均多少筹码
MARKS = (*ENHANCEMENTS, *EDITIONS, *SEALS)
COLUMNS = (
    "game", "ante", "slot", "boss",  # 第几局、第几底注、哪个盲注（0 小盲、1 大盲、2 Boss）、哪种 Boss（BOSS 里第几个，不是 Boss 战是 -1）
    "target", "total", "won", "best", "plays", "discards", "thrown", "big", "extra",  # 目标分、总分、过了没有、最高一手、出牌弃牌几次、弃掉几张、打出几手大牌、再多一手大牌大约多少分
    "hands", "one",  # 开打时有几次出牌、一手没有强化的大牌多少分
    "cash", "held", "top", "main", "size", "suit", "stacked", *MARKS,  # 开打时的钱、手里几张塔罗牌、最高的牌型等级、主牌型（HANDS 里第几个）、牌组几张、最多的花色占多少、叠了两种以上强化的牌、各种强化几张
    "packs", "singles", "rolls", "used",  # 到这时一共开了几个包、买了几张单张、刷新几次、用掉几张消耗牌
)  # fmt: skip


def bare(hand, level):
    """这种牌型在这个等级，五张普通牌大约打多少分。"""
    h = _HAND[hand]
    return (h["s_chips"] + h["l_chips"] * (level - 1) + AVERAGE) * (h["s_mult"] + h["l_mult"] * (level - 1))


def clean(levels):
    """一手没有强化的大牌大约多少分：顺子和同花里按当时的等级取分高的。"""
    return max(bare(h, levels[h]) for h in ("Straight", "Flush"))


def marked(obs):
    """整副牌里带强化、版本或蜡封的有几张。"""
    return sum(any(c[2:5]) for c in whole_deck(obs))


def fights(game, root, log):
    """一局里每个打过的盲注一行，列见 COLUMNS；还有这局各种决定做了几次：动作名，后面写明用掉的是什么、在哪用，“选目标”是其中要选牌的。
    火祭另外记：前期（第 1 到 4 底注）和后期各拿几次，其中几次至少烧掉一张带强化、版本或蜡封的牌。"""
    env, out, did, row, big, busy = Env(root), [], Counter(), None, [], False  # busy：正在打一个盲注
    for action in log:
        kind = action[0]
        if kind == "play_blind":
            obs = env.observe()
            cards = whole_deck(obs)
            marks = Counter(x for c in cards for x in c[2:5] if x)
            slot = obs["next_blind"]
            row = {
                "game": game, "ante": obs["ante"], "slot": SLOTS[slot], "boss": list(BOSS).index(obs["blinds"][2]) if slot == "Boss" else -1,
                "one": clean(obs["levels"]), "cash": obs["dollars"], "held": sum(k in TAROTS for k, _ in obs["consumables"]),
                "top": max(obs["levels"].values()), "main": HANDS.index(main_hand(obs)), "size": len(cards),
                "suit": max(sum(c[0] == s and c[2] != "m_stone" for c in cards) for s in SUITS) / len(cards),
                "stacked": sum(sum(x is not None for x in c[2:5]) > 1 for c in cards), **{m: marks[m] for m in MARKS},
                "packs": did["open_pack"], "singles": did["buy_and_use"] + did["buy_card"], "rolls": did["reroll"], "used": did["use"] + did["pick"] + did["buy_and_use"],
                "total": 0, "won": 0, "best": 0, "plays": 0, "discards": 0, "thrown": 0,
            }  # fmt: skip
            big, busy = [], True
            out.append(row)
        elif kind == "play":
            row["plays"] += 1
        elif kind == "discard":
            row["discards"] += 1
            row["thrown"] += action[1].bit_count()
        elif kind in ("use", "buy_and_use"):
            planet = item_of(env.observe(), action) in PLANET_HAND
            did[kind, "星球牌" if planet else "战斗中" if busy else "商店里"] += 1
        did[kind] += 1
        did["选目标"] += kind in ("use", "pick") and action[2] is not None
        obs = env.observe() if kind == "pick" else None
        fire = obs and obs["pack"][action[1]] == "c_immolate"
        if fire:
            had, when = marked(obs), "前期" if obs["ante"] < 5 else "后期"
        for e in env.step(action)[2]:
            if e[0] == "blind_started":
                row["target"], row["hands"] = e[2], env.observe()["hands_left"]
            elif e[0] == "hand_scored":
                row["total"] += e[4]
                row["best"] = max(row["best"], e[4])
                big += [e[4]] * (e[1] in BIG)
            elif e[0] in ("blind_defeated", "won"):
                row["won"], busy = 1, False
            row["big"], row["extra"] = len(big), np.mean(big) if big else row["one"]
        if fire:
            did["火祭", when] += 1
            did["火祭", when, "烧掉强化"] += marked(env.observe()) < had
    return [[r[c] for c in COLUMNS] for r in out], did


live = lambda c: c is not None and c[4] == "Blue" and not c[6]  # 还有用的蓝封。被 Boss 弄失效的，过关时不给星球牌
STRIKES = ("game", "ante", "slot", "blue", "gold", "now", "kept", "got", "main", "plays", "discards", "won")


@torch.no_grad()
def strikes(roots, logs, block=64):
    """手里第一次有了“打出去一定过关”的牌，这以后怎么打。每个这样的盲注一行，列见 STRIKES：
    这时手里和牌库里还有几张蓝封、几张黄金牌和金封（blue、gold），当场打完最多能留住几张蓝封（now）；
    后来过关时留住了几张（kept）、换到几张星球牌（got）、最后一手是不是等级最高的牌型（main），中间多打了几手小牌、多弃了几次牌（plays、discards），过了没有（won）。"""
    out = []
    for low in range(0, len(logs), block):
        todo, rows = [], []  # todo：(第几行, 是不是出牌, 局面)
        for game in range(low, min(low + block, len(logs))):
            env = Env(roots[game])
            for action in logs[game]:
                kind = action[0]
                obs = env.observe() if kind in ("play_blind", "play", "discard") else None
                if kind == "play_blind":
                    rows.append(dict.fromkeys(STRIKES, 0) | {"game": game, "ante": obs["ante"], "slot": SLOTS[obs["next_blind"]]})
                elif obs:
                    todo.append((len(rows) - 1, kind == "play", obs))
                events = env.step(action)[2]
                if kind == "play" and any(e[0] in ("blind_defeated", "won") for e in events):
                    rows[-1]["won"] = 1
                    rows[-1]["kept"] = sum(live(c) and not action[1] >> i & 1 for i, c in enumerate(obs["hand"]))
                    rows[-1]["got"] = sum(e[0] == "consumable_created" and e[1] in PLANET_HAND for e in events)
                    rows[-1]["main"] = any(e[0] == "hand_scored" and obs["levels"][e[1]] == max(obs["levels"].values()) for e in events)
        ready = set()
        for i in range(0, len(todo), 512):
            some = todo[i : i + 512]
            raw = encode([obs for *_, obs in some])
            beats = sight(raw)[2]
            blue = C["blue"][raw.cards[:, : (w := width(raw.cards))]].float()
            stay = torch.where(beats, blue.sum(1, keepdim=True) - blue @ GRID[w].subs.T, -1.0).amax(1).tolist()  # 一种过关的打法都没有是 -1
            for (at, play, obs), now in zip(some, stay):
                row = rows[at]
                if now >= 0 and at not in ready:
                    ready.add(at)
                    there = [c for zone in ("hand", "unseen") for c in obs[zone] if c is not None]
                    row |= {"now": now, "blue": sum(map(live, there)), "gold": sum(c[2] == "m_gold" or c[4] == "Gold" for c in there)}
                if at in ready:
                    row["plays" if play else "discards"] += 1
        for at in sorted(ready):
            rows[at]["plays"] -= rows[at]["won"]  # 过关的那一手不算多打
            out.append([rows[at][c] for c in STRIKES])
    return np.array(out, np.float32).reshape(-1, len(STRIKES))


WHY = ("弃牌用完了", "还有弃牌", "最后一手", "找蓝封或黄金牌", "白打")


@torch.no_grad()
def small(roots, logs):
    """顺子以下的小牌打来干什么：{(底注, 牌型): 打了几手, (底注, 牌型, "过关"): 正好打过关的, (底注, 牌型, 原因): 没过关的，原因见 WHY}。
    手里已经有必过的牌还打小牌，是在找蓝封、黄金牌、金封，没得找就是白打；没有必过的牌，看这是不是最后一次出牌，弃牌用完了没有。"""
    n, todo = Counter(), []

    def sort_out():
        ready = sight(encode([obs for *_, obs in todo]))[2].any(1).tolist() if todo else []
        for (kind, obs), sure in zip(todo, ready):
            there = [c for zone in ("hand", "unseen") for c in obs[zone] if c is not None]
            seek = any(live(c) or c[2] == "m_gold" or c[4] == "Gold" for c in there)
            n[obs["ante"], kind, WHY[3 if seek else 4] if sure else WHY[2 if obs["hands_left"] == 1 else 0 if obs["discards_left"] == 0 else 1]] += 1
        todo.clear()

    for root, log in zip(roots, logs):
        env = Env(root)
        for action in log:
            obs = env.observe() if action[0] == "play" else None
            events = env.step(action)[2]
            kind = next((e[1] for e in events if e[0] == "hand_scored"), None) if obs else None
            if kind is None or kind in BIG:
                continue
            n[obs["ante"], kind] += 1
            if any(e[0] in ("blind_defeated", "won") for e in events):
                n[obs["ante"], kind, "过关"] += 1
            else:
                todo.append((kind, obs))
            if len(todo) == 512:
                sort_out()
    sort_out()
    return n


LATE = ("won", "suit", "rank", "size", "best")


def late(roots, logs, stage):
    """走到第 8 底注的局，每局一行：通关没有；开打第 8 底注时，最多的花色占牌组多少、最多的点数有几张、牌组几张；第 8 底注里分数最高的一手是什么牌型（HANDS 里第几个，一手都没打是 -1）。"""
    out = []
    for i in np.flatnonzero(np.asarray(stage) >= 21):
        env, row, top = Env(roots[i]), [stage[i] == 24, 0, 0, 0, -1], -1
        for action in logs[i]:
            obs = env.observe() if action[0] in ("play_blind", "play") else None
            if action[0] == "play_blind" and (obs["ante"], obs["next_blind"]) == (8, "Small"):
                cards = whole_deck(obs)
                most = lambda at: max(Counter(c[at] for c in cards if c[2] != "m_stone").values())
                row[1:4] = most(0) / len(cards), most(1), len(cards)
            for e in env.step(action)[2]:
                if e[0] == "hand_scored" and obs["ante"] == 8 and e[4] > top:
                    row[4], top = HANDS.index(e[1]), e[4]
        out.append(row)
    return np.array(out, np.float32).reshape(-1, len(LATE))


SUIT_CARDS = ("c_star", "c_moon", "c_sun", "c_world")


def pushed(roots, logs):
    """每局一行：同一种花色的塔罗牌最多用了几张（连着改同一种花色的局，这个数才大）；
    换花色的塔罗牌在货架和塔罗包里见到几张、拿了几张，先数牌组里没有蓝封时的，再数有蓝封时的。"""
    out = np.zeros((len(roots), 5), int)
    for row, root, log in zip(out, roots, logs):
        env, n, fresh = Env(root), Counter(), {"shop"}  # fresh：货架或塔罗包刚换过一批，还没数
        for action in log:
            obs, kind, shown = env.observe(), action[0], []
            if obs["phase"] in fresh:
                shown = obs["pack"] if obs["phase"] == "tarot_pack" else [x for x, _ in obs["shop"]]
                fresh.remove(obs["phase"])
            item = item_of(obs, action) if kind in ("use", "buy_and_use", "buy_card", "pick") else None
            if any(c in SUIT_CARDS for c in (item, *shown)):
                blue = 2 * any(c[4] == "Blue" for c in whole_deck(obs))
                row[1 + blue] += sum(c in SUIT_CARDS for c in shown)
                row[2 + blue] += item in SUIT_CARDS and kind != "use"
                n[item] += kind != "buy_card"
            if kind in ("leave_shop", "reroll", "open_pack"):
                fresh.add("tarot_pack" if kind == "open_pack" else "shop")
            env.step(action)
        row[0] = max(n[c] for c in SUIT_CARDS)
    return out


def habits(x, games):
    """strikes 的一张明细归成几个数。还有蓝封可找的盲注（cases 个）里：当场能留几张、实际留几张、换到几张星球牌、多打几手、多弃几次的平均，
    留得比当场少的（less）、没过的（lost）、多打过的（tries）各占几成。第 4 底注起留着蓝封过关的，最后一手是主力牌型的占几成（main）。蓝封、黄金牌、金封都没有时，平均每局白白多打几手（idle）。"""
    x = {c: x[:, i] for i, c in enumerate(STRIKES)}
    blue, none = x["blue"] > 0, (x["blue"] == 0) & (x["gold"] == 0)
    mean = lambda v, on=blue: v[on].mean() if on.any() else np.nan
    return {k: mean(x[k]) for k in ("now", "kept", "got", "plays", "discards")} | {
        "less": mean(x["kept"] < x["now"]), "lost": mean(x["won"] == 0), "tries": mean(x["plays"] > 0), "main": mean(x["main"], (x["kept"] > 0) & (x["ante"] > 3)), "cases": int(blue.sum()), "idle": x["plays"][none].sum() / games}  # fmt: skip


def path(seed, name, what):
    return OUT / f"{seed}-{name}-{what}"


def collect(seed, name, run):
    """重打这次训练的确认开局，存下动作记录，再逐步重放成明细。"""
    roots, file = CONFIRM6[seed % 4 * GAMES :][:GAMES], path(seed, name, "logs.pkl.gz")
    if not file.exists():
        logs, stage = tour(network(run), store(run, raw=True), goods(run), roots)
        assert (stage == load(seed, name, OUT)).all(), "重打的结果和确认实验不一样"
        file.write_bytes(gzip.compress(pickle.dumps(logs), 4))
    logs = pickle.loads(gzip.decompress(file.read_bytes()))
    x, did = [], Counter()
    for i, (root, log) in enumerate(zip(roots, logs)):
        rows, n = fights(i, root, log)
        x += rows
        did += n
    x = np.array(x, np.float32)
    assert (Table(x, len(roots)).stage == load(seed, name, OUT)).all(), "重放和确认实验对不上"
    np.savez_compressed(path(seed, name, "fights.npz"), x=x)
    np.savez_compressed(path(seed, name, "strikes.npz"), x=strikes(roots, logs))
    path(seed, name, "acts.json").write_text(json.dumps({" ".join(k) if isinstance(k, tuple) else k: v / len(roots) for k, v in did.items()}, ensure_ascii=False))
    path(seed, name, "small.pkl").write_bytes(pickle.dumps(small(roots, logs)))
    np.savez_compressed(path(seed, name, "late.npz"), x=late(roots, logs, load(seed, name, OUT)), pushed=pushed(roots, logs))


class Table:
    """一次训练的明细。t["cash"] 是一列；t[条件] 是满足条件的几行。stage 是每局一共打过几个盲注，筛过以后也还是整局的结果。"""

    def __init__(self, x, games, stage=None):
        self.x, self.games, self.stage = x, games, stage
        if stage is None:
            self.stage = np.zeros(games, int)
            np.maximum.at(self.stage, self["game"].astype(int), ((self["ante"] * 3 - 2 + self["slot"]) * self["won"]).astype(int))

    def __getitem__(self, key):
        return self.x[:, COLUMNS.index(key)] if isinstance(key, str) else Table(self.x[key], self.games, self.stage)

    def __len__(self):
        return len(self.x)

    def end(self):
        """每一行所在的那一局，最后打过几个盲注。"""
        return self.stage[self["game"].astype(int)]


def tables(name, seeds):
    return [Table(np.load(path(s, name, "fights.npz"))["x"], GAMES) for s in seeds]


def acts(name, seeds):
    """平均每局做几次这种决定，见 fights。几次训练取平均。"""
    each = [Counter(json.loads(path(s, name, "acts.json").read_text())) for s in seeds]
    return Counter({k: sum(x[k] for x in each) / len(each) for k in set().union(*each)})


def struck(name, seeds):
    """strikes 的明细，一次训练一张。"""
    return [np.load(path(s, name, "strikes.npz"))["x"] for s in seeds]


def purpose(name, seeds, antes, kind="High Card"):
    """这几个底注里打这种小牌是为了什么，各占几成（"过关" 和 WHY）。每次训练一行。"""
    each = [pickle.loads(path(s, name, "small.pkl").read_bytes()) for s in seeds]
    return np.array([[sum(n[a, kind, w] for a in antes) / max(sum(n[a, kind] for a in antes), 1) for w in ("过关", *WHY)] for n in each])


def hazard(t):
    """24 个盲注：开打的局里输掉多少。"""
    k = (t["ante"] * 3 - 3 + t["slot"]).astype(int)
    games, lost = np.bincount(k, minlength=24), np.bincount(k, 1 - t["won"], minlength=24)
    return lost / np.maximum(games, 1)


def why(t):
    """输掉的盲注：(一手大牌都没打出、打出 1 手、2 手以上、再多一手大牌就够、总分占目标分的中位数、打到八成以上、手里还剩的钱的中位数)。"""
    gap = t["total"] / t["target"]
    enough = t["total"] + t["extra"] >= t["target"]
    return np.array([(t["big"] == 0).mean(), (t["big"] == 1).mean(), (t["big"] >= 2).mean(), enough.mean(), np.median(gap), (gap >= 0.8).mean(), np.median(t["cash"])])


POWER = {"不到 15%": (0, 0.15), "15% 到 25%": (0.15, 0.25), "25% 到 50%": (0.25, 0.5), "50% 到 100%": (0.5, 1), "100% 以上": (1, 1e9)}  # 开打时一手没有强化的大牌，占目标分的几成


def by_power(t):
    """Boss 战按“一手大牌占目标分的几成”分开：每一档的通过率。没有这种局面的是 nan。"""
    t = t[t["slot"] == 2]
    share = t["one"] / t["target"]
    return np.array([(lambda won: won.mean() if len(won) else np.nan)(t["won"][(share >= low) & (share < high)]) for low, high in POWER.values()])


def by_ante(ts, least=100):
    """几次训练合起来，每个底注的 Boss 战：{底注: (几场, 每档的通过率, 每档占几成, 实际通过率, 只看这个比例猜的通过率)}。
    猜的时候用别的底注里同一档的通过率，不用自己的，所以能看出“这个比例”解释得了多少。不到 least 场的格子是 nan。"""
    ts = [t[t["slot"] == 2] for t in ts]
    ante, won = (np.concatenate([t[k] for t in ts]) for k in ("ante", "won"))
    share = np.concatenate([t["one"] / t["target"] for t in ts])
    inside = np.array([(share >= low) & (share < high) for low, high in POWER.values()])
    out = {}
    for a in ANTES:
        here = ante == a
        if here.sum() < least: continue
        own = np.array([won[here & on].mean() if (here & on).sum() >= least else np.nan for on in inside])
        part = inside[:, here].mean(1)
        others = np.array([won[~here & on].mean() if (~here & on).any() else np.nan for on in inside])
        out[a] = (int(here.sum()), own, part, won[here].mean(), np.nansum(part * others) / part[~np.isnan(others)].sum())
    return out


def boost(t, ante, least=100):
    """打出过大牌的盲注里，这些大牌的平均得分是没有强化时的几倍（中位数）：强化、版本和蜡封合起来放大了多少。太少是 nan。"""
    t = t[(t["ante"] == ante) & (t["big"] > 0)]
    return np.median(t["extra"] / t["one"]) if len(t) >= least else np.nan


SUITED = {"不到 27%": (0, 0.27), "27% 到 30%": (0.27, 0.3), "30% 到 34%": (0.3, 0.34), "34% 以上": (0.34, 1.01)}  # 最多的花色占牌组多少


def by_suit(t, ante, main):
    """这个底注开打时主牌型是 main 的局，按花色集中的程度分开：过这个底注的比例。"""
    t = t[(t["ante"] == ante) & (t["slot"] == 0) & (t["main"] == HANDS.index(main))]
    return np.array([(t.end()[(t["suit"] >= low) & (t["suit"] < high)] >= 3 * ante).mean() for low, high in SUITED.values()])


ROUTES = {"主打顺子": ("Straight", 0), "主打同花": ("Flush", 0), "主打同花，花色集中": ("Flush", 0.34)}  # (主牌型, 最多的花色至少占牌组多少)
SEALED = {"没有蓝封": (0, 0), "1 张蓝封": (1, 1), "2 张以上蓝封": (2, 99)}


def routes(t, ante):
    """这个底注开打时，按蓝封有几张、主打什么牌型分开：蓝封档 × 打法 × (几局, 几局过了这个底注, 几局通关)。"""
    t = t[(t["ante"] == ante) & (t["slot"] == 0)]
    end = t.end()
    of = lambda on: (on.sum(), (end[on] >= 3 * ante).sum(), (end[on] == 24).sum())
    return np.array([[of((t["main"] == HANDS.index(h)) & (t["suit"] >= least) & (t["Blue"] >= low) & (t["Blue"] <= high)) for h, least in ROUTES.values()] for low, high in SEALED.values()])


FACTORS = {
    "最高的牌型等级，多 1 级": (("top",), 1), "钱，多 5 元": (("cash",), 5), "手里的塔罗牌，多 1 张": (("held",), 1),
    "玻璃牌，多 1 张": (("m_glass",), 1), "钢铁牌，多 1 张": (("m_steel",), 1), "别的强化，多 1 张": (("m_mult", "m_bonus", "m_lucky", "m_wild", "m_gold", "m_stone"), 1),
    "闪箔、镭射、多彩，多 1 张": (("foil", "holo", "polychrome"), 1), "蓝封，多 1 张": (("Blue",), 1), "红封、金封、紫封，多 1 张": (("Red", "Gold", "Purple"), 1),
    "最多的花色，多 5 个百分点": (("suit",), 0.05), "牌组，多 1 张": (("size",), 1),
}  # fmt: skip


def factors(t, ante, main=None):
    """这个底注开打时，别的条件都相同，每多一样，打过这个底注的机会多多少。逻辑回归的平均边际效应，一项一个数。main：只看主牌型是它的局。"""
    t = t[(t["ante"] == ante) & (t["slot"] == 0) & ((t["main"] == HANDS.index(main)) if main else True)]
    x = np.stack([sum(t[c] for c in cols) / unit for cols, unit in FACTORS.values()], 1).astype(float)
    mean, spread, y = x.mean(0), x.std(0) + 1e-9, (t.end() >= 3 * ante).astype(float)
    z = np.concatenate([np.ones((len(x), 1)), (x - mean) / spread], 1)
    beta = np.zeros(z.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-z @ beta))
        beta += np.linalg.solve(z.T @ (z * (p * (1 - p))[:, None]) + 1e-3 * np.eye(len(beta)), z.T @ (y - p) - 1e-3 * beta)
    return (p * (1 - p)).mean() * beta[1:] / spread


def show(names, seeds):
    pct = lambda x: f"{x:.1%}"
    span = lambda v: "{:.1%} [{:.1%}, {:.1%}]".format(*v)
    for name in names:
        ts = tables(name, seeds)
        print(f"\n## {name}\n")
        risk, last = np.array([hazard(t) for t in ts]), max(a for a in ANTES if min(((t["ante"] == a) & (t["slot"] == 2)).sum() for t in ts) > 30)
        print("\n".join(table(["开打的局里输掉的", "小盲", "大盲", "Boss"], [[f"第 {a} 底注", *(span(interval(risk[:, 3 * a - 3 + s])) for s in range(3))] for a in range(1, last + 1)])))
        rows = []
        for a in range(1, last + 1):
            v = np.array([why(t[(t["ante"] == a) & (t["won"] == 0)]) for t in ts]).mean(0)
            rows.append([f"第 {a} 底注", sum(int(((t["ante"] == a) & (t["won"] == 0)).sum()) for t in ts), *map(pct, v[:4]), f"{v[4]:.0%}", pct(v[5]), f"{v[6]:.0f}"])
        print()
        print("\n".join(table(["输掉的盲注", "几个", "一手大牌都没有", "1 手", "2 手以上", "再多一手就够", "总分占目标（中位数）", "打到八成以上", "剩的钱"], rows)))
        print()
        some = lambda v: "" if np.isnan(v) else pct(v)
        print("\n".join(table(["Boss 通过率，按一手没有强化的大牌占目标分的几成", *POWER, "合起来", "只看这个比例猜", "强化放大几倍"],
                              [["全部 Boss", *(span(interval(c)) for c in np.array([by_power(t) for t in ts]).T), "", "", ""]] + [[f"第 {a} 底注", *map(some, own), pct(real), pct(guess), f"{np.mean([boost(t, a) for t in ts]):.2f}"] for a, (_, own, _, real, guess) in by_ante(ts).items()])))  # fmt: skip
        print()
        print("\n".join(table(["过第 5 底注，按最多的花色占牌组多少", *SUITED], [[what, *map(some, np.mean([by_suit(t, 5, h) for t in ts], 0))] for h, what in (("Flush", "主打同花"), ("Straight", "主打顺子"))])))
        print()
        if name == FULL:
            each = [habits(x, GAMES) for x in struck(name, seeds)]
            print("\n".join(table(["还有蓝封可找时，手里有了必过的牌以后", *map(str, seeds)], [[k, *(f"{h[k]:.3f}" for h in each)] for k in each[0]])))
            print()
        found = {a: np.array([factors(t, a) for t in ts]) for a in (3, 5, 7) if a <= last}
        print("\n".join(table(["别的都一样，过这个底注的机会多几个百分点", *(f"第 {a} 底注" for a in found)], [[f, *("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in interval(x[:, i]))) for x in found.values())] for i, f in enumerate(FACTORS)])))


def main():
    todo, chosen = cases(), [int(s) for s in sys.argv[1:]]
    for seed in chosen:
        for name in (FULL, START):
            collect(seed, name, todo[seed][name][0])
            print(f"训练 {seed} {name}：存好 {path(seed, name, 'fights.npz').name}", flush=True)
    seeds = [s for s in todo if all(path(s, n, "fights.npz").exists() for n in (FULL, START))]
    if len(seeds) > 1:
        show((START, FULL), seeds)


if __name__ == "__main__":
    main()
