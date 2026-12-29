"""挑六局有代表性的普通开局，做成能播放的网页，看策略是怎么打的。

    python -m training.studies.watch T8-T882-s92-deck            # 约 4 分钟，写出报告文件夹里的“六局回放”，用浏览器打开

分层抽样：先打 4,096 个训练时没见过的开局，按输在第几底注分成五层，通关的单独一层，每层随机抽一局。抽签用固定的种子，抽到哪局算哪局。
抽中的局从开局种子一步步重放。每一步都让两个网络重新看一遍当时的局面，记下它在几种选择之间怎么取舍、估计自己能过几个底注。
重算出来的首选必须和当时打的一样，不一样就报错，所以网页上看到的就是它真正的打法。
"""

import argparse
import json
import re
from collections import Counter

import numpy as np
import torch
from balatro_rl import HANDS, Env

from .. import ROOT
from ..ante_two import DATA
from ..crew import tour
from ..encoding import NUMS, PICKS, WIDE, T, encode, preview, rules, width
from ..evaluate import aimed
from ..replay import _ZH, GHOST_NAME, HAND, SLOT, TAROT_NAME, TRIM, boss_name, goods, network, store
from ..reporting import reports
from ..runner import PLANET_HAND
from ..shopnet import visit
from ..splits import DEV
from ..tarot import AIMS, decide, options, pack, rows
from ..text import card
from .probe import VOUCHERS
from .study import BOSS

LAYERS = [("输在第 1、2 底注", 0, 5), ("输在第 3 底注", 6, 8), ("输在第 4 底注", 9, 11), ("输在第 5 底注", 12, 14), ("输在第 6 到 8 底注", 15, 23), ("通关", 24, 24)]  # (名字, 打过几个盲注，从几到几)
COUNTED = {"出牌": ("play",), "弃牌": ("discard",), "开卡包": ("open_pack",), "买单张": ("buy_and_use", "buy_card"), "刷新货架": ("reroll",)}
_NAME = dict(re.findall(r'\b([cpv]_\w+)=\{\s*name="([^"]+)"', _ZH.read_text("utf-8"))) if _ZH.exists() else {}
_TICKET = {start["vouchers"][0]: name.removeprefix("优惠券：") for name, start in VOUCHERS.items() if start}
KIND = {"celestial": "天体包", "arcana": "塔罗包", "standard": "标准包", "spectral": "幻灵包", "buffoon": "小丑包"}


def item(key):
    """一样东西：[类别, 名字, 说明]。"""
    if key in PLANET_HAND:
        return ["planet", _NAME.get(key, key), f"{HAND[PLANET_HAND[key]]}升 1 级"]
    if key in TAROT_NAME | GHOST_NAME:
        name, _, what = (TAROT_NAME | GHOST_NAME)[key].partition("（")
        return ["tarot" if key in TAROT_NAME else "ghost", name, what.rstrip("）")]
    if key.startswith("p_"):
        _, kind, size, *_ = key.split("_")
        return [kind, {"normal": "", "jumbo": "巨型", "mega": "超级"}[size] + KIND[kind], {"normal": "", "jumbo": "多两张可挑", "mega": "多两张可挑，能拿 2 张"}[size]]
    if key.startswith("v_"):
        return ["ticket", _NAME.get(key, key), _TICKET.get(key, "")]
    return ["ghost", _NAME.get(key, key), {"c_black_hole": "所有牌型升 1 级"}.get(key, "在这个挑战里没有用")]


def where(ante, blind):
    return f"第 {ante} 底注{' ' * (blind == 'Boss')}{SLOT[blind]}"


def draw(stage, seed=0):
    """每层随机抽一局。返回 [(层名, 这一层的全部局号, 抽中的局号)]。"""
    rng, out = np.random.default_rng(seed), []
    for name, low, high in LAYERS:
        there = np.flatnonzero((stage >= low) & (stage <= high))
        if len(there):
            out.append((name, there, int(rng.choice(there))))
    return out


class Book:
    """网页里用到的牌和物品各存一份，每一步只记编号。"""

    def __init__(self):
        self.cards, self.items = {}, {}

    def card(self, c):
        """牌的编号，暗牌是 -1。"""
        return -1 if c is None else self.cards.setdefault(c, len(self.cards))

    def item(self, key):
        self.items.setdefault(key, item(key))
        return key

    def thing(self, x):
        """卡包里的一样东西：游戏牌是编号，其他是名字。"""
        return self.item(x) if isinstance(x, str) else self.card(x)


picked = lambda mask: [i for i in range(WIDE) if mask >> i & 1]
places = lambda aim: [] if aim is None else picked(aim) if isinstance(aim, int) else [int(i) for i in aim]  # 死神是 [改哪张, 照哪张抄]


@torch.no_grad()
def fight(net, obs, draws=True):
    """出牌网络在这些局面上怎么想：每个局面一份 {kinds, top, see}，和它会做的动作。"""
    raw = encode(obs)
    x = pack(raw)
    out = decide(x, net)
    kind, sub = out.greedy()
    aim = aimed(net, raw, kind, sub).tolist()
    top, inner, seen, held = out.top().exp().tolist(), out.sub.exp(), preview(raw.cards[:, : width(raw.cards)], raw.nums[:, NUMS.index("n_hand")], rules(raw)), options(raw)
    want = {}  # 每种用得上的塔罗牌会用在哪，不管最后用不用
    for k in range(held.shape[1]):
        if len(on := x.can_use[:, k].nonzero()[:, 0]):
            found = aimed(net, rows(raw, on), torch.full_like(on, 2 + k), torch.zeros_like(on)).tolist()
            want.update({(i, k): a for i, a in zip(on.tolist(), found)})
    views = []
    for i, o in enumerate(obs):
        best = int(kind[i])
        rest = []
        for k in (0, 1):
            if top[i][k] < 0.005 and k != best:
                continue
            order = inner[i, k].topk(3).indices.tolist()
            if k == best:  # 有并列第一时，把它真正选的那种排在前面
                order = [int(sub[i]), *(s for s in order if s != int(sub[i]))][:3]
            for n, (p, s) in enumerate(zip(inner[i, k, order].tolist(), order)):
                if n == 0 or p >= 0.01 and n < 2 + (k == best):
                    way = {"k": k, "p": round(p, 3), "sel": picked(PICKS[s])}
                    if k == 0:
                        way |= {"hand": HAND[HANDS[int(seen.kind[i, s])]], "pts": round(float(seen.mean[i, s]))}
                    rest.append(way)
        for k in range(held.shape[1]):
            if (i, k) in want and (top[i][2 + k] >= 0.005 or best == 2 + k):
                rest.append({"k": 2 + k, "p": 1.0, "item": list(T)[int(held[i, k])], "aim": places(AIMS[want[i, k]])})
        did = ("discard" if best else "play", PICKS[int(sub[i])]) if best < 2 else ("use", list(T)[int(held[i, best - 2])], AIMS[aim[i]])
        views.append(({"kinds": [round(p, 3) for p in top[i]], "ways": rest, "see": [round(p, 3) for p in out.view.chance[i].tolist()]}, did))
    return views


@torch.no_grad()
def trade(play, shop, obs, env, level):
    """商店网络在这个局面上怎么想，和它会做的动作。"""
    (slots,), x = visit(play, [obs], [env], level)
    out = shop(x)
    chance = out.logp[0].exp().tolist()
    order = sorted((i for i, a in enumerate(slots) if a is not None), key=lambda i: -chance[i])
    ways = [{"act": list(slots[i][:2]), "p": round(chance[i], 3)} for i in order[:6] if chance[i] >= 0.002]
    return {"ways": ways, "see": [round(p, 3) for p in out.view.chance[0].tolist()]}, slots[int(out.logp[0].argmax())]


STUFF = {"m_glass": "玻璃", "m_steel": "钢铁", "m_mult": "加倍率", "m_bonus": "加筹码", "m_lucky": "幸运", "m_wild": "万能", "m_gold": "黄金", "m_stone": "石头"}


def face(c):
    """一张牌写全，不管它现在有没有失效：9♥ 玻璃 红封。"""
    return " ".join([card((*c[:6], False)), *(names[x] for names, x in zip((STUFF, TRIM, TRIM), c[2:5]) if x)])


def notes(events):
    """这一步顺带发生了什么。"""
    out, money = [], 0
    for kind, *x in events:
        if kind == "level_changed":
            out.append(f"{HAND[x[0]]}升到 {x[1]} 级")
        elif kind == "card_destroyed":
            out.append(f"{face(x[0])} 没了")
        elif kind == "consumable_created":
            out.append(f"得到{item(x[0])[1]}")
        elif kind == "card_added":
            out.append(f"牌组加入 {face(x[0])}")
        elif kind == "hook_discarded":
            out.append(f"随机弃掉 {x[0]} 张")
        elif kind == "dollars_changed":
            money += x[0]
    return out + [f"{money:+} 元".replace("-", "−")] * (money != 0)


def trace(play, shop, level, env, log, book):
    """env 从开局照 log 走到底，每个动作一条记录。返回 (每一步, 分成哪几段)，段是一场战斗或者一家店。"""
    steps, scenes, waiting = [], [], []

    def note_scene(name, **more):
        scenes.append({"name": name, "at": len(steps), **more})

    for action in log:
        obs, kind = env.observe(), action[0]
        zone = lambda name: [book.card(c) for c in obs[name]]
        step = {
            "k": kind, "ante": obs["ante"], "m": obs["dollars"], "c": obs["chips"], "t": obs["target"], "h": obs["hands_left"], "d": obs["discards_left"],
            "hand": zone("hand"), "un": zone("unseen") + [-1] * (obs["deck_count"] - len(obs["unseen"])), "go": zone("discard"),
            "held": [[book.item(k), cost] for k, cost in obs["consumables"]], "lv": list(obs["levels"].values()),
        }  # fmt: skip
        if obs["phase"] in ("shop", "planet_pack", "tarot_pack", "spectral_pack", "standard_pack"):
            if not scenes or scenes[-1]["kind"] != "shop":
                note_scene("商店，接下来打" + where(obs["ante"], obs["next_blind"]), kind="shop", ante=obs["ante"])
            step |= {"shop": [[book.item(k), cost] for k, cost in obs["shop"]], "packs": [[book.item(k), cost] for k, cost in obs["shop_packs"]], "tickets": [[book.item(k), cost] for k, cost in obs["shop_vouchers"]], "roll": obs["reroll_cost"]}
            if obs["phase"] != "shop":
                step |= {"pack": [book.thing(x) for x in obs["pack"]], "left": obs["pack_choices"]}
        auto = kind == "play_blind" or kind == "use" and obs["consumables"][action[1]][0] in PLANET_HAND
        if kind == "play_blind":
            boss = obs["blinds"][2] if obs["next_blind"] == "Boss" else None
            note_scene(where(obs["ante"], obs["next_blind"]), kind="fight", ante=obs["ante"], boss=[boss_name(boss), BOSS[boss]] if boss else None)
        elif auto:
            step["auto"] = "星球牌拿到就用，这是写死的规则"
        elif obs["phase"] == "hand":
            waiting.append((len(steps), obs, action if kind != "use" else ("use", obs["consumables"][action[1]][0], action[2])))
        else:
            step["mind"], did = trade(play, shop, obs, env, level)
            assert did == action, f"第 {len(steps)} 步：重算出来是 {did}，当时做的是 {action}"
        if kind in ("play", "discard"):
            step["sel"] = picked(action[1])
        elif kind in ("use", "pick"):
            step["aim"] = places(action[2])
        step["do"] = list(action[1:2])
        events = env.step(action)[2]
        for e in events:
            if e[0] == "blind_started":
                scenes[-1]["target"] = e[2]
            elif e[0] == "hand_scored":
                step["score"] = [HAND[e[1]], e[2], e[3], e[4]]
            elif e[0] in ("blind_defeated", "won", "lost"):
                scenes[-1]["won"] = step["won"] = e[0] != "lost"
        step["note"] = notes(events)
        steps.append(step)
    for i in range(0, len(waiting), 256):
        some = waiting[i : i + 256]
        for (at, _, action), (view, did) in zip(some, fight(play, [o for _, o, _ in some])):
            assert did == action, f"第 {at} 步：重算出来是 {did}，当时做的是 {action}"
            steps[at]["mind"] = view
    return steps, scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=len(DEV), help="从几局里分层抽样")
    parser.add_argument("--seed", type=int, default=0, help="抽签的种子，换一个就换六局")
    parser.add_argument("--out", help="写到 data/training/ 下面的哪个文件，不写就换掉报告文件夹里的“六局回放”")
    args = parser.parse_args()
    play, shop, level, roots = network(args.run), store(args.run, raw=True), goods(args.run), DEV[: args.games]
    logs, stage = tour(play, shop, level, roots)
    book, games, done = Book(), [], [Counter(a[0] for a in log) for log in logs]
    for name, there, i in draw(stage, args.seed):
        steps, scenes = trace(play, shop, level, Env(roots[i]), logs[i], book)
        usual = {k: [sum(done[i][a] for a in acts), round(float(np.mean([sum(done[j][a] for a in acts) for j in there])), 1)] for k, acts in COUNTED.items()}
        games.append({"layer": name, "share": round(len(there) / len(roots), 4), "of": len(there), "root": roots[i], "stage": int(stage[i]), "usual": usual, "steps": steps, "scenes": scenes})
        print(f"{name}：占 {len(there) / len(roots):.1%}（{len(there):,} 局），抽到开局种子 {roots[i]}，打过 {stage[i]} 个盲注，{len(steps)} 步", flush=True)
    mean = float((stage // 3).mean())
    data = {"run": args.run, "total": len(roots), "mean": round(mean, 2), "won": round(float((stage == 24).mean()), 4), "cards": [list(c) for c in book.cards], "items": book.items, "hands": list(HAND[h] for h in HANDS), "games": games}
    text = (ROOT / "training/studies/watch.html").read_text().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    if args.out:
        (DATA / args.out).write_text(text)
    print(f"写好 {DATA / args.out if args.out else reports.save('watch', text)}（{len(text) / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()
