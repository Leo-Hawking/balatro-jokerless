"""塔罗牌的细账，全部从动作记录逐步重放得到：每种牌见到几次、买下几成、留到哪个盲注才用、用在什么牌上、涨了多少分。

    python -m training.studies.tarot_study T-J31-s41-final   # 打 4,096 个新局再逐步重放，约 1 分钟
"""

import argparse
from collections import Counter

import numpy as np
import torch
from balatro_rl import Env

from ..encoding import TAROTS, encode, features
from ..replay import SLOT, TAROT_NAME, play, policy, store
from ..runner import entry_name
from ..shopnet import ARCANA
from ..splits import DEV
from ..tarot import AIMED, EFFECT
from ..text import table

NAME = {t: TAROT_NAME[t] for t in TAROTS}
SHORT = {t: name.split("（")[0] for t, name in NAME.items()}


def ledger(roots, logs):
    """返回 (Counter, 每次在战斗中用掉的记录，见 digest)。Counter 的键是（名目, 塔罗牌, …）。

    “见到”按摆出来一次算一次（进店、刷新后各算一次），“买得起”还要求钱够、要留着的话有空位。
    """
    n, uses = Counter(), []
    for root, log in zip(roots, logs):
        env, looked, rerolls, since = Env(root), None, 0, {}
        for t, action in enumerate(log):
            obs, kind = env.observe(), action[0]
            place, held = entry_name(obs), [k for k, _ in obs["consumables"]]
            room = len(held) < obs["consumable_slots"]
            if obs["phase"] == "shop":
                if looked != rerolls:
                    for key, cost in obs["shop"]:
                        if key in NAME:
                            n["seen", key] += 1
                            n["offer", key] += cost <= obs["dollars"] and (room or key not in AIMED)
                    for pack, cost in obs["shop_packs"] if rerolls == 0 else ():
                        if pack in ARCANA:
                            n["seen", "pack"] += 1
                            n["offer", "pack"] += cost <= obs["dollars"]
                    looked = rerolls
                if kind == "leave_shop":
                    looked, rerolls = None, 0
                    n["leave", place] += 1
                    n["carry", place] += len(held)
                elif kind == "reroll":
                    rerolls += 1
                elif kind == "open_pack" and obs["shop_packs"][action[1]][0] in ARCANA:
                    n["bought", "pack"] += 1
                    n["spent"] += obs["shop_packs"][action[1]][1]
                elif kind in ("buy_card", "buy_and_use") and obs["shop"][action[1]][0] in NAME:
                    n["bought", obs["shop"][action[1]][0]] += 1
                    n["at once", obs["shop"][action[1]][0]] += kind == "buy_and_use"
                    n["spent"] += obs["shop"][action[1]][1]
            elif obs["phase"] == "tarot_pack" and kind in ("pick", "skip_pack"):
                for key in obs["pack"]:
                    n["pack seen", key] += 1
                n["pack turns"] += 1
                if kind == "pick":
                    n["pack pick", obs["pack"][action[1]]] += 1
                else:
                    n["pack skip"] += 1
            if kind == "sell":
                n["sold", held[action[1]]] += 1
            if kind == "use" and held[action[1]] in NAME:
                key = held[action[1]]
                n["used", key, place if obs["phase"] == "hand" else "shop"] += 1
                if obs["phase"] == "hand":
                    uses.append({"root": root, "key": key, "place": place, "boss": obs["blinds"][2], "got": since.get(key, place), "before": obs, "aim": action[2], "next": log[t + 1] if t + 1 < len(log) else None})
            env.step(action)
            now = env.observe()
            if kind == "use" and obs["phase"] == "hand" and held[action[1]] in NAME:
                uses[-1]["after"] = now
            rest = Counter(held)
            if kind in ("use", "sell"):
                rest[held[action[1]]] -= 1
            for key, k in (Counter(key for key, _ in now["consumables"]) - rest).items():  # 手里已有一张时，愚者还能再复制出一张
                if key in NAME:
                    n["got", key] += k
                    since[key] = place
        end = env.observe()
        left = [key for key, _ in end["consumables"] if key in NAME]
        for key in left:
            n["idle", key] += 1
        n["games"] += 1
        if end["phase"] == "lost":
            n["lost", end["ante"]] += 1
            n["lost with", end["ante"]] += any(key in AIMED for key in left)  # 输了，手里还有能改牌的塔罗牌
    return n, digest(uses)


def showdowns(roots, logs):
    """第二底注的每场 Boss 战一条记录：进场时有什么，用掉了什么，打出过哪些牌型，赢没赢。没走到这一战的局跳过。"""
    out = []
    for root, log in zip(roots, logs):
        env, fight = Env(root), None
        for action in log:
            obs = env.observe()
            if action[0] == "play_blind" and entry_name(obs) == "Boss2":
                held = sorted(k for k, _ in obs["consumables"] if k in AIMED)
                fight = {"root": root, "boss": obs["blinds"][2], "held": held, "levels": {h: obs["levels"][h] for h in ("Flush", "Straight")}, "used": [], "hands": [], "won": False}
            events = env.step(action)[2]
            if fight is None or obs["phase"] != "hand":
                continue
            fight["target"] = obs["target"]
            fight["hands"] += [(e[1], e[4]) for e in events if e[0] == "hand_scored"]
            fight["used"] += [obs["consumables"][action[1]][0]] if action[0] == "use" else []
            fight["won"] |= any(e[0] == "blind_defeated" for e in events)
        if fight:
            out.append(fight)
    return out


@torch.no_grad()
def digest(uses, size=1024):
    """每次用牌只留下统计要用的：处境、选中的牌、之后做了什么、一手牌一次最多能打的期望得分在用掉前后各是多少。"""
    best = lambda key: [x for i in range(0, len(uses), size) for x in features(encode([u[key] for u in uses[i : i + size]])).score.amax(1).tolist()]
    out = []
    for u, before, after in zip(uses, best("before"), best("after")):
        o, aim, then = u["before"], u["aim"], u["next"]
        spots = list(aim) if isinstance(aim, tuple) else [i for i in range(len(o["hand"])) if aim >> i & 1]  # 死神是（被改的, 照抄的）
        out.append({
            "key": u["key"], "place": u["place"], "boss": u["boss"], "got": u["got"], "hands": o["hands_left"], "discards": o["discards_left"], "gap": o["target"] - o["chips"],
            "cards": [o["hand"][i][:3] for i in spots], "then": then[0], "played": np.mean([then[1] >> i & 1 for i in spots]) if then[0] == "play" else None, "before": before, "after": after,
        })  # fmt: skip
    return out


def buying(n):
    """每种塔罗牌的去向：每一张要么在战斗中用掉，要么在商店用掉（买下就用、包里拿的当场用），要么卖掉，要么到最后也没用上。"""
    rate, some = (lambda a, b: f"{a / b:.0%}（{b:,}）" if b else ""), lambda x: f"{x:,}" if x else ""
    total = lambda key: n["bought", key] + n["pack pick", key]
    rows = []
    for t in sorted(NAME, key=lambda t: -total(t)):
        if not n["seen", t] + n["pack seen", t]:
            continue
        fight = sum(v for k, v in n.items() if k[:2] == ("used", t) and k[2] != "shop")
        rows.append([NAME[t], rate(n["bought", t], n["offer", t]), rate(n["pack pick", t], n["pack seen", t]), some(fight), f"{n['used', t, 'Boss2'] / fight:.0%}" if fight else "",
                     some(n["used", t, "shop"] + n["at once", t] + n["pack pick", t]), some(n["sold", t]), some(n["idle", t])])  # fmt: skip
    rows.append(["**塔罗包**", rate(n["bought", "pack"], n["offer", "pack"]), f"开包后不要：{n['pack skip'] / max(n['pack turns'], 1):.0%}", "", "", "", "", ""])
    return table(["塔罗牌", "买得起时买下（次数）", "包里见到时拿下（次数）", "战斗中用掉", "其中在二底 Boss", "在商店用掉", "卖掉", "到结束也没用"], rows)


def timing(n, uses):
    """在哪个盲注用掉、那时的处境、分数涨多少。"""
    rows = []
    for p in SLOT:
        some = [u for u in uses if u["place"] == p]
        if not some:
            continue
        get = lambda k: np.array([u[k] for u in some])
        rows.append([
            SLOT[p], f"{len(some) / n['games']:.2f}", f"{len(some) / len(uses):.0%}", f"{n['carry', p] / max(n['leave', p], 1):.2f}", f"{get('hands').mean():.1f} / {get('discards').mean():.1f}",
            f"{(get('then') == 'play').mean():.0%} / {(get('then') == 'discard').mean():.0%}", f"{np.median(get('before')):.0f} → {np.median(get('after')):.0f}",
            f"{(get('before') >= get('gap')).mean():.0%} → {(get('after') >= get('gap')).mean():.0%}",
        ])  # fmt: skip
    return table(["盲注", "每局用几张", "占全部", "带进来几张", "剩余出牌 / 弃牌", "接着出牌 / 弃牌", "一手最高分", "一手就能过关"], rows)


def targets(uses):
    """每种牌用在什么牌上，涨了多少分。"""
    rows = []
    for t in AIMED:
        some = [u for u in uses if u["key"] == t]
        if len(some) < 20:
            continue
        hit = [u["cards"][:1] if t == "c_death" else u["cards"] for u in some]
        played = [u["played"] for u in some if u["played"] is not None]
        rows.append([
            SHORT[t], f"{len(some):,}", f"{np.mean([len(h) for h in hit]):.1f}", f"{np.mean([c[1] for h in hit for c in h]):.1f}",
            f"{np.mean(played):.0%}" if played and EFFECT[t][0] not in ("destroy", "death") else "", f"{np.median([u['before'] for u in some]):.0f} → {np.median([u['after'] for u in some]):.0f}",
        ])  # fmt: skip
    return table(["塔罗牌", "次数", "平均改几张", "被改的牌平均点数（A=14）", "改完马上出掉", "一手最高分"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=len(DEV))
    args = parser.parse_args()
    roots = DEV[: args.games]
    logs, stage = play(roots, policy(args.run), None, "ante2", shop=store(args.run))
    n, uses = ledger(roots, logs)
    print(f"{args.run}：{len(roots):,} 局，过第一底注 {np.mean(stage >= 3):.1%}，过第二底注 {np.mean(stage == 6):.1%}，每局花在塔罗牌上 {n['spent'] / len(roots):.1f} 元\n")
    print("\n".join(["### 每种塔罗牌的去向", "", *buying(n)]))
    print("".join(f"输在第{'一二'[a - 1]}底注的 {n['lost', a]} 局里，{n['lost with', a] / n['lost', a]:.0%} 手里还有能改牌的塔罗牌没用。\n" for a in (1, 2) if n["lost", a]))
    if uses:
        print("\n".join(["### 在哪个盲注用掉", "", *timing(n, uses), "### 用在什么牌上", "", *targets(uses)]))


if __name__ == "__main__":
    main()
