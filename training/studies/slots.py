"""消耗牌的槽位是怎么管的，几个版本放在一起比。不训练。

    python -m training.studies.slots held r1-new r2 one-copy one-mean           # 重放考过的 8,192 局，跟踪每一张进过槽的牌：在哪用掉、在哪卖掉、隔了几个盲注。只用处理器，每个版本约 15 秒
    python -m training.studies.slots same T8-r1-mean-new T8-one-mean            # 同一批局面（第一版打出来的），让几个网络各说一遍：手里这张塔罗牌现在用不用
    python -m training.studies.slots price T8-r1-mean-new T8-one-mean           # 同一张留着的塔罗牌，过关那一手时觉得值多少，紧接着进店又觉得值多少
    python -m training.studies.slots agree 起点 平均以后 三次训练的运行名…        # 三次独立训练，学到的一不一样

held 写考试的名目，其余写运行名。问网络的几项前面加 TORCH_COMPILE_DISABLE=1 更快：只有几千个局面，编译比算还久。结果存在 data/training/slots/，考试重考过会重数。
"""

import gzip
import json
import multiprocessing
import pickle
import sys
import time

import numpy as np
import torch
from balatro_rl import Env

from .. import onenet, rounds, text
from ..ante_two import DATA
from ..encoding import DEVICE, HOLD, N_HOLD, N_SUB, SLOT_F, T, encode, upload
from ..onenet import OneNet, Stop, digits, shop_facts
from ..runner import HANDY, PLANET_HAND
from ..schools import pair
from ..shopnet import PENDING, Visit, choices, tally
from ..tarot import AIMED, FREE, decide, pack

OUT, BASE, TEACHER = DATA / "slots", "r1-new", "T8-r1-mean-new"  # 第一版：BASE 是它的考试，局面都从那里来；TEACHER 是它的运行名
STRONG = {"c_death", "c_justice", "c_chariot", "c_strength", "c_hanged_man"}  # 死神、正义、战车、力量、倒吊人
SPARE = 2  # 过关时还剩这么多次出牌，就算没有压力


def logs_of(name, n=None):
    return pickle.loads(gzip.decompress(rounds.path(name, tail="-logs.pkl.gz").read_bytes()))[:n]


def spread(job, items, workers=10):
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return pool.map(job, items, 32)


# ---------------------------------------------------------------- held：每一张进过槽的牌的去向


def follow(job):
    """一局 → (每一张进过槽的牌, 每个打过的盲注)。

    牌：k 是哪张，end 是 use、sell 或 left（剩到最后），at 是那时在什么阶段，slot 是哪个盲注，blinds 是在手里过了几个盲注，spare 是用掉它的那个盲注过关时还剩几次出牌（没过关就没有）。
    盲注：(底注, 哪个盲注, 过关时剩几次出牌, 手里几张要选目标的塔罗牌, 几张星球牌, 一共几张, 几个槽)。"""
    root, log = job
    env, done, wins, used, blind = Env(int(root)), [], [], [], 0
    held = [{"k": k, "since": 0} for k, _ in env.observe()["consumables"]]
    for a in log:
        o = env.observe()
        names, gone = [k for k, _ in o["consumables"]], None
        if a[0] in ("use", "sell"):
            gone = held.pop(a[1])
            gone |= {"end": a[0], "at": o["phase"], "slot": o["next_blind"], "blinds": blind - gone["since"]}
            done.append(gone)
            if a[0] == "use" and o["phase"] == "hand":
                used.append(gone)
        beat = any(e[0] == "blind_defeated" for e in env.step(a)[2])
        now = [k for k, _ in env.observe()["consumables"]]
        assert [h["k"] for h in held] == now[: len(held)], "槽位的次序对不上"
        held += [{"k": k, "since": blind + (beat or a[0] == "skip_blind")} for k in now[len(held) :]]  # 过关那一手带来的（蓝封给的星球）算下一段的
        if beat:
            wins.append((o["ante"], o["next_blind"], o["hands_left"] - 1, sum(k in AIMED for k in names), sum(k in PLANET_HAND for k in names), len(names), o["consumable_slots"]))
            for u in used:
                u["spare"] = o["hands_left"] - 1
        if beat or a[0] == "skip_blind":
            used, blind = [], blind + 1
    return done + [h | {"end": "left", "at": "", "slot": "", "blinds": blind - h["since"]} for h in held], wins


ROWS = {  # 名字 → 怎么写。先是一局几张，再是占几成
    "要选目标的塔罗牌进过槽": "{:.2f} 张", "小盲、大盲里用掉": "{:.1f}%", "Boss 盲注里用掉": "{:.1f}%", "拆包时用掉": "{:.1f}%", "商店里卖掉": "{:.1f}%", "盲注里卖掉": "{:.1f}%", "剩到最后": "{:.1f}%",
    "在手里过了几个盲注": "{:.2f}", "没有压力也用掉": "{:.2f} 张", "强牌进过槽": "{:.2f} 张", "强牌，小盲、大盲里用掉": "{:.1f}%", "强牌，Boss 盲注里用掉": "{:.1f}%", "强牌，拆包时用掉": "{:.1f}%", "强牌，没有压力也用掉": "{:.2f} 张",
    "带着塔罗牌进 Boss": "{:.1f}%", "过关时槽满着": "{:.1f}%", "愚者、女祭司、皇帝、隐者在盲注里用": "{:.3f} 张", "盲注里卖牌": "{:.3f} 张", "星球牌进过槽": "{:.2f} 张", "星球牌隔了盲注才用": "{:.1f}%", "星球牌卖掉": "{:.1f}%",
}  # fmt: skip


def held(name):
    """一个版本的 ROWS。"""
    f = OUT / f"held-{name}.json"
    if f.exists() and f.stat().st_mtime > rounds.path(name).stat().st_mtime:
        return json.loads(f.read_text())
    begun, logs = time.time(), logs_of(name)
    got = spread(follow, list(zip(np.load(rounds.path(name))["root"], logs)))
    cards, wins, n = [c for x in got for c in x[0]], [w for x in got for w in x[1]], len(logs)
    aim, stars = [c for c in cards if c["k"] in AIMED], [c for c in cards if c["k"] in PLANET_HAND]
    strong = [c for c in aim if c["k"] in STRONG]
    share = lambda some, test: 100 * sum(map(test, some)) / max(len(some), 1)
    use = lambda *slots: lambda c: c["end"] == "use" and c["at"] == "hand" and c["slot"] in slots
    unpack = lambda c: c["end"] == "use" and "pack" in c["at"]
    idle = lambda c: use("Small", "Big")(c) and c.get("spare", 0) >= SPARE
    sold = lambda c: c["end"] == "sell" and c["at"] == "hand"
    out = {
        "要选目标的塔罗牌进过槽": len(aim) / n, "小盲、大盲里用掉": share(aim, use("Small", "Big")), "Boss 盲注里用掉": share(aim, use("Boss")), "拆包时用掉": share(aim, unpack),
        "商店里卖掉": share(aim, lambda c: c["end"] == "sell" and c["at"] != "hand"), "盲注里卖掉": share(aim, sold), "剩到最后": share(aim, lambda c: c["end"] == "left"),
        "在手里过了几个盲注": float(np.mean([c["blinds"] for c in aim])), "没有压力也用掉": sum(map(idle, aim)) / n,
        "强牌进过槽": len(strong) / n, "强牌，小盲、大盲里用掉": share(strong, use("Small", "Big")), "强牌，Boss 盲注里用掉": share(strong, use("Boss")), "强牌，拆包时用掉": share(strong, unpack), "强牌，没有压力也用掉": sum(map(idle, strong)) / n,
        "带着塔罗牌进 Boss": share([w for w in wins if w[1] == "Big"], lambda w: w[3] > 0), "过关时槽满着": share(wins, lambda w: w[5] >= w[6]),
        "愚者、女祭司、皇帝、隐者在盲注里用": sum(c["k"] in FREE and use("Small", "Big", "Boss")(c) for c in cards) / n, "盲注里卖牌": sum(map(sold, cards)) / n,
        "星球牌进过槽": len(stars) / n, "星球牌隔了盲注才用": share(stars, lambda c: c["end"] == "use" and c["blinds"] > 0), "星球牌卖掉": share(stars, lambda c: c["end"] == "sell"),
    }  # fmt: skip
    keep(f, out)
    print(f"{name}：{n:,} 局，{time.time() - begun:.0f} 秒", flush=True)
    return out


def keep(f, x):
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(x, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- same：同一批局面，用还是不用

KINDS = {"小盲、大盲，不用也过得去": f"第一版用掉了一张，过关时还剩 {SPARE} 次以上出牌", "小盲、大盲，差点没过": "第一版用掉了一张，过关时只剩 0 到 1 次出牌", "Boss 盲注": "第一版用掉了一张", "当时留着没用": "手里有能用的，第一版没有用"}


def moments(job):
    """一局 → [(哪一类, 局面, 哪张牌)]，类别见 KINDS。没过关的那个盲注里用掉的不算。"""
    g, root, log = job
    env, used, out, rng = Env(int(root)), [], [], np.random.default_rng(g)
    calm, tight, boss, still = KINDS
    for a in log:
        o = env.observe()
        names = [k for k, _ in o["consumables"]]
        if o["phase"] == "hand" and any(k in AIMED for k in names):
            if a[0] == "use" and names[a[1]] in AIMED:
                used.append((o, names[a[1]]))
            elif rng.random() < 0.05:
                out.append((still, o, next(k for k in names if k in AIMED)))
        if any(e[0] == "blind_defeated" for e in env.step(a)[2]):
            out += [(boss if o["next_blind"] == "Boss" else calm if o["hands_left"] - 1 >= SPARE else tight, u, k) for u, k in used]
            used = []
    return out


def shown(net, obs, size=512):
    """一批盲注局面写成这个网络看得懂的输入，几批。"""
    return [upload(*digits(obs[i : i + size])) if isinstance(net, OneNet) else encode(obs[i : i + size]) for i in range(0, len(obs), size)]


def uses(net, x, p):
    """盲注里每件事的机会 p → 每个槽位里要选目标的塔罗牌，现在就用掉的机会。"""
    if not isinstance(net, OneNet):
        return p[:, 2 * N_SUB : 2 * N_SUB + 2]
    return p[:, 2 * N_SUB : 2 * N_SUB + N_HOLD] * onenet._IS_AIMED[x.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F))[..., 0].long()]


@torch.no_grad()
def lean(net, raws):
    """每个局面：用掉一张要选目标的塔罗牌一共有多大机会；最想做的是不是它（出牌、弃牌的各种选法合起来各算一件事）。"""
    chance, first = [], []
    for raw in raws:
        x = pack(raw)
        p = decide(x, net).joint().exp()
        use = uses(net, x, p)
        hands = p[:, : 2 * N_SUB].unflatten(1, (2, N_SUB)).sum(-1)
        chance.append(use.sum(1).float().cpu())
        first.append((torch.cat([hands, use], 1).argmax(1) >= 2).cpu())
    return torch.cat(chance).numpy(), torch.cat(first).numpy()


def same(runs, n=4000):
    """每个网络存一份 same-运行名.npz：第几类局面、是不是强牌、用掉的机会、最想做的是不是用掉。几份的局面一一对应，可以成对相减。"""
    begun, logs, roots = time.time(), logs_of(BASE, 2 * n), rounds.openings()
    got, rng = [x for out in spread(moments, [(g, roots[g], x) for g, x in enumerate(logs)]) for x in out], np.random.default_rng(0)
    some = [x for k in KINDS if (v := [x for x in got if x[0] == k]) for x in (v[i] for i in rng.permutation(len(v))[:n])]
    kind, strong, seen = np.array([[*KINDS].index(x[0]) for x in some]), np.array([x[2] in STRONG for x in some]), {}
    OUT.mkdir(parents=True, exist_ok=True)
    for run in runs:
        net = pair(run)[0]
        if (type(net)) not in seen:  # 同一种网络看的输入一样，只写一次
            seen[type(net)] = shown(net, [x[1] for x in some])
        chance, first = lean(net, seen[type(net)])
        np.savez_compressed(OUT / f"same-{run}.npz", kind=kind, strong=strong, chance=chance, first=first)
        print(f"{run}：{len(some):,} 个局面，{time.time() - begun:.0f} 秒", flush=True)
    print("\n".join(text.table(["局面", *runs], [[f"{zh}（{((kind == k) & (strong | (not hard))).sum():,}）", *(f"{leaning(r, k, hard)[0]:.1f}%，最想用 {leaning(r, k, hard)[1]:.1f}%" for r in runs)] for k, name in enumerate(KINDS) for zh, hard in ((name, False), (f"{name}，强牌", True))])), flush=True)


def _picked(run, k, hard):
    z = np.load(OUT / f"same-{run}.npz")
    return z, (z["kind"] == k) & (z["strong"] | (not hard))


def leaning(run, k, hard=True):
    """第 k 类局面里 (用掉的机会, 最想做的就是用掉的占几成)，百分数。hard 是只算强牌。"""
    z, on = _picked(run, k, hard)
    return 100 * float(z["chance"][on].mean()), 100 * float(z["first"][on].mean())


def shifted(old, new, k, hard=True):
    """同一批局面，new 比 old 用掉的机会多几个百分点：(平均, 95% 误差, 几个局面)。"""
    (a, on), (b, _) = _picked(old, k, hard), _picked(new, k, hard)
    d = 100 * (b["chance"][on] - a["chance"][on])
    return float(d.mean()), 1.96 * float(d.std(ddof=1)) / len(d) ** 0.5, len(d)


# ---------------------------------------------------------------- price：同一张留着的牌，出店门两边各值多少


def door(job):
    """第一版打过一个盲注，手里还留着一张要选目标的塔罗牌：过关那一手时的局面、当场卖掉它以后，紧接着进店时的局面、在店里卖掉它以后。每局挑一处。"""
    g, root, log = job
    env, rng, spots = Env(int(root)), np.random.default_rng(g), []
    for step, a in enumerate(log):
        o = env.observe()
        names = [k for k, _ in o["consumables"]]
        mine = [i for i, k in enumerate(names) if k in AIMED]
        before = env.clone() if a[0] == "play" and mine else None
        beat = any(e[0] == "blind_defeated" for e in env.step(a)[2])
        p = env.observe()
        if before and beat and p["phase"] == "shop":
            i = mine[rng.integers(len(mine))]
            j = [k for k, _ in p["consumables"]].index(names[i])
            fight, shop = before, env.clone()
            fight.step(("sell", i))
            shop.step(("sell", j))
            see = lambda ob, e: (ob, choices(ob, e, HANDY, PENDING))
            spots.append((names[i], o, fight.observe(), see(p, env), see(shop.observe(), shop), (o["ante"], ("Small", "Big", "Boss").index(o["next_blind"]), o["dollars"])))
    return spots[rng.integers(len(spots))] if spots else None


@torch.no_grad()
def chances(net, obs):
    """一批盲注局面 → 打过每个底注的机会。"""
    see = (lambda x: upload(*digits(x))) if isinstance(net, OneNet) else encode
    return torch.cat([decide(pack(see(obs[i : i + 256])), net).view.chance[:, :8].float() for i in range(0, len(obs), 256)]).cpu().numpy()


def ask(net, some):
    """一批商店局面，每个是 (局面, 选项) → 网络的回答。"""
    obs, slots = zip(*some)
    x = [torch.from_numpy(f).to(DEVICE) for f in tally(obs, slots)]
    return net(Stop(*x, torch.from_numpy(shop_facts(obs)).to(DEVICE)) if isinstance(net, OneNet) else Visit(*x))


@torch.no_grad()
def shop_chances(net, some):
    """同 chances，商店局面。"""
    return torch.cat([ask(net, some[i : i + 512]).view.chance[:, :8].float() for i in range(0, len(some), 512)]).cpu().numpy()


def price(runs, n=4000):
    begun, roots = time.time(), rounds.openings()
    got = [x for x in spread(door, [(g, roots[g], x) for g, x in enumerate(logs_of(BASE, 2 * n))]) if x][:n]
    for run in runs:
        play, shop = pair(run)
        two = lambda fn, net, a, b: np.stack([fn(net, [x[a] for x in got]), fn(net, [x[b] for x in got])], 1)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"price-{run}.npz", key=np.array([T[x[0]] for x in got]), tag=np.array([x[5] for x in got]), play=two(chances, play, 1, 2), shop=two(shop_chances, shop, 3, 4))
    print("\n".join(text.table(["", "盲注里", "进店", "两边相差", "相关"], [[r, *(f"{v:+.2f}" for v in told(r)[:3]), f"{told(r)[3]:.2f}"] for r in runs])), f"\n{len(got):,} 个局面，{time.time() - begun:.0f} 秒", flush=True)


def worth(run):
    """留着和卖掉，通关机会差几个百分点：(盲注里, 商店里)，每个局面一个数。"""
    x = np.load(OUT / f"price-{run}.npz")
    return tuple(100 * (x[k][:, 0, 7] - x[k][:, 1, 7]) for k in ("play", "shop"))


def told(run):
    """(盲注里平均值多少, 商店里平均值多少, 同一张两边平均相差多少, 两边的相关)。"""
    a, b = worth(run)
    return a.mean(), b.mean(), abs(a - b).mean(), np.corrcoef(a, b)[0, 1]


# ---------------------------------------------------------------- agree：三次训练学到的一不一样


def spots(job):
    """第一版打过的一局 → [随手挑一次出牌或弃牌的局面, 随手挑一次逛店的 (局面, 选项)]，没有的是 None。"""
    g, root, log = job
    env, rng, seen, kept = Env(int(root)), np.random.default_rng(g), [0, 0], [None, None]
    for a in log:
        o = env.observe()
        if o["phase"] in ("hand", "shop"):
            k = int(o["phase"] == "shop")
            seen[k] += 1
            if rng.random() * seen[k] < 1:
                kept[k] = (o, choices(o, env, HANDY, PENDING)) if k else o
        env.step(a)
    return kept


def says(nets, k, some):
    """一对网络在一批局面里，每件事各有多大机会，开过平方，两份相减再平方加起来就是差多远。k 是 0 盲注、1 商店。
    盲注里只算两种网络都能做的：出哪几张、弃哪几张，最后一格是用掉一张要选目标的塔罗牌。"""
    if k:
        return (ask(nets[1], some).logp.double() / 2).exp()
    x = pack(shown(nets[0], some)[0])
    p = decide(x, nets[0]).joint().double().exp()
    p = torch.cat([p[:, : 2 * N_SUB], uses(nets[0], x, p).sum(1, keepdim=True)], 1)
    return (p / p.sum(1, keepdim=True)).sqrt()


def products(v):
    """一批局面里各个网络离起点的改动 [局面, 网络, 动作]，最后一个网络是第一版 → 两两的内积，两份：原样；每个局面都去掉往第一版去的那个方向。"""
    to = v[:, -1:]
    rest = v - (v @ to.mT) / (to @ to.mT).clamp(min=1e-12) * to
    return torch.stack([(v @ v.mT).sum(0), (rest @ rest.mT).sum(0)])


def alike(gram):
    """内积 → far 三次各离起点多远，mean 平均以后多远，back 平均以后往第一版靠回去了几成，like 三次的改动两两有多像，own 去掉往第一版靠的部分以后有多像。
    像是夹角的余弦：各碰各的运气是 0，一模一样是 1。"""
    g, own = gram
    cos = lambda g: [g[i, j] / (g[i, i] * g[j, j]) ** 0.5 for i in range(1, len(g) - 1) for j in range(1, i)]
    return {"far": np.diag(g)[1:-1].tolist(), "mean": g[0, 0], "back": g[0, -1] / g[-1, -1] if g[-1, -1] > 1e-9 else 0.0, "like": cos(g), "own": cos(own)}


@torch.no_grad()
def agree(runs, n=4000):
    """起点、平均以后、三次训练 → {"出牌" 或 "商店": 见 alike}。照着第一版学出来的网络，三次训练可能一起在改正照着学时的误差，那样也会很像，所以要看 own。"""
    begun, roots, out = time.time(), rounds.openings(), {}
    got = spread(spots, [(g, roots[g], x) for g, x in enumerate(logs_of(BASE, n))])
    nets = [pair(r) for r in (*runs, TEACHER)]
    for k, side in enumerate(("出牌", "商店")):
        some, gram = [x[k] for x in got if x[k]], torch.zeros(2, len(runs), len(runs), dtype=torch.float64, device=DEVICE)
        for i in range(0, len(some), 256):
            p = torch.stack([says(net, k, some[i : i + 256]) for net in nets], 1)
            gram += products(p[:, 1:] - p[:, :1])
        out[side] = {**alike(gram.cpu().numpy() / len(some)), "n": len(some)}
    keep(OUT / f"agree-{runs[1]}.json", out)
    print("\n".join(text.table([runs[1], "局面", "三次训练离起点", "平均以后", "还剩", "往第一版靠回去", "两两有多像", "去掉往第一版靠的"], [[side, f"{x['n']:,}", " ".join(f"{v:.4f}" for v in x["far"]), f"{x['mean']:.4f}", f"{x['mean'] / np.mean(x['far']):.0%}", f"{x['back']:.0%}", *(" ".join(f"{v:.2f}" for v in x[c]) for c in ("like", "own"))] for side, x in out.items()])), f"\n{time.time() - begun:.0f} 秒", flush=True)
    return out


def main():
    what, *names = sys.argv[1:]
    if what == "held":
        got = {n: held(n) for n in names}
        print("\n".join(text.table(["", *names], [[row, *(how.format(got[n][row]) for n in names)] for row, how in ROWS.items()])))
    else:
        {"same": same, "price": price, "agree": agree}[what](names)


if __name__ == "__main__":
    main()
