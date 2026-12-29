"""没凑出主力牌型，是手气差，还是弃错了牌。

    python -m training.studies.odds walk mean0     # 从考过、也归因过（attribution score）的牌局里挑 Boss 战，回到门口重新洗牌再打，约 3 分钟
    python -m training.studies.odds tell mean0     # 只读存好的结果

每场 Boss 战回到门口，重新洗 REPEATS 次牌，各打两遍，牌一样，只差一处：
  它自己弃      全部由它自己决定。
  算概率弃      它要弃牌、手里又还没有主力牌型时，改弃别的几张：主力是顺子就看 10 种窗口，是同花就看 4 种花色，各算“剩下的弃牌全用来等它，凑齐的机会有几成”，
                留下机会最大的那几张，别的弃掉，每次最多 5 张，每弃一次重新挑。要不要弃、出什么牌、用不用塔罗牌，都还是它自己定。
牌组里还剩哪些牌是公开信息，所以这种弃法真的做得到。留在手里的钢铁牌不弃。手里有暗牌的时候、打巨蟒的时候（一次只补 3 张），不改它的弃法。
"""

import argparse
import gzip
import multiprocessing
import pickle
import time

import numpy as np
import torch
from balatro_rl import HANDS, Env

from .. import rounds
from ..crew import Crew, drive
from ..encoding import DARK, DEVICE, GRID, HIDDEN, MARKS, N_DECK, N_HAND, NUMS, PAD, WINDOWS, C, H, Raw, at_boss, by_width, masks_within, preview, rules, width
from ..replay import goods
from ..schools import pair
from ..tarot import decide
from ..text import table
from .attribution import LEVEL_FROM, OUT

REPEATS, EACH, DRAWS = 8, 1500, 256  # 每场重新洗几次牌；每一类最多取几场；算顺子的机会时抽几次
FROM = 3  # 从第几底注算起，和 attribution.misses 一样
OWN, BEST = "它自己弃", "算概率弃"
ARMS, GROUPS = (OWN, BEST), ("没凑出主力、输掉的", "其余的")
MAINS = ("Straight", "Flush")
FACT = torch.lgamma(torch.arange(N_DECK * 2 + 2, dtype=torch.float64, device=DEVICE) + 1)
of = lambda raw, name: raw.nums[:, NUMS.index(name)].long()


def ways(n, k):
    """log C(n, k)，k 超过 n 或者小于 0 时是负无穷。"""
    ok = (k >= 0) & (k <= n)
    k = k.clamp(min=0).minimum(n.clamp(min=0))
    return torch.where(ok, FACT[n.clamp(min=0)] - FACT[k] - FACT[(n - k).clamp(min=0)], -torch.inf)


def suited(need, fit, left, draws):
    """牌库 left 张里有 fit 张合用，抽 draws 张，至少抽到 need 张的机会（超几何分布）。"""
    short = sum((ways(fit, torch.full_like(need, k)) + ways(left - fit, draws - k) - ways(left, draws)).exp() * (k < need) for k in range(5))
    return (1 - short).clamp(0, 1).float()


def straights(kept, unseen, draws, rng=None):
    """手里留下 kept 这几种点数（n × m × 13），从 unseen 里抽 draws（n × m）张以后，凑出任意一种顺子的机会，n × m。每一行抽 DRAWS 次，各种留法用同样的牌。"""
    dead = unseen >= HIDDEN
    place = torch.rand(len(unseen), DRAWS, unseen.shape[1], device=DEVICE, generator=rng).masked_fill(dead[:, None], 2).argsort(-1).argsort(-1)  # 每张牌第几个被抽到
    rank = C["rank"][unseen] + 13 * (dead | (C["stone"][unseen] > 0))  # 没有点数的放到第 14 格，不看
    first = torch.full((len(unseen), DRAWS, 26), 999, device=DEVICE).scatter_reduce(2, rank[:, None].expand(-1, DRAWS, -1), place, "amin")[..., :13]  # 每种点数最早第几个出现
    there = (kept[:, None] > 0) | (first[:, :, None] < draws[:, None, :, None])
    return ((there.float() @ WINDOWS.T) == 5).any(-1).float().mean(1)


def search(raw, main, rng=None):
    """一批手牌格数相同的局面：每种等法凑齐主力的机会，和要留下哪几张。main 是主力牌型的编号。返回 (机会 n × 14，留下的 n × 14 × 格数)，前 10 种是顺子的窗口，后 4 种是花色。"""
    w = width(raw.cards)
    hand, unseen, left = raw.cards[:, :w], raw.cards[:, w : w + N_DECK], of(raw, "discards")
    on, size = hand != PAD, (unseen != PAD).sum(1)
    steel = (C["held"][hand] > 1) & on
    better = C["times"][hand] * 1000 + C["plus"][hand] * 10 + C["chips"][hand] + torch.arange(w, device=DEVICE) * 1e-3  # 同一个点数有几张时，留打出去分最高的那张
    ranks = C["ranks"][hand]  # n × 格数 × 13
    top = ranks * (better[..., None] == (better[..., None] * ranks).amax(1, keepdim=True)) > 0
    runs = top[:, None] & (WINDOWS[None, :, None] > 0)  # n × 10 × 格数 × 13
    keep = torch.cat([runs.any(-1), (C["fits"][hand] > 0).transpose(1, 2)], 1)
    toss = (on[:, None] & ~keep & ~steel[:, None]).sum(2)
    draws = (left[:, None] * toss.clamp(max=5)).minimum(size[:, None])
    line = straights(runs.any(2), unseen, draws[:, :10], rng)
    need = (5 - keep[:, 10:].sum(2)).clamp(min=0)
    flush = torch.where(need == 0, 1.0, suited(need, (C["fits"][unseen] * (unseen < HIDDEN)[..., None]).sum(1).long(), size[:, None].expand(-1, 4), draws[:, 10:]))
    chance = torch.cat([line * (main == H["Straight"])[:, None], flush * (main == H["Flush"])[:, None]], 1)
    return torch.where(toss > 0, chance, -1.0), keep


def tossed(raw, keep):
    """留下 keep 这几张，弃掉别的，最多 5 张：先弃没有强化、蜡封、版本的，再弃点数小的。被强制选中的牌一定要弃。返回选牌的掩码。"""
    w = width(raw.cards)
    hand = raw.cards[:, :w]
    steel, on = (C["held"][hand] > 1), hand != PAD
    marks = C["look"][hand][..., MARKS.start : DARK].sum(-1)
    forced = of(raw, "forced")[:, None] >> torch.arange(w, device=DEVICE) & 1
    key = torch.where(on & ~keep & ~steel, marks * 100 + C["rank"][hand], 1e6) - forced * 1e7
    order = key.argsort(1)
    out = (key.gather(1, order) < 1e6) & (torch.arange(w, device=DEVICE) < 5)
    return (out.long() << order).sum(1)


@torch.no_grad()
def advise(raw, kind, sub, main, rng=None):
    """它要弃牌、手里还没有主力牌型的局面，换成机会最大的弃法。返回 (新的选法, 手里有没有主力, 打出的是不是主力, 它自己那样弃的机会, 最好的机会)，后两项不适用时是 NaN。"""
    new, has, hit = sub.clone(), torch.zeros_like(kind, dtype=torch.bool), torch.zeros_like(kind, dtype=torch.bool)
    own, best = (torch.full((len(kind),), torch.nan, device=DEVICE) for _ in range(2))
    for i, part in by_width(raw):
        i = torch.arange(len(kind), device=DEVICE) if i is None else i
        w, k, s, m = width(part.cards), kind[i], sub[i], main[i]
        grid = GRID[w]
        for j in torch.arange(len(i), device=DEVICE).split(4096 if w == N_HAND else 128 if w <= 12 else 24):
            some = Raw(part.cards[j], part.nums[j])
            kinds = preview(some.cards[:, :w], of(some, "n_hand"), rules(some)).kind
            mine = (kinds == m[j, None]) | (kinds == H["Straight Flush"])
            has[i[j]] = (mine & masks_within(of(some, "n_hand"), of(some, "forced"), w)).any(1)
            hit[i[j]] = (k[j] == 0) & mine.gather(1, s[j, None])[:, 0]
        go = ((k == 1) & ~has[i] & ~(part.cards[:, :w] == HIDDEN).any(1) & ~at_boss(part, "bl_serpent")).nonzero()[:, 0]
        for j in go.split(512):
            some = Raw(part.cards[j], part.nums[j])
            chance, keep = search(some, m[j], rng)
            top, at = chance.max(1)
            thrown = grid.masks[s[j]]
            left = (part.cards[j, :w] != PAD) & ~(thrown[:, None] >> torch.arange(w, device=DEVICE) & 1).bool()
            own[i[j]], best[i[j]] = _own(some, m[j], left, rng), top
            mask = tossed(some, keep[torch.arange(len(j)), at])
            new[i[j]] = torch.where((top > 0) & (mask > 0), torch.searchsorted(grid.masks, mask), s[j])
    return new, has, hit, own, best


def _own(raw, main, left, rng=None):
    """这一次留下 left，以后每次都弃满：凑齐主力的机会。和 search 同一种算法，所以能和最好的比。"""
    w = width(raw.cards)
    hand, unseen = raw.cards[:, :w], raw.cards[:, w : w + N_DECK]
    size, n = (unseen != PAD).sum(1), (hand != PAD).sum(1)
    ranks, fits = (C["ranks"][hand] * left[..., None]).sum(1), (C["fits"][hand] * left[..., None]).sum(1)
    now, more, steel = (n - left.sum(1))[:, None], (of(raw, "discards") - 1)[:, None], (C["held"][hand] > 1) & left
    apart = torch.cat([C["ranks"][hand] @ WINDOWS.T == 0, C["fits"][hand] == 0], 2) & steel[..., None]  # 用不上、但也不弃的钢铁牌
    held = torch.cat([((ranks > 0).float() @ WINDOWS.T).long(), fits.long()], 1) + apart.sum(1)
    draws = (now + more * (n[:, None] - held).clamp(0, 5)).minimum(size[:, None])
    line = straights((ranks > 0)[:, None].expand(-1, 10, -1) & (WINDOWS > 0), unseen, draws[:, :10], rng).amax(1)
    need = (5 - fits.long()).clamp(min=0)
    flush = torch.where(need == 0, 1.0, suited(need, (C["fits"][unseen] * (unseen < HIDDEN)[..., None]).sum(1).long(), size[:, None].expand(-1, 4), draws[:, 10:])).amax(1)
    return torch.where(main == H["Straight"], line, flush)


def _door(job):
    """一局的动作记录 → 走到第 ante 底注 Boss 门口要走哪几步。"""
    root, log, ante = job
    env = Env(int(root))
    for k, a in enumerate(log):
        if a[0] == "play_blind":
            o = env.observe()
            if (o["ante"], o["next_blind"]) == (ante, "Boss"):
                return log[:k]
        env.step(a)
    return None


def cases(name, each=EACH):
    """挑哪几场：没凑出主力又输掉的，最多 each 场；其余的随机抽同样多。返回 [(局号, 底注, 主力, 哪一类)] 和每一类一共有几场。"""
    z, rng = np.load(OUT / f"score-{name}.npz"), np.random.default_rng(0)
    on = (z["ante"] >= FROM) & np.isin(z["main"], MAINS)
    bad = on & ~z["won"] & (sum(z[f"l{i}"] for i in range(len(LEVEL_FROM))) < z["most"])
    pick = lambda k: np.sort(rng.choice(np.flatnonzero(k), min(each, k.sum()), replace=False))
    some = [(int(z["game"][i]), int(z["ante"][i]), str(z["main"][i]), g) for g, k in enumerate((bad, on & ~bad)) for i in pick(k)]
    return some, [int(bad.sum()), int((on & ~bad).sum())]


@torch.no_grad()
def walk(name, each=EACH, repeats=REPEATS, workers=8, block=8192):
    runs, begun, (some, whole) = np.load(rounds.path(name))["runs"].tolist(), time.time(), cases(name, each)
    x, logs = np.load(rounds.path(name)), pickle.loads(gzip.decompress(rounds.path(name, tail="-logs.pkl.gz").read_bytes()))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        doors = pool.map(_door, [(x["root"][g], logs[g], a) for g, a, *_ in some], chunksize=16)
    keep = [i for i, d in enumerate(doors) if d is not None]  # 象形文字退过底注的局，同一个底注的 Boss 会遇到两次，按第一次的门口算
    stock, (play, shop) = goods(runs[0]), pair(runs[0] if len(runs) == 1 else runs)
    jobs = [(i, r, arm) for arm in range(2) for i in keep for r in range(repeats)]
    crew, got = Crew(stock, 8, workers), {k: np.full(len(jobs), np.nan, np.float32) for k in ("passed", "formed", "own", "best", "changed")}
    for lo in range(0, len(jobs), block):
        part = jobs[lo : lo + block]
        main = torch.tensor([H[some[i][2]] for i, *_ in part], device=DEVICE)
        swap = torch.tensor([arm for *_, arm in part], device=DEVICE) == 1
        formed, own, best, changed = torch.zeros(len(part), device=DEVICE), *(torch.full((len(part),), torch.nan, device=DEVICE) for _ in range(2)), torch.zeros(len(part), device=DEVICE)

        def fight(x, ids):
            i = torch.from_numpy(ids).to(DEVICE)
            kind, sub = decide(x, play).greedy()
            new, _, hit, mine, top = advise(x.raw(), kind, sub, main[i])
            formed[i] = formed[i].maximum(hit.float())
            first = own[i].isnan() & ~mine.isnan()  # 每场只记第一次要弃牌时的机会
            own[i], best[i] = torch.where(first, mine, own[i]), torch.where(first, top, best[i])
            changed[i] += swap[i] & (new != sub)
            return kind, torch.where(swap[i], new, sub)

        crew.start([((int(x["root"][some[i][0]]), None, 1.0, 0, stock), doors[i], 7_000 * i + r, ("play_blind",), "", some[i][1]) for i, r, _ in part])
        drive(play, shop, crew, lambda v, _: shop(v).logp.argmax(1), fight)
        done = crew.results()
        got["passed"][lo : lo + len(part)] = [done[j]["stage"] >= 3 * some[i][1] for j, (i, *_) in enumerate(part)]
        for k, v in (("formed", formed), ("own", own), ("best", best), ("changed", changed)):
            got[k][lo : lo + len(part)] = v.cpu().numpy()
        print(f"  打完 {lo + len(part):,} / {len(jobs):,} 场", flush=True)
    crew.close()
    np.savez_compressed(OUT / f"odds-{name}.npz", cases=np.array([(g, a, MAINS.index(m), k) for g, a, m, k in some])[keep], whole=np.array(whole), **{k: v.reshape(2, len(keep), repeats) for k, v in got.items()})
    print(f"{name}：{len(keep):,} 场 Boss，各洗 {repeats} 次牌，{time.time() - begun:.0f} 秒", flush=True)


def mean(x):
    """每场先取平均，再在各场之间取平均：(平均, 95% 误差)，按百分点。"""
    m = np.nanmean(x, 1)
    return 100 * float(m.mean()), 196 * float(m.std(ddof=1)) / len(m) ** 0.5


def told(name):
    """{(哪一类, 主力): {几场, 凑出主力和过关各几成（两种弃法），两种弃法的差，第一次弃牌时的机会}}。主力给“全部”的是两种合起来。没有存好的结果就返回 None。"""
    if not (OUT / f"odds-{name}.npz").exists():
        return None
    z, out = np.load(OUT / f"odds-{name}.npz"), {}
    for g, zh in enumerate(GROUPS):
        for m, main in enumerate(("全部", *MAINS)):
            on = (z["cases"][:, 3] == g) & ((z["cases"][:, 2] == m - 1) | (m == 0))
            if on.sum() < 2:
                continue
            both = {k: [mean(z[k][arm][on]) for arm in range(2)] for k in ("formed", "passed")}
            gap = {k: mean(z[k][1][on] - z[k][0][on]) for k in both}
            seen = ~np.isnan(z["own"][0][on]).all(1)
            out[zh, main] = {"n": int(on.sum()), "whole": int(z["whole"][g]), **both, "gap": gap, "own": mean(z["own"][0][on][seen]), "best": mean(z["best"][0][on][seen]), "changed": float(z["changed"][1][on].mean())}
    return out


def overall(name):
    """两类按真实的场数合起来：一场 Boss 换成算概率的弃法，凑出主力、过关各多几个百分点；和按底注连乘，通关率从多少变成多少。"""
    z, score = np.load(OUT / f"odds-{name}.npz"), np.load(OUT / f"score-{name}.npz")
    gap = {}
    for k in ("formed", "passed"):
        parts = [mean((z[k][1] - z[k][0])[z["cases"][:, 3] == g]) for g in range(2)]
        w = z["whole"] / z["whole"].sum()
        gap[k] = float(sum(a * m for a, (m, _) in zip(w, parts))), float(sum((a * e) ** 2 for a, (_, e) in zip(w, parts)) ** 0.5)
    p8, more = float((score["stage"] == 24).mean()), 1.0
    for a in range(FROM, 9):
        more *= 1 + gap["passed"][0] / 100 / float(score["won"][score["ante"] == a].mean())
    return gap, (p8, p8 * more)


def tell(name):
    x = told(name)
    say = lambda v: f"{v[0]:.0f}%"
    more = lambda v: f"{v[0]:+.1f} ±{v[1]:.1f}"
    rows = [[f"{zh}，主力{dict(Straight='顺子', Flush='同花').get(m, m)}", f"{v['n']:,}", say(v["formed"][0]), say(v["formed"][1]), more(v["gap"]["formed"]), say(v["passed"][0]), say(v["passed"][1]), more(v["gap"]["passed"]), say(v["own"]), say(v["best"]), f"{v['changed']:.2f}"] for (zh, m), v in x.items()]
    gap, half = overall(name)
    return [*table(["重新洗牌再打的 Boss 战", "几场", f"{OWN}：凑出主力", f"{BEST}：凑出主力", "差", f"{OWN}：过了", f"{BEST}：过了", "差", "第一次弃牌时，它那样弃的机会", "最好的机会", "平均改了几次"], rows),
            f"按真实的场数合起来，每场 Boss：凑出主力 {more(gap['formed'])}，过了 {more(gap['passed'])} 个百分点；通关率 {half[0]:.1%} → {half[1]:.1%}（粗算）"]  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["walk", "tell"])
    parser.add_argument("name")
    parser.add_argument("--each", type=int, default=EACH, help="每一类最多取几场")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="每场重新洗几次牌")
    args = parser.parse_args()
    if args.what == "walk":
        walk(args.name, args.each, args.repeats)
    print("\n".join(tell(args.name)))


if __name__ == "__main__":
    main()
