"""最后几家店该不该把钱花光：从第 8 底注的第一家店开始，它自己打；只在 Boss 前那家花光；三家都花光。不训练。

    python -m training.studies.lastshop walk 101 102 103   # 每次训练约 430 个局面，三种做法各打 6 次，约 2 分钟
    python -m training.studies.lastshop tell               # 只读存好的结果
    python -m training.studies.lastshop more vote main-mean  # 换没用过的开局确认一次，投票约 25 分钟，取平均的网络约 12 分钟
    python -m training.studies.lastshop sure               # 只读 more 存好的结果

打过第 8 底注的 Boss 就通关，剩下的钱没有用。可是现在的策略离开最后一家店时平均还剩 28 元。
“花光”的规则：在店里不许离开、不许卖东西，除非没有别的事可做；先做哪样由网络在剩下的选项里自己挑，所以买什么、换几次货都是它的主意。

more 的约定，写在看到任何结果之前（2026-12-28 23:20）：
- 起因：旧策略上量过，只在最后一家花光，走到这里的局通关多 3.0 ±1.1 个百分点。外部审计在现在的投票和取平均的网络上各重做一次，摊到全部开局 +0.81、+0.83，用的是已经看过很多遍的 3,072 个开局。
- 开局：CONFIRM11 的前 8,192 个，没有用过。先由它自己从头打完，这一遍也顺便给出没被看过的通关率。
- 触发，和审计的条件一字不差：第 8 底注，下一个盲注是 Boss，它决定离店，钱够再刷新一次还多 3 元，没有能重抽 Boss 的优惠券。没触发的局两种做法完全一样，差记 0。
- 每个触发的局面重抽 4 次没看到的牌，四种做法各打一遍，见 ARMS。
- 主要看一个数：投票的“一直买到没事可做”减“马上离店”，摊到全部 8,192 个开局的通关率之差。95% 区间不含 0 就算确认，不再另挑门槛。
- 另外两种做法和取平均的网络只是附带看看：多做一步就够的话，照平常的训练慢慢能学到；非要一口气做完才有好处的话，得先示范。
"""

import argparse
import gzip
import multiprocessing
import pickle
import time

import numpy as np
import torch
from balatro_rl import Env

from ..crew import Crew, drive
from ..plans import NAMES
from ..replay import goods, network, store
from ..shopnet import ANTE_COLS, BOSS_COL, FRESH, KINDS, NEW_KINDS
from ..splits import CONFIRM7, CONFIRM11, dev_branch
from ..tarot import decide
from ..text import table
from .branches import spread
from .confirm_plans import OLD, RUNS, cases, load, path, play_out
from .headstart import OUT

WAYS, REPEATS, SHIFT = ("它自己打", "只在 Boss 前那家花光", "三家都花光"), 6, 24_000_000
ARMS = ("马上离店", "再做一件事，然后照它自己的来", "一直买到没事可做，不许卖", "一直买到没事可做，卖不卖随它")
FRESH_GAMES, TRIES, ANSWERS = 8192, 4, OUT.parent / "answers"


def pick(seed):
    """走到第 8 底注的局，停在那里的第一家店：[(开局种子, 走过的动作, 几块钱)]。"""
    roots, out = CONFIRM7[seed % 4 * 2 * 2048 :][:2048], []
    logs, stage = pickle.loads(gzip.decompress(path(seed, f"{OLD}·{NAMES[0]}", "-logs.pkl.gz").read_bytes())), load(seed, f"{OLD}·{NAMES[0]}")
    for g in np.flatnonzero(stage >= 21):
        env = Env(roots[g])
        for i, action in enumerate(logs[g]):
            obs = env.observe()
            if obs["ante"] == 8 and obs["phase"] == "shop":
                out.append((roots[g], logs[g][:i], obs["dollars"]))
                break
            env.step(action)
    return out


def spend(x, logp, way):
    """way 是每局用哪种做法。还有别的事可做就不走、不卖。"""
    does = lambda at: x.valid & (x.item[..., at] > 0)
    leave = does(KINDS["leave_shop"])
    on = leave.any(1) & (x.glob[:, ANTE_COLS][:, 7] > 0) & ((way == 2) | (way == 1) & (x.glob[:, BOSS_COL] > 0))
    free = x.valid & ~leave & ~does(FRESH + 1 + NEW_KINDS["sell"])
    return torch.where(on & free.any(1), logp.masked_fill(~free, -1e9).argmax(1), logp.argmax(1))


@torch.no_grad()
def run(seed, states=None, repeats=REPEATS):
    name = cases(seed)[f"{OLD}·{NAMES[0]}"][0]
    play, shop, stock, some = network(name), store(name, raw=True), goods(name), pick(seed)[:states]
    jobs = [(i, w, r) for i in range(len(some)) for w in range(len(WAYS)) for r in range(repeats)]
    crew, way = Crew(stock, 8, 8), torch.tensor([w for _, w, _ in jobs], device=next(play.parameters()).device)
    crew.start([((some[i][0],), some[i][1], dev_branch(SHIFT + (seed % 4) * 1_000_000 + i * repeats + r), None) for i, _, r in jobs])
    drive(play, shop, crew, lambda x, ids: spend(x, shop(x).logp, way[torch.as_tensor(ids, device=way.device)]), lambda x, _: decide(x, play).greedy())
    done = crew.results()
    crew.close()
    return {"root": np.array([r for r, *_ in some]), "cash": np.array([c for *_, c in some]), "stage": np.array([done[j]["stage"] for j in range(len(jobs))]).reshape(len(some), len(WAYS), repeats)}


def leaving(job):
    """它决定离开最后一家店、钱还够再刷新一次的那一步：(第几步, 多少钱, 哪个 Boss)。没走到或者不符合条件是 None。"""
    root, log = job
    env = Env(root)
    for i, action in enumerate(log):
        if action[0] == "leave_shop":
            o = env.observe()
            if o["ante"] == 8 and o["next_blind"] == "Boss" and o["dollars"] >= o["reroll_cost"] + 3 and not {"v_directors_cut", "v_retcon"} & {*o["vouchers"]}:
                return i, o["dollars"], o["blinds"][2]
        env.step(action)
    return None


def choose(x, logp, arm, first):
    """ARMS 里的后三种在商店里选第几格。first 是这一局还没多做过那一件事。第一种在开打以前就替它离了店，不会走到这里。"""
    does = lambda at: x.valid & (x.item[..., at] > 0)
    leave, sell = does(KINDS["leave_shop"]), does(FRESH + 1 + NEW_KINDS["sell"])
    free = x.valid & ~leave & ~sell
    here = leave.any(1) & free.any(1) & (x.glob[:, ANTE_COLS][:, 7] > 0) & (x.glob[:, BOSS_COL] > 0) & ((arm > 1) | (arm == 1) & first)
    may = torch.where((arm == 3)[:, None], x.valid & ~leave, free)
    return torch.where(here, logp.masked_fill(~may, -1e9).argmax(1), logp.argmax(1))


@torch.no_grad()
def more(name, roots=None, tries=TRIES, block=6144):
    """换新的开局确认一次，见开头的约定。name 是 confirm_schools.nets_of 的名目。"""
    from . import confirm_schools  # 它们要用到训练的代码，只有这里用得着

    roots, begun = [*(CONFIRM11[:FRESH_GAMES] if roots is None else roots)], time.time()
    (play, shop), stock = nets = confirm_schools.nets_of(name, 1), goods(confirm_schools.stem())
    logs, stage = [], []
    for i in range(0, len(roots), 4096):
        some = play_out(confirm_schools.stem(), 0, roots[i : i + 4096], nets=nets[0])
        logs, stage = logs + some[0], stage + some[1].tolist()
        print(f"{name}：打完 {len(logs):,} 局，{time.time() - begun:.0f} 秒", flush=True)
    with multiprocessing.get_context("fork").Pool(8) as pool:
        found = [(g, *x) for g, x in enumerate(pool.imap(leaving, list(zip(roots, logs)), chunksize=32)) if x]
    jobs = [(i, w, r) for i in range(len(found)) for r in range(tries) for w in range(len(ARMS))]
    crew, end, moves, on = Crew(stock, 8, 8), [], [], next(play.parameters()).device
    for lo in range(0, len(jobs), block):
        part = jobs[lo : lo + block]
        arm, first = torch.tensor([w for _, w, _ in part], device=on), torch.ones(len(part), dtype=torch.bool, device=on)
        crew.start([((roots[found[i][0]],), logs[found[i][0]][: found[i][1]], dev_branch(59_000_000 + 10 * i + r), None if w else ("leave_shop",)) for i, w, r in part])

        def buy(x, ids):
            ids = torch.as_tensor(ids, device=on)
            act = choose(x, shop(x).logp, arm[ids], first[ids])
            first[ids] = False
            return act

        drive(play, shop, crew, buy, lambda x, _: decide(x, play).greedy())
        done, some = crew.results(), crew.logs()
        end += [done[j]["stage"] for j in range(len(part))]
        moves += [some[j] for j in range(len(part))]
    crew.close()
    shape = (len(found), tries, len(ARMS))
    print(f"{name}：{len(found):,} 个局面触发，全部做完 {time.time() - begun:.0f} 秒", flush=True)
    return {"root": np.array(roots), "stage": np.array(stage), "game": np.array([g for g, *_ in found]), "step": np.array([s for _, s, *_ in found]), "cash": np.array([c for *_, c, _ in found]),
            "boss": np.array([b for *_, b in found]), "end": np.array(end).reshape(shape)}, logs, moves


def sure(x):
    """more 的结果 → 一张表：每种做法在触发的局面上的通关率，比马上离店多多少，摊到全部开局多多少。"""
    won, n, rows = x["end"] == 24, len(x["root"]), []
    for w, arm in enumerate(ARMS):
        d = (won[:, :, w].mean(1) - won[:, :, 0].mean(1)) * 100
        whole = np.zeros(n)
        whole[x["game"]] = d
        show = lambda v: f"{v.mean():+.2f} ±{1.96 * v.std(ddof=1) / len(v) ** 0.5:.2f}"
        rows.append([arm, f"{won[:, :, w].mean():.1%}", *(["", ""] if not w else [show(d), show(whole)])])
    return table([f"{len(won):,} 个触发的局面，各打 {won.shape[1]} 次", "通关", "比马上离店多几个百分点", f"摊到全部 {n:,} 个开局"], rows)


def tell(found):
    won, root = np.concatenate([x["stage"] for x in found]) == 24, np.concatenate([x["root"] for x in found])
    rows = []
    for w, way in enumerate(WAYS):
        gain, width = spread((won[:, w].mean(1) - won[:, 0].mean(1)) * 100, root)
        rows.append([way, f"{won[:, w].mean():.1%}", "" if w == 0 else f"{gain:+.1f} ±{width:.1f} 个百分点", *(f"{(x['stage'][:, w] == 24).mean():.1%}" for x in found)])
    return table([f"从第 8 底注第一家店开始，{len(won):,} 个局面，各打 {won.shape[2]} 次", "通关", "比它自己打多", *(f"第 {i + 1} 次训练" for i in range(len(found)))], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["walk", "tell", "more", "sure"])
    parser.add_argument("seeds", nargs="*", help="walk、tell 是训练编号，more、sure 是 confirm_schools.nets_of 的名目")
    parser.add_argument("--states", type=int, help="只用前几个局面，试跑用，不存")
    args = parser.parse_args()
    if args.what in ("more", "sure"):
        for name in args.seeds or ("vote", "main-mean"):
            f = ANSWERS / f"lastshop-{name}.npz"
            if args.what == "more" and not f.exists():  # 约定只打一次，存过的不重打
                x, logs, moves = more(name)
                f.with_name(f"lastshop-{name}-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps((logs, moves)), 4))
                np.savez_compressed(f, **x)
            x = np.load(f)
            print(f"{name}：{len(x['root']):,} 个没用过的开局，它自己打通关 {(x['stage'] == 24).mean():.2%}", *sure(x), sep="\n", flush=True)
        return
    args.seeds = [int(s) for s in args.seeds]
    if args.what == "walk":
        for seed in args.seeds:
            x = run(seed, args.states)
            if args.states is None:
                (OUT / f"lastshop-{seed}.pkl").write_bytes(pickle.dumps(x))
            print(f"训练 {seed}：{len(x['root'])} 个局面，" + "，".join(f"{w} {(x['stage'][:, i] == 24).mean():.1%}" for i, w in enumerate(WAYS)), flush=True)
        return
    print("\n".join(tell([pickle.loads((OUT / f"lastshop-{s}.pkl").read_bytes()) for s in args.seeds or RUNS])))


if __name__ == "__main__":
    main()
