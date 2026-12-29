"""给价值头考试：商店里每个选项选了以后，它觉得能多过几个底注，和真打很多遍的结果比。

    python -m training.studies.exam next --seed 92        # 把每个选项各走一步，存下走完以后的局面。考卷是 regret walk 存的
    python -m training.studies.exam grade --seed 92       # 现有价值头的成绩
    python -m training.studies.exam gather --seed 92 --games 96000                    # 练习题：从走过的牌局里随机挑一步，随机换一个选项，再照策略打到底
    python -m training.studies.exam fit --seed 92 --nets set64 cards64 --games 96000  # 拿练习题把价值头练准，再考一次

信用分配全靠价值头：一个选项好不好，要很多步以后才看得出来，中间靠它说“局面变好了多少”。它分不出好坏，策略就学不到。
两个指标：同一个局面里，它的打分和真值差多准（相关，已扣掉重复次数不够带来的噪声）；每次都选它打分最高的那项，比策略自己选多过几个底注。
"""

import argparse
import json
import pickle
import time

import numpy as np
import torch
from balatro_rl import Env

from ..crew import Crew, contest, drive
from ..encoding import DEVICE, PAD, encode
from ..former import FORMER
from ..models import widen
from ..ppo import judge, plainly, think
from ..replay import goods as stock
from ..replay import network, store
from ..runner import Game
from ..shopnet import Visit, visit
from ..splits import dev_branch, train_root
from ..tarot import Packed, decide, pack
from ..text import table
from .branches import spread
from .confirm_deck import OUT, cases
from .confirm_full import FULL
from .regret import FILE, PHASES, luck

LOOKS = 8  # 每个选项走一步以后，看不见的部分重抽几次
SHOPS = ("buy_and_use", "open_pack", "reroll", "leave_shop", "pick", "buy_card", "use", "sell", "skip_pack", "buy_voucher")  # 商店网络做的决定
KEEP = 0.06  # 练习题：换了一步以后，往后的每个局面留下来的机会。换完以后的第一个局面一定留
GROUP = 9100  # 练习题的开局种子编号，和正式训练的错开


def paper(seed, side="shop"):
    """考卷：[(局面和选项, 选项 × 次数 的结果)]。side 是考商店里的决定，还是盲注里的。"""
    return [d for f in sorted(OUT.glob(f"{FILE[side]}-{seed}-*.pkl")) for d in pickle.loads(f.read_bytes())]


@torch.no_grad()
def step_all(seed, which="shop", looks=LOOKS):
    """每个选项各走一步。返回 {side: (局面, 属于第几个选项)}，选项按考卷的顺序一直数下去；走一步就结束的另外记下结果：{"over": [(第几个选项, 过了几个底注)]}。"""
    run = cases()[seed][FULL][0]
    play, goods, sides, over, at = network(run), stock(run), {"play": [], "shop": []}, [], 0
    for c, _ in paper(seed, which):
        env = Env(c["root"])
        for a in c["prefix"]:
            env.step(a)
        for way in c["ways"]:
            for r in range(looks):
                other = env.clone()
                other.resample_hidden(dev_branch(19_000_000 + c["game"] * 1000 + r))  # 和真打的那 32 遍错开
                other.step(way)
                if (end := other.observe())["phase"] in ("won", "lost"):
                    over.append((at, 8 if end["phase"] == "won" else end["ante"] - 1))
                    continue
                g = Game(other, None, goods=goods)
                sides["play" if g.obs["phase"] == "hand" else "shop"].append((at, g))
            at += 1
    out = {"over": np.array(over, int).reshape(-1, 2)}
    for side, some in sides.items():
        parts = []
        for i in range(0, len(some), 512):
            obs = [g.obs for _, g in some[i : i + 512]]
            x = pack(encode(obs)) if side == "play" else visit(play, obs, [g.env for _, g in some[i : i + 512]], goods)[1]
            parts.append([None if f is None else f.cpu() for f in x])
        out[side] = [None if f[0] is None else torch.cat(f) for f in zip(*parts)], np.array([at for at, _ in some])
    return out


@torch.no_grad()
def priced(looked, play, shop, count, size=1024):
    """两个网络给每个选项打的分：走一步以后还能过几个底注，几次重抽的平均。"""
    total, times = np.zeros(count), np.zeros(count)
    if len(over := looked.get("over", ())):
        np.add.at(total, over[:, 0], over[:, 1]), np.add.at(times, over[:, 0], 1)
    for side, net, kind in (("play", play, Packed), ("shop", shop, Visit)):
        fields, at = looked[side]
        for i in range(0, len(at), size):
            x = kind(*(None if f is None else f[i : i + size].to(DEVICE) for f in fields))
            v = plainly(x, net).view.chance.sum(1).double().cpu().numpy()
            np.add.at(total, at[i : i + size], v), np.add.at(times, at[i : i + size], 1)
    return total / times


class Shelf:
    """留下来的局面。商店的选项只存真的有的那几格，省一半多的地方。"""

    def __init__(self):
        self.parts = {"play": [], "shop": []}

    def put(self, side, x, on, who):
        x = [None if f is None else f[on] for f in x]
        if side == "play":  # 没有暗牌猜法时 maybe 是 None
            cards, nums, use, can, maybe = x
            row = [cards, nums, use.half(), can, maybe]
        else:
            glob, item, valid, cards = x
            row = [glob.half(), item[valid].half(), valid, cards]
        self.parts[side].append([None if f is None else f.cpu() for f in row] + [torch.from_numpy(who)])

    def close(self):
        return {side: [None if f[0] is None else torch.cat(f) for f in zip(*rows)] for side, rows in self.parts.items()}


@torch.no_grad()
def gather(seed, games, per=12, block=6000):
    """games 局练习题。先照策略打 games / per 局普通开局，每局随机挑 per 个商店决定，换成随机的一项，再照策略打到底。留下换了以后的局面。"""
    run = cases()[seed][FULL][0]
    play, shop, goods, rng = network(run), store(run, raw=True), stock(run), np.random.default_rng(seed)
    torch.manual_seed(seed)
    crew, shelf, stages, roots = Crew(goods, 8), Shelf(), [], []
    base = [train_root(GROUP + seed, i) for i in range(games // per)]
    jobs = []
    for at in range(0, len(base), 2048):
        some = base[at : at + 2048]
        contest(play, shop, crew, some)
        logs = crew.logs()
        for j, root in enumerate(some):
            steps = [i for i, a in enumerate(logs[j]) if a[0] in SHOPS]
            jobs += [(root, logs[j][:i], None) for i in rng.choice(steps, per)] if steps else []
    print(f"打了 {len(base):,} 局普通开局，挑出 {len(jobs):,} 个商店决定", flush=True)
    order, t = rng.permutation(len(jobs)), time.perf_counter()
    for at in range(0, len(jobs), block):
        part = [jobs[i] for i in order[at : at + block]]
        turned, first = np.zeros(len(part), bool), np.zeros(len(part), bool)

        def note(side, x, who):
            on = (turned[who] & ~first[who]) | (turned[who] & (rng.random(len(who)) < KEEP))
            first[who] |= turned[who]
            if on.any():
                shelf.put(side, x, torch.from_numpy(on).to(DEVICE), who[on] + at)

        def buy(x, who):
            note("shop", x, who)
            new = ~turned[who] & (x.valid.sum(1) > 0).cpu().numpy()
            act = torch.where(torch.from_numpy(new).to(DEVICE), torch.multinomial(x.valid.float(), 1)[:, 0], shop(x).logp.argmax(1))
            turned[who] |= new
            return act

        def fight(x, who):
            note("play", x, who)
            return decide(x, play).greedy()

        crew.start([((root,), prefix, dev_branch(29_000_000 + at + j), step) for j, (root, prefix, step) in enumerate(part)])
        drive(play, shop, crew, buy, fight)
        done = crew.results()
        stages.append(np.array([done[i]["stage"] for i in range(len(part))], np.int8))
        roots.append(np.array([root for root, *_ in part]))
        print(f"  {at + len(part):,} / {len(jobs):,} 局，{time.perf_counter() - t:.0f} 秒", flush=True)
    crew.close()
    torch.save({**shelf.close(), "stage": np.concatenate(stages), "root": np.concatenate(roots)}, OUT / f"drill-{seed}.pt")


class Drill:
    """一方的练习题，整个放在显存里。"""

    def __init__(self, seed, side, games=None):
        d = torch.load(OUT / f"drill-{seed}.pt", weights_only=False)
        *x, who = d[side]
        limit = games or len(d["stage"])
        on = who < limit
        held = torch.from_numpy(d["root"] % 20 == 0)[who]  # 留二十分之一的开局不练，用来看准不准
        self.side = side
        if side == "shop":
            glob, rows, valid, cards = x
            count = valid.sum(1)
            begin = count.cumsum(0) - count
            self.rows, self.begin, self.valid = rows.to(DEVICE), begin.to(DEVICE), valid.to(DEVICE)
            self.fields = [glob.to(DEVICE), cards.to(DEVICE)]
        else:
            self.fields = [None if f is None else f.to(DEVICE) for f in x]
        by = torch.from_numpy((d["stage"][who.numpy()] // 3).astype(np.int64))
        self.y = (by[:, None] > torch.arange(8)).float().to(DEVICE)
        self.train, self.test = ((on & ~held).nonzero()[:, 0].to(DEVICE), held.nonzero()[:, 0].to(DEVICE))
        self.goal = self.y  # 练的时候朝它靠，见 smooth
        order = np.argsort(who.numpy(), kind="stable")  # 同一局的局面排在一起，先后不变
        self.order, self.last = torch.from_numpy(order).to(DEVICE), torch.from_numpy(np.append(np.diff(who.numpy()[order]) != 0, True)).to(DEVICE)

    @torch.no_grad()
    def smooth(self, net, lam):
        """把每个局面的目标从“这局最后的结果”换成“同一局里下一个局面的估价”和它的目标的混合。整局结果里有很多后来的运气，这样能少带一些。"""
        value = torch.cat([think(self.feed(i), net).view.chance for i in torch.arange(len(self.y), device=DEVICE).split(2048)])
        v, last, goal = value[self.order], self.last, self.y[self.order].clone()
        end = torch.where(last, torch.arange(len(last), device=DEVICE), len(last)).flip(0).cummin(0).values.flip(0)
        left = end - torch.arange(len(last), device=DEVICE)  # 后面还有几个局面
        for k in range(1, int(left.max()) + 1):
            i = (left == k).nonzero()[:, 0]
            goal[i] = (1 - lam) * v[i + 1] + lam * goal[i + 1]
        self.goal = torch.empty_like(goal)
        self.goal[self.order] = goal

    def feed(self, i):
        if self.side == "play":
            c, nums, use, can, maybe = (None if f is None else f[i] for f in self.fields)
            return Packed(c, nums, use.float(), can, maybe)
        valid = self.valid[i]
        item = torch.zeros(*valid.shape, self.rows.shape[1], device=DEVICE)
        row, slot = valid.nonzero().unbind(1)
        nth = valid.long().cumsum(1)[row, slot] - 1
        item[row, slot] = self.rows[self.begin[i][row] + nth].float()
        glob, c = (f[i] for f in self.fields)
        return Visit(glob.float(), item, valid, c)


class Blind(torch.nn.Module):
    """商店网络不看整副牌里每一张时的样子，做对照用。"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x._replace(cards=torch.full_like(x.cards, PAD)))


def make(name, net, side):
    """从现有的网络接着练：set 是原来的样子（商店看不到每张牌），cards 是商店能看到每张牌，数字是宽度；former 是在它上面接一个 Transformer。"""
    if name.startswith("former"):
        layers, token = map(int, name.removeprefix("former").split("x"))
        return FORMER[type(net)](token, 8, layers, base=net).to(DEVICE)
    d = int(name.removeprefix("set").removeprefix("cards"))
    net = net if d == net.d else widen(net, type(net)(d, 8).to(DEVICE))
    return Blind(net) if name.startswith("set") and side == "shop" else net


def fit(drill, net, epochs, rate, batch=1024):
    """只练价值头要用到的部分。返回没练过的开局上，练之前和练完的误差（交叉熵）。"""
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=rate, weight_decay=0.01, fused=DEVICE.type == "cuda")

    @torch.no_grad()
    def test():
        return float(sum(judge(think(drill.feed(i), net), drill.y[i]) * len(i) for i in drill.test.split(2048)) / len(drill.test))

    before, steps, step = test(), epochs * -(-len(drill.train) // batch), 0
    for _ in range(epochs):
        for i in drill.train[torch.randperm(len(drill.train), device=DEVICE)].split(batch):
            opt.param_groups[0]["lr"] = rate * min(1, (step + 1) / (0.05 * steps)) * (1 - step / steps)
            loss = judge(think(drill.feed(i), net), drill.goal[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            step += 1
    return before, test()


def closer(data, a, b):
    """两份打分各离真值多远（同一个局面里比，平方），a 比 b 近多少。负数是 a 更准。"""
    cut, gap = np.cumsum([0, *(len(c["ways"]) for c, _ in data)]), []
    for i, (_, x) in enumerate(data):
        t = (x // 3).mean(1)
        off = lambda v: np.square((v - v.mean()) - (t - t.mean())).mean()
        gap.append(off(a[cut[i] : cut[i + 1]]) - off(b[cut[i] : cut[i + 1]]))
    return spread(np.array(gap), np.array([c["root"] for c, _ in data]))


def grade(data, price):
    """price 是每个选项的打分，按考卷的顺序排成一列。每行一类决定。"""
    cut = np.cumsum([0, *(len(c["ways"]) for c, _ in data)])
    roots, rows = np.array([c["root"] for c, _ in data]), []
    by = [(x // 3).astype(float) for _, x in data]
    true, mine, ante = [b.mean(1) for b in by], [c["mine"] for c, _ in data], np.array([c["ante"] for c, _ in data])
    phase = np.array([c["phase"] for c, _ in data])
    groups = {"全部": phase != "", "第 1 到 3 底注": ante <= 3, "第 4 底注以后": ante > 3, **{n: phase == p for p, n in PHASES.items() if (phase == p).any()}}
    for name, on in groups.items():
        inner = {"tv": 0.0, "tt": 0.0, "vv": 0.0}
        gain, moved, promised = [], 0, []
        for i in np.flatnonzero(on):
            v, t, m = price[cut[i] : cut[i + 1]], true[i], mine[i]
            dv, dt = v - v.mean(), t - t.mean()
            noise = luck(data[i][1])
            inner["tv"] += dv @ dt
            inner["vv"] += dv @ dv
            inner["tt"] += dt @ dt - noise * (len(v) - 1)
            best = int(v.argmax())
            gain.append(t[best] - t[m]), promised.append(v[best] - v[m])
            moved += best != m
        m, e = spread(np.array(gain), roots[on])
        slope = inner["tv"] / inner["vv"]
        corr = inner["tv"] / np.sqrt(inner["vv"] * max(inner["tt"], 1e-9))
        rows.append([name, f"{on.sum():,}", f"{corr:.2f}", f"{slope:.2f}", f"{moved / on.sum():.0%}", f"{np.mean(promised):+.3f}", f"{m:+.3f} ±{e:.3f}"])
    return table(["决定", "几个局面", "和真值的相关", "它说差 1，真的差", "和策略选的不一样", "它以为能多过几个底注", "照它选，实际多过几个底注"], rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["next", "grade", "gather", "fit"])
    p.add_argument("--seed", type=int, default=92, help="考哪次训练的策略")
    p.add_argument("--side", choices=list(FILE), default="shop", help="考商店里的决定，还是盲注里的")
    p.add_argument("--games", type=int, nargs="+", default=[96_000], help="练习题几局。fit 可以给几个数，看多练有没有用")
    p.add_argument("--nets", nargs="+", default=["set64", "cards64"], help="练哪几种网络，见 make")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--rate", type=float, default=1e-3)
    p.add_argument("--init", type=int, default=0)
    p.add_argument("--lam", type=float, default=1.0, help="小于 1 时再练一轮，目标换成后面局面的估价和整局结果的混合，见 Drill.smooth")
    p.add_argument("--batch", type=int, default=1024)
    a = p.parse_args()
    if a.what == "gather":
        gather(a.seed, a.games[0])
        return
    file, data = OUT / f"exam-{a.side}-{a.seed}.pt", paper(a.seed, a.side)
    if a.what == "next":
        torch.save(step_all(a.seed, a.side), file)
        return
    run, looked, count = cases()[a.seed][FULL][0], torch.load(file, weights_only=False), sum(len(c["ways"]) for c, _ in data)
    now = priced(looked, network(run), store(run, raw=True), count)
    if a.what == "grade":
        print("\n".join(grade(data, now)))
        return
    for games in a.games:
        drills = {side: Drill(a.seed, side, games) for side in ("play", "shop")}
        for name in a.nets:
            torch.manual_seed(a.init)
            t, nets, notes = time.perf_counter(), {}, []
            for side, old in (("play", network(run)), ("shop", store(run, raw=True))):
                nets[side] = make(name, old, side)
                rate = a.rate * (0.3 if name.startswith("former") else 1)
                before, after = fit(drills[side], nets[side], a.epochs, rate, a.batch)
                if a.lam < 1:
                    drills[side].smooth(nets[side], a.lam)
                    _, after = fit(drills[side], nets[side], a.epochs, rate / 2, a.batch)
                    drills[side].goal = drills[side].y
                notes.append(f"{side} {sum(q.numel() for q in nets[side].parameters()):,} 个参数，误差 {before:.4f} → {after:.4f}")
            price = priced(looked, nets["play"], nets["shop"], count)
            m, e = closer(data, price, now)
            print(f"\n## {name}，{games:,} 局，λ={a.lam:g}，{time.perf_counter() - t:.0f} 秒。{'；'.join(notes)}。离真值的平方差比现在 {m:+.4f} ±{e:.4f}", flush=True)
            print("\n".join(grade(data, price)), flush=True)
            np.savez(OUT / f"exam-{a.side}-{a.seed}-{name}-{games}-{a.lam:g}-{a.init}.npz", price=price, info=json.dumps({"net": name, "games": games, "epochs": a.epochs, "rate": a.rate}))


if __name__ == "__main__":
    main()
