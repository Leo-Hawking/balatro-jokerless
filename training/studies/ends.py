"""顺子流往中间改牌组：删掉两端的牌值多少；照真实牌局走，多拿倒吊人、死神来删两端，能多走多远。不训练。

    python -m training.studies.ends walk 101 102 103   # 一次训练约 5 分钟
    python -m training.studies.ends tell               # 只读存好的结果

十种顺子里，2、K、A 只用得上两种，3、Q 三种，4、J 四种，5 到 10 都是五种。所以“两端”按这个次序删。分两部分：

- 白送：开局就从两端删掉 6、12、20 张，照常打。和随便删差不多张数的比（headstart 打过）。
- 照真实牌局走：普通开局，什么都不送，只用固定规则改掉网络的几个选择，一档比一档多：
  只换目标：什么时候拿、什么时候用都由它自己定，只是倒吊人改成专删两端，死神优先盖掉两端的牌；
  倒吊人优先：再加上包里有倒吊人、它自己又不是要拿正义、死神、战车时，改拿倒吊人；货架上的，买完还剩 25 元以上就买。手里有两张两端的牌就用；
  死神也优先：再加上死神也这样拿，手里有强牌可抄就用。
规则很笨，网络也没有跟着练，所以量到的是下限。
"""

import argparse
import multiprocessing
import pickle

import numpy as np
import torch

from .. import evaluate, shopnet, tarot
from ..crew import TAROT_COLS, Crew, drive
from ..decks import PLAIN
from ..encoding import DEVICE, FIELDS, HIDDEN, PAD, TAROTS, Raw, T, const, width
from ..plans import NAMES
from ..replay import goods, network, store
from ..shopnet import FRESH, KINDS, MONEY, NEW_KINDS
from ..splits import CONFIRM7
from ..tarot import CHANGE, _num, by_width, decide, options
from ..text import table
from .confirm import interval
from .confirm_plans import OLD, RUNS, cases, load, play_out
from .headstart import OUT, moved
from .headstart import gather as gifts

FREE = NAMES[0]
GAMES, GIFT, CUTS = 1024, 384, (6, 12, 20)
ARMS = ("只换目标", "倒吊人优先", "死神也优先")
SPARE = {2: 3, 13: 3, 14: 3, 3: 2, 12: 2, 4: 1, 11: 1}  # 点数 → 十种顺子里比 5 到 10 少用得上几种
MAN, DEATH, KEEP = T["c_hanged_man"], T["c_death"], ("c_justice", "c_death", "c_chariot")


def cut(rng, n):
    """从两端删掉 n 张，先删用处最少的，同样少的随机挑。"""
    order = sorted(rng.permutation(52).tolist(), key=lambda i: -SPARE.get(PLAIN[i][1], 0))
    return [c for i, c in enumerate(PLAIN) if i not in set(order[:n])]


def _spare():
    """牌的编号 → 有多该删。强化过的、有版本或蜡封的不删。"""
    _, rank, enhancement, edition, seal, *_ = np.unravel_index(np.arange(HIDDEN), [len(f) for f in FIELDS])
    plain = (enhancement == 0) & (edition == 0) & (seal == 0)
    return const(np.concatenate([np.where(plain, [SPARE.get(r + 2, 0) for r in rank], -9), np.full(PAD + 1 - HIDDEN, -9)]), torch.float32)


ODD = _spare()


@torch.no_grad()
def search(net, raw, cards, heat=0.0, held=True, pairs=None):
    """tarot.search，只是倒吊人专挑两端的，死神在价值差不多时优先盖掉两端的。量的时候还只会往后看一步，所以不管 pairs。"""
    parts = by_width(raw)
    if len(parts) > 1 or width(parts[0][1].cards) < width(raw.cards):
        aim, gain = torch.full(cards.shape, -1, device=DEVICE), torch.zeros(cards.shape, device=DEVICE)
        for i, part in parts:
            aim[i], gain[i] = search(net, part, cards[i], heat, held)
        return aim, gain
    w = width(raw.cards)
    ok, raw = tarot.allowed(raw.cards[:, :w], cards, _num(raw, "forced")), tarot.settled(raw)
    row, k, aim = ok.nonzero().unbind(1)
    gain = torch.full(ok.shape, -1e9, device=DEVICE)
    value = tarot.worth(net, tarot.join(tarot.apply(tarot.rows(raw, row), cards[row, k], aim, held), raw))
    gain[row, k, aim] = value[: len(row)] - value[len(row) :][row]
    lean = (ODD[raw.cards[:, :w].long()] @ CHANGE[: ok.shape[-1], :w].float().T)[:, None] * ((cards == MAN) * 10.0 + (cards == DEATH) * 0.01)[..., None]
    best, can = (gain + lean).argmax(-1), ok.any(-1)
    return torch.where(can, best, -1), torch.where(can, gain.gather(-1, best[..., None])[..., 0], 0.0)


def prefer(x, act, first):
    """商店：first 是每局优先拿哪几种（局 × 塔罗牌）。包里有、它自己又不是要拿更好的，就改拿；货架上的，买完还剩 25 元以上才买；拿到手不卖。"""
    kinds, keep = x.item[..., TAROT_COLS], torch.tensor([float(t in KEEP) for t in TAROTS], device=act.device)
    mine = (kinds * first[:, None]).sum(-1) > 0
    does = lambda at: x.valid & (x.item[..., at] > 0)
    chosen = kinds.gather(1, act[:, None, None].expand(-1, 1, kinds.shape[-1]))[:, 0]
    pick = mine & does(KINDS["pick"]) & ((chosen @ keep) == 0)[:, None]
    shelf = mine & does(FRESH + 1 + NEW_KINDS["buy_card"]) & (x.item[..., MONEY.start + 2] >= 1)
    act = torch.where((take := pick | shelf).any(1), take.long().argmax(1), act)
    sold = (mine & does(FRESH + 1 + NEW_KINDS["sell"])).gather(1, act[:, None])[:, 0]
    return torch.where(sold, does(KINDS["leave_shop"]).long().argmax(1), act)


def at_once(x, kind, first):
    """战斗：手里有两张以上两端的牌，优先的那几种就用掉。"""
    held = options(Raw(x.cards.long(), x.nums))
    ends = (ODD[x.cards[:, : width(x.cards)].long()] > 0).sum(1) >= 2
    go = x.can_use & (held >= 0) & first.gather(1, held.clamp(min=0)).bool() & ends[:, None]
    return torch.where(go.any(1), 2 + go.long().argmax(1), kind)


@torch.no_grad()
def walk(seed, games=GAMES):
    """一次训练：{"gift": {删几张: 走到第几个盲注}, 名目: {stage, moved}}。"""
    roots, name = CONFIRM7[seed % 4 * 2 * 2048 :][:2048], cases(seed)[f"{OLD}·{FREE}"][0]
    some = min(games, GIFT)
    _, stage, _ = play_out(name, 0, [*roots[:some]] * len(CUTS), decks=[cut(np.random.default_rng((r, 13)), n) for n in CUTS for r in roots[:some]])
    out = {"gift": {n: stage[i * some : (i + 1) * some] for i, n in enumerate(CUTS)}}
    play, shop, stock = network(name), store(name, raw=True), goods(name)
    first = torch.zeros(len(ARMS) * games, len(TAROTS), device=DEVICE)
    first[games:, MAN], first[2 * games :, DEATH] = 1, 1
    old = shopnet.search, evaluate.search
    shopnet.search = evaluate.search = search
    try:
        crew = Crew(stock, 8, 8)
        crew.start([(r,) for r in [*roots[:games]] * len(ARMS)])
        of = lambda ids: first[torch.as_tensor(ids, device=DEVICE)]

        def fight(x, ids):
            kind, pick = decide(x, play).greedy()
            return at_once(x, kind, of(ids)), pick

        drive(play, shop, crew, lambda x, ids: prefer(x, shop(x).logp.argmax(1), of(ids)), fight)
        done, logs = crew.results(), crew.logs()
        crew.close()
    finally:
        shopnet.search, evaluate.search = old
    with multiprocessing.get_context("fork").Pool(8) as pool:
        for i, arm in enumerate(ARMS):
            at = range(i * games, (i + 1) * games)
            out[arm] = {"stage": np.array([done[j]["stage"] for j in at]), "moved": pool.map(moved, [(roots[j % games], logs[j]) for j in at], chunksize=16)}
    return out


def gather(seeds=RUNS):
    return [pickle.loads((OUT / f"ends-{s}.pkl").read_bytes()) for s in seeds]


def tell(found, seeds=RUNS):
    say = lambda x: "{:+.2f}（{:+.2f} 到 {:+.2f}）".format(*interval(x)).replace("-", "−") if len(x) > 1 else f"{x[0]:+.2f}"
    base = [load(s, f"{OLD}·{FREE}") for s in seeds]
    far = lambda x: (x // 3).mean()
    rows = [[f"开局从两端删 {n} 张", say(np.array([far(x["gift"][n]) - far(b[: len(x["gift"][n])]) for x, b in zip(found, base)]))] for n in CUTS]
    if len(seeds) == len(RUNS):
        got = gifts(seeds)
        rows += [[f"开局随便删 {round(20 * s)} 张", say(got[3, s, False][0] - got[3, 0, False][0])] for s in (0.3, 0.6, 0.9)]
    yield "白送", table(["", "比原样开局多过几个底注"], rows)
    rows, count = [], lambda x, key, what: np.mean([sum(n[key, what] for _, n in g[x]["moved"]) / len(g[x]["moved"]) for g in found])
    for arm in ARMS:
        n = len(found[0][arm]["stage"])
        rows.append([arm, *(f"{count(arm, k, 'used'):.2f}" for k in ("c_hanged_man", "c_death")), f"{np.mean([np.mean([s for s, _ in g[arm]['moved']]) for g in found]):.0%}",
                     f"{np.mean([far(g[arm]['stage']) for g in found]):.2f}", say(np.array([far(g[arm]["stage"]) - far(b[:n]) for g, b in zip(found, base)])),
                     f"{np.mean([(g[arm]['stage'] == 24).mean() for g in found]):.1%} / {np.mean([(b[:n] == 24).mean() for b in base]):.1%}"])  # fmt: skip
    yield "普通开局，用规则改掉几个选择", table(["", "每局用几张倒吊人", "几张死神", "打完时 6 到 10 占几成", "平均过几个底注", "比它自己打多过几个", "通关：规则 / 它自己"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["walk", "tell"])
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--games", type=int, default=GAMES)
    args = parser.parse_args()
    if args.what == "tell":
        for title, lines in tell(gather(args.seeds or RUNS), args.seeds or list(RUNS)):
            print(f"\n{title}\n" + "\n".join(lines))
        return
    for seed in args.seeds:
        x = walk(seed, args.games)
        if args.games == GAMES:
            (OUT / f"ends-{seed}.pkl").write_bytes(pickle.dumps(x))
        print(f"训练 {seed}：" + "；".join(f"两端删 {n} 张 {(s // 3).mean():.2f}" for n, s in x["gift"].items()) + "；" + "；".join(f"{a} {(x[a]['stage'] // 3).mean():.2f}" for a in ARMS), flush=True)


if __name__ == "__main__":
    main()
