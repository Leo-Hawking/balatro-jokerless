"""三个策略的票：各自怎么打，在哪些决定上想的不一样，投票的好处来自商店还是出牌。只评估，不训练。

    python -m training.studies.ballots play shop 111 112 113    # 只有商店投票，出牌用那次训练自己的网络。打的是 vote 用过的那几批开局，每批 2,048 局
    python -m training.studies.ballots play fight 111 112 113   # 反过来，只有出牌投票，商店用自己的
    python -m training.studies.ballots play cross 111 112 113   # 每个策略再打另外两次训练的开局，凑成三个策略打同样的 6,144 个开局
    python -m training.studies.ballots note                     # 由投票来打，每个局面记下三个策略各最想做什么、有多想做，存成 note.npz。约 5 分钟
    python -m training.studies.ballots examples                 # 举几个真实的局面，三个策略各给多少概率，给报告画图
    python -m training.studies.ballots                          # 只读存好的结果，打印汇总

都用现在的曲线练出来的三个策略（confirm_curve 的 111、112、113）。
"""

import argparse
import gzip
import json
import pickle

import numpy as np
import torch
from balatro_rl import Env

from .. import vote
from ..ante_two import DATA
from ..crew import Crew, drive
from ..encoding import FIELDS, GRID, HIDDEN, NUMS, PAD, PICKS, SLOTS, TAROTS, WIDE, encode, width
from ..models import what
from ..replay import GHOST_NAME, HAND, TAROT_NAME, full_card, goods, item_of, network, store
from ..runner import PLANET_HAND
from ..shopnet import ANTE_COLS, CARDS, FRESH, GHOST_COLS, KINDS, LAST, LAST_KINDS, NEW_KINDS, OLD_ITEM_F, visit
from ..splits import DEV_PILOT
from ..tarot import decide, options, pack
from ..text import table
from ..vote import Vote
from . import confirm_curve
from .confirm import interval
from .confirm_full import cleared
from .confirm_plans import play_out
from .journey import ANTES

OUT, GAMES = DATA / "ballots", 2048
RUNS = {s: confirm_curve.cases(s)[confirm_curve.PLAIN] for s in confirm_curve.RUNS}
ACTS = [*KINDS, *NEW_KINDS, *LAST_KINDS]  # 商店里一个选项是在做什么
SITUATIONS = ("货架前", "天体包", "塔罗包", "幻灵包", "标准包", "选盲注")


def openings(s):
    return confirm_curve.openings(s)[:GAMES]


def play(mode, seeds):
    OUT.mkdir(exist_ok=True)
    for s in seeds:
        jobs = {f"cross-{s}-{t}": openings(t) for t in RUNS if t != s} if mode == "cross" else {f"{mode}-{s}": openings(s)}
        jobs = {name: roots for name, roots in jobs.items() if not (OUT / f"{name}.npz").exists()}
        if not jobs:
            continue
        nets = network(RUNS[s]), store(RUNS[s], raw=True)
        if mode == "shop":
            nets = nets[0], Vote([store(r, raw=True) for r in RUNS.values()]).eval()
        elif mode == "fight":
            nets = Vote([network(r) for r in RUNS.values()]).eval(), nets[1]
        logs, stage, _ = play_out(RUNS[s], 0, [r for roots in jobs.values() for r in roots], nets=nets)
        for i, (name, roots) in enumerate(jobs.items()):
            mine, at = logs[i * GAMES : (i + 1) * GAMES], stage[i * GAMES : (i + 1) * GAMES]
            (OUT / f"{name}-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(mine), 4))
            np.savez_compressed(OUT / f"{name}.npz", root=np.array(roots), stage=at)
            print(f"{name}：" + " ".join(f"{p:.1%}" for p in cleared(at)[:-1]) + f"，平均过 {cleared(at)[-1]:.2f} 个底注", flush=True)


def situation(item, valid):
    """商店网络的一行输入 → 在哪一步（SITUATIONS 的下标）。"""
    x = item * valid[..., None]
    has = lambda cols: (x[..., cols] > 0).flatten(1).any(1)
    pick = x[..., KINDS["pick"]] > 0
    planet = (pick & (x[..., len(KINDS) : OLD_ITEM_F - 6] > 0).any(-1)).any(1)
    tarot = (pick & (x[..., FRESH + 1 + len(NEW_KINDS) : FRESH + 1 + len(NEW_KINDS) + 22] > 0).any(-1)).any(1)
    ghost, card = (pick & (x[..., GHOST_COLS] > 0).any(-1)).any(1), (pick & (x[..., CARDS.stop - 1] > 0)).any(1)
    door = has(slice(LAST.start + LAST_KINDS["play_blind"], LAST.start + LAST_KINDS["reroll_boss"] + 1))
    out = torch.zeros(len(x), dtype=torch.long, device=x.device)
    for i, on in ((1, planet), (4, card), (2, tarot), (3, ghost), (5, door)):
        out[on] = i
    return out


@torch.no_grad()
def note(games=512, workers=4):
    """投票打 games 局调试开局。每个有得选的局面记一行：
    商店：底注、哪一步、三个策略和投票各选第几格（4 列）、各是在做什么（4 列）、三个策略给这四个选择的概率（3 × 4 列）、三个策略估还能过到平均第几个底注（3 列）
    出牌：底注、第几个盲注、还剩几次弃牌和出牌、四个选择各是出牌 / 弃牌 / 用塔罗、第几种选法、选的是哪几张（掩码）、是什么牌型、概率、估价、手里的 12 张"""
    plays, shops, stock = [network(r) for r in RUNS.values()], [store(r, raw=True) for r in RUNS.values()], goods(RUNS[111])
    both, crew, seen = Vote(plays).eval(), Crew(stock, 8, workers), {"shop": [], "play": []}
    crew.start([(r, None, 1.0, 0, stock) for r in DEV_PILOT[:games]])
    far = lambda outs: torch.stack([o.view.chance[:, :8].sum(1) for o in outs], 1)

    def buy(x, ids):
        outs = [net(x) for net in shops]
        logp = torch.stack([o.logp for o in outs], 1)
        acts = torch.stack([*(o.logp.argmax(1) for o in outs), logp.mean(1).argmax(1)], 1)
        cols = [KINDS[k] for k in KINDS] + [FRESH + 1 + i for i in range(len(NEW_KINDS))] + [LAST.start + i for i in range(len(LAST_KINDS))]
        does = x.item[..., cols].argmax(-1).gather(1, acts)
        odds = logp.exp().gather(2, acts[:, None].expand(-1, 3, -1)).flatten(1)
        ok = x.valid.sum(1) > 1
        rows = torch.cat([x.glob[:, ANTE_COLS].argmax(1, keepdim=True) + 1.0, situation(x.item, x.valid)[:, None], acts, does, odds, far(outs)], 1)
        seen["shop"].append(torch.cat([torch.as_tensor(ids, device=rows.device)[:, None], rows], 1)[ok].double().cpu())
        return acts[:, 3]

    def fight(x, ids):
        outs = [decide(x, net) for net in plays]
        mean = decide(x, both)
        picks = [torch.stack(o.greedy(), 1) for o in (*outs, mean)]
        kind, sub = (torch.stack([p[:, i] for p in picks], 1) for i in range(2))
        masks, hands = GRID[WIDE].masks[sub], torch.zeros_like(sub)  # 选法按掩码升序排，手牌多几张时前面的编号不变
        for i, part in x.parts():
            row = slice(None) if i is None else i
            kinds = part.open().kind
            hands[row] = kinds.gather(1, sub[row].clamp(max=kinds.shape[1] - 1)).long()
        chance = torch.stack([o.top().exp().gather(1, kind) * torch.where(kind < 2, o.sub.exp()[torch.arange(len(kind), device=kind.device)[:, None], kind.clamp(max=1), sub], 1.0) for o in outs], 1)
        hand = torch.full((len(kind), WIDE), PAD, device=kind.device)
        hand[:, : width(x.cards)] = x.cards[:, : width(x.cards)]
        ante = x.nums[:, NUMS.index("ante")].clamp(1, 8)[:, None]
        rows = torch.cat([ante, x.nums[:, NUMS.index("slot")][:, None], x.nums[:, NUMS.index("discards")][:, None], x.nums[:, NUMS.index("hands")][:, None], kind, sub, masks, hands, chance.flatten(1), far(outs), hand], 1)
        seen["play"].append(torch.cat([torch.as_tensor(ids, device=rows.device)[:, None], rows], 1).double().cpu())
        return mean.greedy()

    drive(both, None, crew, buy, fight)
    done = crew.results()
    crew.close()
    np.savez_compressed(OUT / "note.npz", stage=np.array([done[i]["stage"] for i in range(games)]), **{k: torch.cat(v).numpy() for k, v in seen.items()})
    print({k: len(torch.cat(v)) for k, v in seen.items()})


def called(obs, a):
    """商店里一个动作的中文名字。"""
    from ..reporting.report_plans_text import TICKET
    from .skips import NAMES as TAGS

    if a[0] in ("buy_voucher", "skip_blind", "play_blind", "reroll", "leave_shop", "skip_pack", "reroll_boss"):
        return {"buy_voucher": lambda: f"买优惠券：{TICKET[obs['shop_vouchers'][a[1]][0]]}", "skip_blind": lambda: f"跳过，拿{TAGS[obs['skip_tags'][SLOTS[obs['next_blind']]]]}标签", "play_blind": lambda: "打这个盲注",
                "reroll": lambda: f"刷新货架（{obs['reroll_cost']} 元）", "leave_shop": lambda: "离店", "skip_pack": lambda: "都不要", "reroll_boss": lambda: "重抽 Boss"}[a[0]]()  # fmt: skip
    x = item_of(obs, a)
    if a[0] == "open_pack":
        kind, size = x.split("_")[1:3]
        return "开" + {"normal": "", "jumbo": "大号", "mega": "特大"}[size] + {"celestial": "天体包", "arcana": "塔罗包", "standard": "标准包", "spectral": "幻灵包"}[kind]
    name = full_card(x) if isinstance(x, tuple) else f"{HAND.get(PLANET_HAND[x], '黑洞')}的星球牌" if x in PLANET_HAND else (TAROT_NAME | GHOST_NAME)[x].split("（")[0]
    return {"buy_card": "买下留着：", "buy_and_use": "买下就用：", "use": "用掉", "sell": "卖掉", "pick": "拿"}[a[0]] + name


class Panel:
    """几个策略坐在一起：一个局面问它们各给每种做法多少概率。runs 是运行名。"""

    def __init__(self, runs):
        self.plays, self.shops, self.stock = [network(r) for r in runs], [store(r, raw=True) for r in runs], goods(runs[0])
        self.both = Vote(self.plays).eval()
        self.hidden = lambda j: "暗牌"  # 手里第 j 张是暗牌时怎么写

    @torch.no_grad()
    def ask(self, o, env):
        """返回 (各种做法的对数概率，策略 × 做法；做法编号 → 名字的函数；游戏动作 → 做法编号的函数)。"""
        if o["phase"] == "hand":
            raw = encode([o])
            x = pack(raw)
            logp = torch.stack([decide(x, net).joint()[0] for net in self.plays])
            kind, sub = (v.tolist() for v in what(torch.arange(logp.shape[1], device=logp.device)))
            place, held = {k: i for i, k in enumerate(zip(kind, sub))}, [TAROTS[i] if i >= 0 else None for i in options(raw)[0].tolist()]
            cards = lambda i: " ".join(full_card(c) if c else self.hidden(j) for j, c in enumerate(o["hand"]) if PICKS[sub[i]] >> j & 1)
            name = lambda i: f"用{TAROT_NAME[held[kind[i] - 2]].split('（')[0]}" if kind[i] > 1 else ("出 ", "弃 ")[kind[i]] + cards(i)
            at = lambda a: next(i for i, k in enumerate(kind) if k == 2 + held.index(o["consumables"][a[1]][0])) if a[0] == "use" else place[int(a[0] == "discard"), PICKS.index(a[1])]
            return logp, name, at
        slots, x = visit(self.both, [o], [env], self.stock)
        return torch.stack([net(x).logp[0] for net in self.shops]), lambda i: called(o, slots[0][i]), slots[0].index


def rows(logp, name, first=()):
    """挑几种做法列出来：first 里的，平均以后最高的两种，每个策略最想做的。一行是 [名字, 每个策略给多少, 平均以后多少]，按平均从高到低。"""
    mean = logp.mean(0)
    soft, some = mean.softmax(0), dict.fromkeys([*first, *mean.topk(2).indices.tolist(), *logp.argmax(1).tolist()])
    return sorted(([name(i), logp[:, i].exp().tolist(), float(soft[i])] for i in some if soft[i] > 0 or logp[:, i].max() > -9), key=lambda r: -r[2])


PICKED = ((0, 24), (0, 133), (0, 30))  # 报告里举的例子：投票打的第几局、第几步


def examples():
    """举几个真实的局面：三个策略各想做什么、平均以后是哪个。存成 examples.json。局面取自投票打的训练 111 那批开局。"""
    panel, out = Panel([*RUNS.values()]), []
    roots, logs = np.load(vote.OUT / "plain" / "111.npz")["root"], pickle.loads(gzip.decompress((vote.OUT / "plain" / "111-logs.pkl.gz").read_bytes()))
    for g, step in PICKED:
        env = Env(int(roots[g]))
        for action in logs[g][:step]:
            env.step(action)
        o = env.observe()
        logp, name, _ = panel.ask(o, env)
        out.append({"ante": o["ante"], "blind": o["next_blind"], "phase": o["phase"], "money": o["dollars"], "hand": [full_card(c) for c in o["hand"] if c], "need": o["target"] - o["chips"], "hands": o["hands_left"], "discards": o["discards_left"], "rows": rows(logp, name)})
        print(json.dumps(out[-1], ensure_ascii=False))
    (OUT / "examples.json").write_text(json.dumps(out, ensure_ascii=False))


def kinds(rows):
    """每行有几种不同的值。"""
    x = np.sort(rows, 1)
    return 1 + (x[:, 1:] != x[:, :-1]).sum(1)


def chosen(play, loose=False):
    """记票里出牌的那张表 → 三个策略和投票各打的是哪一种，一行四个数，相同就是同一种。loose 时只看出还是弃、选了哪些点数，同点数的牌换一张不算不同。"""
    kind, sub, mask = (play[:, i : i + 4].astype(np.int64) for i in (5, 9, 13))
    if not loose:
        return np.where(kind < 2, kind * 1000 + sub, kind * 1000)
    cards = play[:, 36:].astype(np.int64)  # 最多看几张手牌，以记票的时候为准：早先的记录是 12 张
    rank = np.where(cards < HIDDEN, np.unravel_index(np.where(cards < HIDDEN, cards, 0), [len(f) for f in FIELDS])[1], 20)
    on = mask[..., None] >> np.arange(cards.shape[1]) & 1 == 1
    some = np.sort(np.where(on, rank[:, None], 99), 2)[..., :5]  # 最多选 5 张
    return np.where(kind < 2, kind * 10**10 + (some * 100 ** np.arange(5)).sum(2), -kind)


def load(name):
    return np.load(OUT / f"{name}.npz")["stage"]


def alone(s, t=None):
    """第 s 次训练的策略打第 t 次训练那批开局的结果。"""
    return confirm_curve.load(s, confirm_curve.PLAIN)[:GAMES] if t in (None, s) else load(f"cross-{s}-{t}")


def pooled(s):
    return np.load(vote.OUT / "plain" / f"{s}.npz")["stage"]


def gather():
    """{谁投票: 每批开局一行，过各底注的比例和平均过几个}。"""
    return {
        "都不投": np.array([cleared(alone(s)) for s in RUNS]), "只有商店投票": np.array([cleared(load(f"shop-{s}")) for s in RUNS]),
        "只有出牌投票": np.array([cleared(load(f"fight-{s}")) for s in RUNS]), "都投": np.array([cleared(pooled(s)) for s in RUNS]),
    }  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=["play", "note", "examples"])
    parser.add_argument("mode", nargs="?", choices=["shop", "fight", "cross"])
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    if args.what == "play":
        return play(args.mode, args.seeds or list(RUNS))
    if args.what == "note":
        return note()
    if args.what == "examples":
        return examples()
    show = lambda x, sign="": [*("{:{s}.1%} [{:{s}.1%}, {:{s}.1%}]".format(*interval(c), s=sign) for c in x.T[:-1]), "{:{s}.2f} [{:{s}.2f}, {:{s}.2f}]".format(*interval(x[:, -1]), s=sign)]
    got = gather()
    print("\n".join(table(["", *(f"过第 {a} 底注" for a in ANTES), "平均过几个"], [[k, *show(x)] for k, x in got.items()] + [[f"{k} 减都不投", *show(x - got["都不投"], "+")] for k, x in list(got.items())[1:]])))
    for s in RUNS:
        print(f"策略 {s} 打三批开局：" + "，".join(f"{t} 的 {(alone(s, t) == 24).mean():.1%} / {(alone(s, t) // 3).mean():.2f}" for t in RUNS))


if __name__ == "__main__":
    main()
