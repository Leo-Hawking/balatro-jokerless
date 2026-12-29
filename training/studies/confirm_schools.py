"""流派分开练、Boss 专项练习、再合起来：确认实验。

    python -m training.studies.confirm_schools play base main flush same join   # 三次训练各打自己的开局，名目见 nets_of；--seeds 只打其中几次。打过的跳过
    python -m training.studies.confirm_schools leads         # 先做这一步：换流派要多估多少才换
    python -m training.studies.confirm_schools exam          # 考场：条件已经成立的半路局面，几个流派和合起来的策略各打一遍
    python -m training.studies.confirm_schools bosses        # 同样的家底换上不同的 Boss，练之前和练之后各能过多少
    python -m training.studies.confirm_schools turns         # 合起来以后每一步听了哪个流派的，用调试开局
    python -m training.studies.confirm_schools               # 只读存好的结果，打印汇总

以下约定写在正式训练结束之前。

三次独立训练都从同一个起点出发（STEM，把三个策略的投票教给一个网络得来的），每次训练分三份，各练 UPDATES 次更新：
- main   主力流派：什么星球牌都给，另外加 Boss 专项练习（从 Boss 门口、从底注开头各练一批，难的 Boss 多练），学习率 0.001；
- flush  同花流：不给土星（升顺子的），另外从适合同花的半路局面接着打，学习率 0.002；
- same   同点数流（三条、葫芦、四条）：不给土星和木星，另外从“有一张超强的牌、已经抄了几份”的局面接着打，学习率 0.002。
join 是合起来：每一步，三个流派各估一次自己走下去的机会，照估得最高的那个来（schools.Router）。换流派要多估多少（lead）用调试开局定，见 leads，定好再打这里的开局。

开局是 CONFIRM10，没有用过。三次训练各占三分之一，单个策略打前 4,096 局（后来为了按时交报告，只打了前 3,072 局；同花流、同点数流、取平均和投票的打其中 1,024 局）。区间按三次训练配对，取“训练之间的差别”和“牌局的运气”里宽的那个。
- Boss 练习有没有用：main 减 base，主要看通关率；再看换 Boss 的考场里，每种 Boss 各多过几个百分点。
- 合起来有没有用：join 减 main。你提的标准是合起来要比每个流派都强，所以 join 减 flush、join 减 same 也报。
- 三份合成一个（mean：同一个起点练出来的三份参数取平均）比单份强多少；vote 是三次训练的 main 一起投票（要算三遍网络），看取平均丢了多少；join-vote 是三次训练各自合好流派再投票（要算九遍）。
"""

import argparse
import gzip
import pickle
import re

import numpy as np
import torch
from torch.utils._pytree import tree_map

from ..ante_two import DATA
from ..crew import Crew, contest, drive
from ..encoding import NUMS
from ..pool import FINAL, HARD, Pool
from ..replay import goods
from ..schools import joined, pair
from ..shopnet import ANTE_COLS
from ..splits import CONFIRM10, DEV_PILOT, dev_branch
from ..tarot import decide
from ..text import table
from ..vote import Vote
from .confirm import interval
from .confirm_full import cleared
from .confirm_plans import play_out
from .journey import ANTES

OUT, GAMES, EACH = DATA / "confirm10", 4096, len(CONFIRM10) // 3
PARTS, SCHOOL_TAGS = (1, 2, 3), ("main", "flush", "same")


def stem():
    """这一阶段的起点，写在 stem.txt 里。"""
    return (OUT / "stem.txt").read_text().strip()


def run_name(part, tag):
    """第 part 次训练里 tag 这一份的运行名。训练种子：main 131–133，flush 141–143，same 151–153。"""
    seed = {"main": 130, "flush": 140, "same": 150}[tag] + part
    return f"T8-T8{re.findall(r'-s([0-9]+)', stem())[-1]}-s{seed}-{tag}"


def mean_name(tag):
    """三次训练的参数取平均以后的运行名，由 vote.merge 存好。"""
    return re.sub(r"-s[0-9]+-", "-mean-", run_name(1, tag))


def openings(part):
    return CONFIRM10[(part - 1) * EACH :][:EACH]


def nets_of(name, part):
    """名目 → 一对网络。带 mean 的是三次训练的参数取平均。"""
    who = lambda tag: mean_name(tag) if name.endswith("mean") else run_name(part, tag)
    kind = name.split("-")[0]
    if kind == "base":
        return pair(stem())
    if kind == "vote":
        return pair([run_name(p, "main") for p in PARTS])
    if name == "join-vote":
        return tuple(Vote(xs).eval() for xs in zip(*(nets_of("join", p) for p in PARTS)))
    if kind == "join":
        return joined({tag: who(tag) for tag in SCHOOL_TAGS}, float((OUT / "lead.txt").read_text()))
    return pair(who(kind), kind)


def path(name, part, tail=".npz"):
    return OUT / f"{name}-{part}{tail}"


def play(name, part, games=GAMES):
    if path(name, part).exists():
        return
    OUT.mkdir(exist_ok=True)
    roots = [*openings(part)[:games]]
    logs, stage, _ = play_out(stem(), 0, roots, nets=nets_of(name, part))
    path(name, part, "-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))
    np.savez_compressed(path(name, part), root=np.array(roots), stage=stage)
    print(f"{name} 第 {part} 次：" + " ".join(f"{p:.1%}" for p in cleared(stage)[:-1]) + f"，平均过 {cleared(stage)[-1]:.2f} 个底注", flush=True)


def leads(options=(0.0, 0.02, 0.05), games=768):
    """换流派要多估多少才换：在调试开局上比几种，每次训练各打一批。只打一遍就定，写进 lead.txt。"""
    roots, got = [*DEV_PILOT][: 3 * games], {}
    for part in PARTS:
        for lead in options:
            nets = joined({tag: run_name(part, tag) for tag in SCHOOL_TAGS}, lead)
            got.setdefault(lead, []).append(play_out(stem(), 0, roots[(part - 1) * games :][:games], nets=nets)[1])
            print(f"第 {part} 次，lead {lead}：平均过 {(got[lead][-1] // 3).mean():.2f}，通关 {(got[lead][-1] == 24).mean():.1%}", flush=True)
    best = max(options, key=lambda k: np.mean([(x == 24).mean() + (x // 3).mean() / 20 for x in got[k]]))
    (OUT / "lead.txt").write_text(f"{best}\n")
    print(f"定为 {best}：" + "，".join(f"{k} 通关 {np.mean([(x == 24).mean() for x in v]):.1%}" for k, v in got.items()))


# ---------------------------------------------------------------- 考场：条件已经成立的局面


def exam_starts(part, kind, n):
    """考场的第 n 个以内的局面，每次训练、每个名目固定同一批。"""
    pool = Pool(110 + part, goods(stem()))
    return [pool.start(kind, np.random.default_rng((part, i, 77)), dev_branch(40_000_000 + part * 1_000_000 + {"flush": 0, "strong": 100_000, "same": 200_000, "blue": 300_000}[kind] + i)) for i in range(n)]


def exam(names=("base", "main", "flush", "same", "join"), kinds=("flush", "strong", "same", "blue"), n=768):
    """四类局面：适合同花的、有超强牌的、真的牌局里适合同点数的、多了几张蓝封的。每个策略从同样的局面打到底，另外记下每个过了的盲注平均留住几张蓝封。"""
    OUT.mkdir(exist_ok=True)
    for part in PARTS:
        crew, starts = None, {}
        for name in names:
            f = OUT / f"exam-{name}-{part}.npz"
            if f.exists():
                continue
            nets, crew = nets_of(name, part), crew or Crew(goods(stem()), 8, 6)
            starts = starts or {k: exam_starts(part, k, n) for k in kinds}
            got = {}
            for k in kinds:
                got[k] = contest(*nets, crew, range(n), starts[k])["stage"]
                got[f"{k}-kept"] = np.array([r["blue"] for _, r in sorted(crew.results().items())])
            np.savez_compressed(f, **got)
            print(f"考场 第 {part} 次 {name}：" + "，".join(f"{k} 通关 {(s == 24).mean():.1%} 平均过 {(s // 3).mean():.2f}" for k, s in got.items() if k in kinds), flush=True)
        if crew:
            crew.close()


@torch.no_grad()
def bosses(names=("base", "main"), doors=360, repeats=2):
    """同样的局面换上不同的 Boss 打到这个底注结束。door 是从 Boss 门口开打，只看手法；ante 是从底注的第一家店开始就知道，手法和准备都算，另外记下进门时槽里囤了几张。"""
    kinds = [b for b in HARD if b not in FINAL] + ["bl_tooth"]
    for part in PARTS:
        pool, crew = Pool(110 + part, goods(stem())), None
        for name in names:
            f = OUT / f"bosses-{name}-{part}.npz"
            if f.exists():
                continue
            (play_, shop), crew, got = nets_of(name, part), crew or Crew(goods(stem()), 8, 6), {}
            for kind in ("door", "ante"):
                rng, n = np.random.default_rng((part, 78, kind == "ante")), doors if kind == "door" else doors // 2
                spots = [pool.pick(kind, rng, (5, 6, 7)) for _ in range(n)]  # 巨蟒要到第 5 底注才有，都从那里取，几种 Boss 才比得起来
                jobs = [((root, None, 1.0, 0, pool.goods), log, dev_branch(44_000_000 + part * 1_000_000 + 10 * i + r), None, b, a) for i, (root, log, a) in enumerate(spots) for b in kinds for r in range(repeats)]
                won, held = [], []
                for i in range(0, len(jobs), 6144):
                    some = jobs[i : i + 6144]
                    crew.start(some)
                    drive(play_, shop, crew, lambda x, _: shop(x).logp.argmax(1), lambda x, _: decide(x, play_).greedy())
                    done = crew.results()
                    won += [done[j]["stage"] >= 3 * x[5] for j, x in enumerate(some)]
                    held += [done[j]["held"] for j in range(len(some))]
                got[kind], got[f"{kind}-held"] = (np.array(x).reshape(len(spots), len(kinds), repeats) for x in (won, held))
            np.savez_compressed(f, kinds=np.array(kinds), **got)
            print(f"换 Boss 第 {part} 次 {name}：" + "，".join(f"{b[3:]} {got['door'][:, j].mean():.0%}/{got['ante'][:, j].mean():.0%}" for j, b in enumerate(kinds)), flush=True)
        if crew:
            crew.close()


@torch.no_grad()
def turns(games=512):
    """合起来以后，每一步听了谁的。用调试开局，每次训练一批，存成 turns-{part}.npz：每行是 (第几局, 0 出牌 1 商店, 第几底注, 听了第几个流派)，另有每局走到第几个盲注。"""
    for part in PARTS:
        if path("turns", part).exists():
            continue
        play_, shop = nets_of("join", part)
        crew, roots, seen = Crew(goods(stem()), 8, 6), [*DEV_PILOT][(part - 1) * games :][:games], []

        def pick(side, lead, outs, ante, ids):
            """和 Router 一样挑，只是把挑了谁记下来。"""
            worth = torch.stack([o.value for o in outs])
            worth[1:] -= lead
            who = worth.argmax(0)
            seen.append(np.stack([ids, np.full(len(ids), side), ante.cpu().numpy(), who.cpu().numpy()], 1).astype(int))
            row = torch.arange(len(who), device=who.device)
            return tree_map(lambda *xs: None if xs[0] is None else torch.stack(xs)[who, row], *outs)

        buy = lambda x, ids: pick(1, shop.lead, [n(x) for n in shop.nets], x.glob[:, ANTE_COLS].argmax(1) + 1, ids).logp.argmax(1)
        fight = lambda x, ids: pick(0, play_.lead, [decide(x, n) for n in play_.nets], x.nums[:, NUMS.index("ante")].clamp(1, 8), ids).greedy()
        crew.start([(r, None, 1.0, 0, goods(stem())) for r in roots])
        drive(play_, None, crew, buy, fight)
        stage = np.array([r["stage"] for _, r in sorted(crew.results().items())])
        crew.close()
        x = np.concatenate(seen)
        np.savez_compressed(path("turns", part), x=x, stage=stage, root=np.array(roots))
        share = lambda m: " ".join(f"{(x[m, 3] == k).mean():.0%}" for k in range(len(SCHOOL_TAGS)))
        print(f"第 {part} 次，听了谁的（{'、'.join(SCHOOL_TAGS)}）：" + "；".join(f"第 {a} 底注 {share(x[:, 2] == a)}" for a in ANTES if (x[:, 2] == a).any()) + f"。通关 {(stage == 24).mean():.1%}", flush=True)


# ---------------------------------------------------------------- 汇总


def stage(name, part):
    return np.load(path(name, part))["stage"]


def spread(rows, k=1, form=".1f"):
    """每次训练一行 (差值, 运气的标准误) → “平均 [区间]”。"""
    mean, low, high = interval([k * x for x, _ in rows], [k * e for _, e in rows])
    return f"{mean:+{form}} [{low:+{form}}, {high:+{form}}]"


def versus(a, b):
    """同一批开局上 a 减 b：每次训练的 (差值, 标准误)，先是通关率，再是平均过几个底注。"""
    out = []
    for part in PARTS:
        x, y = stage(a, part), stage(b, part)
        n = min(len(x), len(y))
        d = np.stack([(x[:n] == 24) * 1.0 - (y[:n] == 24), x[:n] // 3 - y[:n] // 3], 1)
        out.append((d.mean(0), d.std(0, ddof=1) / n**0.5))
    return [[(m[i], e[i]) for m, e in out] for i in range(2)]


def tell():
    have = [n for n in ("base", "main", "flush", "same", "join", "main-mean", "flush-mean", "same-mean", "join-mean", "vote", "join-vote") if all(path(n, p).exists() for p in PARTS)]
    rows = []
    for n in have:
        x = np.array([cleared(stage(n, p)) for p in PARTS])
        rows.append([n, *(f"{v:.1%}" for v in x.mean(0)[:-1]), f"{x.mean(0)[-1]:.2f}", "、".join(f"{v:.1%}" for v in x[:, -2])])
    print("\n".join(table(["", *(f"过第 {a} 底注" for a in ANTES), "平均过几个", "三次训练各自的通关率"], rows)))
    for a, b in (("main", "base"), ("join", "main"), ("join", "flush"), ("join", "same"), ("join", "base"), ("main-mean", "main"), ("vote", "main"), ("main-mean", "vote"), ("join-mean", "main-mean"), ("join-mean", "base"), ("join-vote", "vote")):
        if a in have and b in have:
            won, far = versus(a, b)
            print(f"{a} 减 {b}：通关率 {spread(won, 100)} 个百分点，平均 {spread(far, 1, '.2f')} 个底注，三次各差 {[round(100 * m, 1) for m, _ in won]}")


def tell_exam(names=("base", "main", "flush", "same", "join")):
    """考场：每类局面里各个策略的通关率、每个过了的盲注留住几张蓝封。"""
    have = [n for n in names if all((OUT / f"exam-{n}-{p}.npz").exists() for p in PARTS)]
    got = {n: [np.load(OUT / f"exam-{n}-{p}.npz") for p in PARTS] for n in have}
    if not have:
        return
    kinds = [k for k in got[have[0]][0].files if not k.endswith("-kept")]
    won = lambda n, k: np.array([(x[k] == 24).mean() for x in got[n]])
    kept = lambda n, k: np.mean([x[f"{k}-kept"].sum() / max(1, x[k].sum()) for x in got[n]])
    print("\n".join(table(["考场", *(f"{k} 通关（每个盲注留住几张蓝封）" for k in kinds)], [[n, *(f"{won(n, k).mean():.1%}（{kept(n, k):.2f}）" for k in kinds)] for n in have])))
    for a, b, k in (("flush", "main", "flush"), ("same", "main", "strong"), ("same", "main", "same"), ("join", "main", "flush"), ("join", "main", "strong"), ("join", "main", "same"), ("main", "base", "blue")):
        if a in have and b in have:
            pairs = [((x[k] == 24) * 1.0 - (y[k] == 24)) for x, y in zip(got[a], got[b])]
            print(f"{k} 局面，{a} 减 {b}：通关率 {spread([(d.mean(), d.std(ddof=1) / len(d) ** 0.5) for d in pairs], 100)} 个百分点")


def tell_bosses(a="main", b="base"):
    """换 Boss 的考场：每种 Boss，练之前和练之后各过多少。door 只看手法，ante 连准备一起看。"""
    if not all((OUT / f"bosses-{n}-{p}.npz").exists() for n in (a, b) for p in PARTS):
        return
    new, old = ([np.load(OUT / f"bosses-{n}-{p}.npz", allow_pickle=True) for p in PARTS] for n in (a, b))
    rows, kinds = [], new[0]["kinds"].tolist()
    for j, boss in enumerate([*kinds, "全部"]):
        row = [boss.removeprefix("bl_")]
        for k in ("door", "ante"):
            at = slice(None) if boss == "全部" else slice(j, j + 1)
            x, y = ([z[k][:, at].reshape(len(z[k]), -1).mean(1) for z in some] for some in (new, old))  # 每个起点一个数
            diff = [(u - v) for u, v in zip(x, y)]
            row += [f"{np.mean([v.mean() for v in y]):.1%}", f"{np.mean([u.mean() for u in x]):.1%}", spread([(d.mean(), d.std(ddof=1) / len(d) ** 0.5) for d in diff], 100)]
        held = [np.mean([z["ante-held"][:, slice(None) if boss == "全部" else j].mean() for z in some]) for some in (old, new)]
        rows.append([*row, f"{held[0]:.2f} → {held[1]:.2f}"])
    print("\n".join(table(["Boss", f"门口开打 {b}", a, "差", f"从底注开头 {b}", a, "差", "进门时槽里几张"], rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=["leads", "play", "exam", "bosses", "turns"])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(PARTS))
    parser.add_argument("--games", type=int, default=GAMES)
    args = parser.parse_args()
    if args.what == "play":
        for part in args.seeds:
            for name in args.names:
                play(name, part, args.games)
    elif args.what in ("leads", "turns"):
        {"leads": leads, "turns": turns}[args.what]()
    elif args.what:
        {"exam": exam, "bosses": bosses}[args.what](*([tuple(args.names)] if args.names else []))
    else:
        tell()
        tell_exam()
        tell_bosses()


if __name__ == "__main__":
    main()
