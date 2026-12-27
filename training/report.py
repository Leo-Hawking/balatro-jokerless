"""汇总第一底注的正式训练：python -m training.report（约 1 分钟）
只对比两次运行：python -m training.report W-s1 W-s1-warm50k（读存好的结果，立即出）

读 data/training/E10.1b-<路线>-s<种子>/（带 tag 的试跑不算），和固定规则在同一批 Dev 根上比较，
结果打印并写进 data/training/ante_one_report.md。
"""

import json
import random
import sys
from dataclasses import asdict

import numpy as np
import torch
from balatro_rl import Env

from .ante_one import ROOT, ROUTES, Config
from .baselines import rule, uniform
from .encoding import DEVICE, MASKS, encode, features
from .evaluate import entries, greedy, paired, run, summary, wilson
from .models import PlayNet, adopt
from .runner import Game, b1, build_anchors
from .splits import DEV

DATA = ROOT / "data" / "training"
SEEDS = (1, 2, 3)  # 首轮比较路线用的初始化；后来补训的在 confirm.py 里汇总
LEARNED = 0.05  # P1 不到这个数就当没学会，不再测强化迁移和 1505


def card(c):
    """一张牌的写法，失效的加括号。"""
    text = {11: "J", 12: "Q", 13: "K", 14: "A"}.get(c[1], str(c[1])) + dict(Spades="♠", Hearts="♥", Clubs="♣", Diamonds="♦")[c[0]]
    return f"({text})" if c[6] else text


def load(out):
    lines = lambda name: [json.loads(x) for x in (out / name).read_text().splitlines()]
    evals = lines("evals.jsonl")
    snapshot = torch.load(out / f"policy_{evals[-1]['seen']}.pt", map_location=DEVICE)
    net = adopt(PlayNet(snapshot["config"]["width"]).to(DEVICE), snapshot["net"])
    return {
        "evals": evals, "metrics": lines("metrics.jsonl"), "roots": dict(np.load(out / f"roots_{evals[-1]['seen']}.npz")),
        "net": net.eval(), "draws": snapshot["config"]["draws"],
    }  # fmt: skip


def averaged(a, b, draws=10_000, block=250):
    """a、b 各是一组结果，先对初始化取平均，再按根成对 bootstrap。区间只含开局的抽样误差，不含初始化之间的差异。"""
    d = np.mean([r["stage"] == 3 for r in a], 0) - np.mean([r["stage"] == 3 for r in b], 0)
    rng = np.random.default_rng(0)
    means = np.concatenate([d[rng.integers(0, len(d), (block, len(d)))].mean(1) for _ in range(draws // block)])
    return d.mean(), *np.quantile(means, [0.025, 0.975])


@torch.no_grad()
def pillar_example(net, draws):
    """种子 1505（training-plan 04b）：大盲只差 13 分，下一盲是石柱。单出 A♠ 和前五张全出同分同钱，后者多标记 3 张。"""
    game, choose = Game(Env(1505)), rule(True)
    while not (game.obs["next_blind"] == "Big" and game.obs["chips"] == 437):
        k, s = choose([game.obs])
        game.play("ante", k[0], s[0])
    x = features(encode([game.obs]), draws)
    out = net(x)
    p = out.joint().exp()[0, :-2].view(2, -1)  # 最后两列是用塔罗牌，这里用不到
    clear = x.score[0] >= 13
    size = torch.tensor([m.bit_count() for m in MASKS], device=DEVICE)
    k, s = (int(v[0]) for v in out.greedy())
    return {
        "greedy": f"{'弃' if k else '出'} {' '.join(card(game.obs['hand'][i]) for i in range(8) if MASKS[s] >> i & 1)}",
        "by_size": [round(p[0][clear & (size == n)].sum().item(), 3) for n in range(1, 6)], "discard": round(p[1].sum().item(), 3),
    }  # fmt: skip


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" + "|---:" * (len(head) - 1) + "|", *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def share(won, n):
    return f"{won / n:.1%}（{won:,}/{n:,}）" if n else "没有"


def pilots():
    """调学习率的试跑（--dev pilot）：每组设置在轮换 Dev 上的最终 P1。"""
    found = {}
    for path in DATA.glob("E10.1b-*/config.json"):
        cfg, evals = json.loads(path.read_text()), path.with_name("evals.jsonl")
        if cfg["dev"] == "pilot" and evals.exists() and (last := json.loads(evals.read_text().splitlines()[-1]))["seen"] == 250_000:
            found[cfg["route"], cfg["seed"], cfg["lr"]] = f"{last['P1']:.1%}"
    rates = sorted({lr for *_, lr in found})
    order = sorted({(r, s) for r, s, _ in found}, key=lambda x: (list(ROUTES).index(x[0]), x[1]))
    return table(["路线、初始化", *(f"{lr:g}" for lr in rates)], [[f"{r}，{s}", *(found.get((r, s, lr), "—") for lr in rates)] for r, s in order])


def variants():
    """带 tag 的正式清单运行：改了什么、学习曲线，以及终点和同路线同初始化的原版的配对差。"""
    rows, final = [], lambda out: dict(np.load(out / "roots_250000.npz"))
    config = lambda out: asdict(Config()) | json.loads((out / "config.json").read_text())
    for out in sorted(x.parent for x in DATA.glob("E10.1b-*/roots_250000.npz")):
        cfg = config(out)
        base = DATA / f"E10.1b-{cfg['route']}-s{cfg['seed']}"
        if cfg["dev"] == "main" and cfg["tag"] and (base / "roots_250000.npz").exists():
            old, d = config(base), paired(final(out), final(base))
            changed = "、".join(f"{k} {old[k]:,} → {v:,}" if type(v) in (int, float) else f"{k} {old[k]} → {v}" for k, v in cfg.items() if k != "tag" and v != old[k])
            curve = (f"{json.loads(x)['P1']:.1%}" for x in (out / "evals.jsonl").read_text().splitlines()[1:])
            rows.append([out.name[7:], changed or "无，原样重跑", *curve, f"{d['diff']:+.2%} [{d['ci'][0]:+.2%}, {d['ci'][1]:+.2%}]"])
    return table(["运行", "改动", "25,000", "50,000", "100,000", "150,000", "200,000", "250,000", "终点 − 原版"], rows)


def compare(a, b):
    """两次运行在每个检查点的 P1，以及同一批根上 b − a 的配对差。"""
    a, b = (DATA / f"E10.1b-{x}" for x in (a, b))
    rows = []
    for x, y in zip(*([json.loads(v) for v in (out / "evals.jsonl").read_text().splitlines()] for out in (a, b))):
        d = paired(*(dict(np.load(out / f"roots_{x['seen']}.npz")) for out in (b, a)))
        rows.append([f"{x['seen']:,}", f"{x['P1']:.1%}", f"{y['P1']:.1%}", f"{d['diff']:+.1%}", f"[{d['ci'][0]:+.1%}, {d['ci'][1]:+.1%}]"])
    return table(["决策数", a.name, b.name, "P1 差值", "95% 区间"], rows)


def main():
    if len(sys.argv) == 3:
        return print("\n".join(compare(*sys.argv[1:])))
    runs = {}  # (路线, 初始化) → 结果
    for route in ROUTES:
        for seed in SEEDS:
            out = DATA / f"E10.1b-{route}-s{seed}"
            if out.exists() and "## 结束后" in (out / "run.md").read_text():
                runs[route, seed] = load(out)
    policy = {f"{r}{s}": greedy(x["net"], x["draws"]) for (r, s), x in runs.items()}
    result = {f"{r}{s}": x["roots"] for (r, s), x in runs.items()}
    rules = {"随机": uniform(random.Random(0)), "G1": rule(False), "G2": rule(True)}
    result = {name: run(DEV, choose) for name, choose in rules.items()} | result
    group = {route: [f"{r}{s}" for r, s in runs if r == route] for route in ROUTES if any(r == route for r, _ in runs)}

    text = ["# 第一底注训练汇总", ""]
    text += [f"同一批 Dev 根 {DEV[0]}–{DEV[-1]}，每根一局，贪心，无搜索。P1 = 过底注 1 Boss 的局数 / 全部开局。各盲通过率的分母是实际开打的局数。", ""]
    rows = []
    for name, r in result.items():
        s = summary(r)
        planet = f"{summary(run(DEV, (rules | policy)[name], b1))['P1']:.2%}" if s["P1"] > LEARNED else ""
        seconds = f"{x['evals'][-1]['seconds']:.0f}" if (x := runs.get((name[0], int(name[1:] or 0)) if name in policy else None)) else ""
        rows.append([name, f"**{s['P1']:.2%}** [{s['P1_ci'][0]:.2%}, {s['P1_ci'][1]:.2%}]", *(f"{s[k]:.2%}" for k in ("small", "big", "boss")), f"{s['discards']:.2f}", planet, seconds])
    text += ["## 成绩", "", *table(["策略", "P1 与 95% 区间", "过小盲", "过大盲", "过 Boss", "每局弃牌", "改配 B1 的 P1", "训练秒数"], rows)]

    text += ["## 学习曲线", "", "每格是 P1 / 训练秒数（含建入口，不含评估）。", ""]
    curves = zip(*(x["evals"] for x in runs.values()))
    text += table(["决策数", *policy], [[f"{e[0]['seen']:,}", *(f"{v['P1']:.1%} / {v['seconds']:.0f}" for v in e)] for e in curves])

    rows = []
    versus = lambda a, b: (d := paired(result[a], result[b])) and rows.append(
        [f"{a} − {b}", f"{d['diff']:+.2%}", f"[{d['ci'][0]:+.2%}, {d['ci'][1]:+.2%}]", f"{d['only_a']:,}", f"{d['only_b']:,}"]
    )
    for a, b in (("W", "G2"), ("F", "W"), ("M", "W"), ("M", "F")):
        if a in group and (b == "G2" or b in group):
            pairs = [(x, y) for x in group[a] for y in ([b] if b == "G2" else group[b]) if b == "G2" or x[1:] == y[1:]]
            for x, y in pairs:
                versus(x, y)
            d, lo, hi = averaged([result[x] for x, _ in pairs], [result[y] for _, y in pairs])
            rows.append([f"**{a} − {b}，{len(pairs)} 个初始化平均**", f"**{d:+.2%}**", f"[{lo:+.2%}, {hi:+.2%}]", "", ""])
    text += ["## 配对差", "", "平均行的区间只含开局的抽样误差，不含初始化之间的差异。", "", *table(["比较", "P1 差值", "95% 区间", "仅前者过", "仅后者过"], rows)]

    rows = []
    for name, x in zip(policy, runs.values()):
        total = lambda task, entry: share(*(sum(m["won_ended"][entry][i] for m in x["metrics"] if m["task"] == task) for i in (0, 1)))
        first = next((m["seen"] for m in x["metrics"] if m["task"] == "ante" and any(w for w, _ in m["won_ended"].values())), None)
        rows.append([name, total("small", "new"), *(total("ante", e) for e in ("new", "Big", "Boss")), f"{first:,} 以内" if first else "从未"])
    text += ["## 训练里拿到多少正例", "", "热身列是过小盲，其余是过底注 1 的 Boss。括号里是 成功局数/结束局数。", ""]
    text += table(["运行", "热身小盲", "新局", "大盲入口", "Boss 入口", "第一次过 Boss 的决策数"], rows)

    anchors = build_anchors(DEV, rule(True))
    fixed = {name: entries(anchors, choose) for name, choose in ({"G2": rules["G2"]} | policy).items()}
    text += ["## 固定 Dev 入口", "", "入口是 G2+B0 在 Dev 上走到的大盲和 Boss，各策略接着打同一批，看过 Boss 的比例。", ""]
    text += table(["策略", "从大盲开始", "从 Boss 开始"], [[name, share(*e["Big"]), share(*e["Boss"])] for name, e in fixed.items()])

    bosses, rows = sorted(set(result["G2"]["boss"])), []
    for name, members in {"G2": ["G2"], **group}.items():
        cells = []
        for b in bosses:
            n, won = (sum(int(((result[m]["boss"] == b) & (result[m]["stage"] >= k)).sum()) for m in members) for k in (2, 3))
            lo, hi = wilson(won, max(n, 1))
            cells.append(f"{won / n:.1%} ±{(hi - lo) / 2:.1%}" if n >= 100 else f"只到 {n} 局")
        rows.append([name, *cells])
    text += ["## 各 Boss 开打后的通过率", "", "同一路线的各初始化合并计数。", "", *table(["策略", *(b[3:] for b in bosses)], rows)]

    text += ["## 种子 1505：两种收尾同分同钱，下一盲是石柱", "", "计划实测，G2 接着打：只出 A♠ 过石柱 58.7%，前五张全出 47.4%。", ""]
    for name, x in zip(policy, runs.values()):
        if summary(result[name])["P1"] > LEARNED:
            e = pillar_example(x["net"], x["draws"])
            text.append(f"- {name}：贪心选「{e['greedy']}」。直接过关的出法按张数 1–5 的概率 {e['by_size']}，弃牌 {e['discard']}")
    text += ["", "## 单项改动", "", "和同路线、同初始化的原版相比，其余设置和随机种子都不变。各列是该决策数时的 P1。", "", *variants()]
    text += ["## 学习率试跑", "", "轮换 Dev 2,048 局上的最终 P1，和上面的正式清单不重叠。正式训练统一用 3e-3。", "", *pilots()]
    report = "\n".join(text) + "\n"
    (DATA / "ante_one_report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
