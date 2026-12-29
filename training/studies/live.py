"""让三个策略投票，在真的游戏里打几局给人看。先在模拟器里用原版种子打好，再让真机照着打，两边逐步核对。不训练。

    python -m training.studies.live play                       # 两种曲线的投票各打同一批原版种子，存下动作记录。64 个种子，处理器上约 4 分钟，打过的跳过
    python -m training.studies.live list                       # 每个种子两种曲线各打到哪、主要靠什么、遇到几次暗牌，挑局时看
    python -m training.studies.live write 3 plain 3 steep 17 plain   # 挑好的几局写成 data/training/live/games.jsonl，每一步带上三个策略的票和暗牌推断

    cargo run --release -p balatro-diff -- --probe-plan data/training/live --jobs 4 --games data/training/live/games.jsonl
    python -m training.studies.live rehearse                   # 不开窗口，先用原版代码走一遍，日志和真机的一样，可以用下面那条核对
    FILM=5 FFMPEG=<ffmpeg> oracle/real/run.sh <winmm.dll> data/training/live 4 60 show    # 开四个窗口同时打，一步约 4.5 秒，见 oracle/README.md
    cargo run --release -p balatro-diff -- --probe-check data/training/live --jobs 4 --games data/training/live/games.jsonl
"""

import argparse
import gzip
import json
import pickle
import sys

import numpy as np
from balatro_rl import HANDS, Env

from .. import ROOT, vote
from ..ante_two import DATA
from ..replay import HAND, PLANET_HAND, boss_name
from .ballots import Panel, rows
from .confirm_plans import FIGHT, play_out, take_apart

OUT, SEEDS = DATA / "live", 64
CURVES = {"plain": "现在的曲线", "steep": "1.5 倍曲线"}
RANKS = {**{r: str(r) for r in range(2, 11)}, 11: "J", 12: "Q", 13: "K", 14: "A"}
SUIT = {"Spades": "♠", "Hearts": "♥", "Clubs": "♣", "Diamonds": "♦"}
WHERE = {"shop": "商店", "tarot_pack": "拆塔罗包", "planet_pack": "拆天体包", "spectral_pack": "拆幻灵包", "standard_pack": "拆标准包", "blind_select": "选盲注"}


def seeds(n=SEEDS):
    """原版的种子是 8 个字符，不用数字 0 和字母 O。"""
    rng, letters = np.random.default_rng(2026), "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
    return ["".join(rng.choice(list(letters), 8)) for _ in range(n)]


def runs(who):
    return [*vote.sources(who)[0].values()]


def play():
    OUT.mkdir(exist_ok=True)
    for who in CURVES:
        if (OUT / f"{who}.pkl.gz").exists():
            continue
        logs, stage, _ = play_out(runs(who)[0], 0, seeds(), nets=vote.pool(runs(who)), workers=4)
        (OUT / f"{who}.pkl.gz").write_bytes(gzip.compress(pickle.dumps((seeds(), logs, stage)), 4))
        print(f"{CURVES[who]}：{len(stage)} 局，通关 {(stage == 24).sum()}，平均过 {(stage // 3).mean():.2f} 个底注", flush=True)


def load(who):
    return pickle.loads(gzip.decompress((OUT / f"{who}.pkl.gz").read_bytes()))


def listing():
    fc = {k: i for i, k in enumerate(FIGHT)}
    for who in CURVES:
        roots, logs, stage = load(who)
        fights = take_apart(roots, logs, workers=4)["fights"]
        print(CURVES[who])
        for g, (r, log, s) in enumerate(zip(roots, logs, stage)):
            f = fights[fights[:, 0] == g]
            late = f[f[:, fc["ante"]] >= max(f[:, fc["ante"]].max() - 1, 1)][:, fc[f"打{HANDS[0]}"] :].sum(0)
            print(f"  {g:2d} {r} {'通关' if s == 24 else f'第 {s // 3 + 1} 底注输'}，{len(log)} 步，主要打{HAND[HANDS[int(late.argmax())]]}，有暗牌的盲注 {int(f[:, fc['dark']].sum())} 个")


def dark(o):
    """手里的暗牌各可能是什么：[[手里第几张, 有哪几种]]，超过 5 种的写 None。两种排法夹出来的范围，引擎已经算好，给了 12 种猜法（docs/API.md 的 maybe）。
    第几张照接口的数法，写计划时会换成屏幕上的位置。"""
    out = []
    for j, i in enumerate(i for i, c in enumerate(o["hand"]) if not c):
        some = sorted({(-v[j][1], v[j][0]) if v[j][2] != "m_stone" else (0, "") for v in o["maybe"]})
        out.append([i, " ".join(f"{SUIT[s]}{RANKS[-r]}" if r else "石头牌" for r, s in some) if len(some) <= 5 else None])
    return out or None


def title(o):
    place = {"Small": "小盲注", "Big": "大盲注", "Boss": boss_name(o["blinds"][2])}[o["next_blind"]]
    if o["phase"] == "hand":
        return f"第 {o['ante']} 底注，{place}：还要 {max(o['target'] - o['chips'], 0):,.0f} 分，剩 {o['hands_left']} 次出牌、{o['discards_left']} 次弃牌"
    return f"第 {o['ante']} 底注，{WHERE[o['phase']]}，手里 {o['dollars']} 元"


def notes(panel, seed, log):
    """逐步重放，写下每一步的说明。"""
    env, out = Env(seed), []
    panel.hidden = lambda j: f"暗@{j}@"  # 写计划时换成屏幕上从左数第几张
    for action in log:
        o = env.observe()
        if action[0] == "use" and o["phase"] in ("hand", "blind_select") and o["consumables"][action[1]][0] in PLANET_HAND:  # 不归网络管，见 runner.Game
            out.append({"title": f"{title(o)}。按规则，开打前先把手里的星球牌用掉", "pick": 1, "rows": [], "dark": None})
            env.step(action)
            continue
        logp, name, at = panel.ask(o, env)
        done = at(action)
        some = rows(logp, name, [done])
        first = [r for r in some if r[0] == name(done)] + [r for r in some if r[0] != name(done)]
        out.append({"title": title(o), "pick": 1, "rows": [[r[0], *(round(p, 3) for p in r[1]), round(r[2], 3)] for r in first[:4]], "dark": dark(o)})
        env.step(action)
    return out


def write(picks):
    """picks：[(第几个种子, 哪种曲线)]。"""
    panels, lines = {who: Panel(runs(who)) for who in {w for _, w in picks}}, []
    for n, (g, who) in enumerate(picks, 1):
        roots, logs, stage = load(who)
        lines.append({"seed": roots[g], "title": f"第 {n} 局，种子 {roots[g]}，三个策略投票（{CURVES[who]}）", "curve": who, "stage": int(stage[g]), "actions": logs[g], "notes": notes(panels[who], roots[g], logs[g])})
        print(lines[-1]["title"], f"{len(logs[g])} 步，打过 {stage[g]} 个盲注", flush=True)
    (OUT / "games.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))


def rehearse():
    """原版代码不开窗口走一遍，写出和真机一样的日志，会盖掉真机的。"""
    sys.path.insert(0, str(ROOT / "oracle"))
    from client import Oracle

    for plan in sorted(OUT.glob("plan_*.jsonl")):
        with Oracle() as game, open(plan.with_name(plan.name.replace("plan", "log")), "w") as log:
            for line in plan.read_text().splitlines():
                m = json.loads(line)
                m.pop("note", None)
                log.write(json.dumps({"seconds": 0.0, **game.send(m.pop("cmd"), **m)}) + "\n")
            log.write(json.dumps({"ok": True, "done": True, "version": "没开窗口的原版代码", "fps": 0, "speed": 4}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["play", "list", "write", "rehearse"])
    parser.add_argument("picks", nargs="*", help="第几个种子、哪种曲线，成对地写")
    args = parser.parse_args()
    if args.what == "write":
        return write([(int(g), who) for g, who in zip(args.picks[::2], args.picks[1::2])])
    {"play": play, "list": listing, "rehearse": rehearse}[args.what]()


if __name__ == "__main__":
    main()
