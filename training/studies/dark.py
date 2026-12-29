"""会推断暗牌有多大用：同一个策略，碰上会盖牌的 Boss 时，一份给它推断的结果，另一份不给，各打很多遍。

    python -m training.studies.dark T8-T882-s92-deck --games 2048 --repeats 8   # 结果同时存进 data/training/dark.json，报告会读

从真实牌局里找出每个盖牌的 Boss（House、Wheel、Fish、Mark），回到开打那一刻，看不见的部分重抽，两份用同样的种子。
拿没有这项输入时练出来的策略来跑，量的只是“看得更清楚”本身的好处；拿有这项输入以后练的策略来跑，还包括它学会了怎么用。
"""

import argparse
import json

import numpy as np
from balatro_rl import Env

from .. import crew as crews
from ..ante_two import DATA
from ..crew import Crew, contest
from ..encoding import upload
from ..replay import boss_name, goods, network, store
from ..splits import dev_branch
from ..text import table
from .branches import spread

BOSSES = ("bl_house", "bl_wheel", "bl_fish", "bl_mark")
ROOTS, FILE = 1_800_000, DATA / "dark.json"
HEAD = ["Boss", "几个局面", "不推断的过关率", "推断的过关率", "差几个百分点", "多过几个底注"]


def doors(roots, logs):
    """每个盖牌 Boss 开打的那一步：(开局种子, 走过的动作, 底注, Boss)。"""
    out = []
    for root, log in zip(roots, logs):
        env = Env(root)
        for i, a in enumerate(log):
            if a[0] == "play_blind" and (o := env.observe())["next_blind"] == "Boss" and o["blinds"][2] in BOSSES:
                out.append((root, log[:i], o["ante"], o["blinds"][2]))
            env.step(a)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--repeats", type=int, default=8)
    a = p.parse_args()
    crew = Crew(goods(a.run), 8)
    nets, roots = (network(a.run), store(a.run, raw=True)), range(ROOTS, ROOTS + a.games)
    contest(*nets, crew, roots)
    logs = crew.logs()
    spots = doors(roots, [logs[i] for i in range(len(roots))])
    print(f"{a.run}：{a.games:,} 局里碰上 {len(spots):,} 个盖牌的 Boss", flush=True)
    jobs, got = [(i, r) for i in range(len(spots)) for r in range(a.repeats)], {}
    for name, see in (("推断", upload), ("不推断", lambda cards, nums, maybe: upload(cards, nums, np.full_like(maybe, -1)))):
        crews.upload = see
        out = np.zeros((len(spots), a.repeats), int)
        for at in range(0, len(jobs), 4096):
            part = jobs[at : at + 4096]
            starts = [((spots[i][0],), spots[i][1], dev_branch(39_000_000 + i * 100 + r), ("play_blind",)) for i, r in part]
            for (i, r), s in zip(part, contest(*nets, crew, range(len(part)), starts)["stage"]):
                out[i, r] = s
        got[name] = out
    crews.upload = upload
    crew.close()
    ante, boss, root = np.array([s[2] for s in spots]), np.array([s[3] for s in spots]), np.array([s[0] for s in spots])
    rows = []
    for name, on in {"全部": ante > 0, "第 1 到 3 底注": ante <= 3, "第 4 底注以后": ante > 3, **{boss_name(b): boss == b for b in BOSSES}}.items():
        won = {k: (x >= 3 * ante[:, None]).mean(1) for k, x in got.items()}
        m, e = spread((won["推断"] - won["不推断"])[on], root[on])
        n, f = spread(((got["推断"] // 3).mean(1) - (got["不推断"] // 3).mean(1))[on], root[on])
        rows.append([name, f"{on.sum():,}", f"{won['不推断'][on].mean():.1%}", f"{won['推断'][on].mean():.1%}", f"{100 * m:+.1f} ±{100 * e:.1f}", f"{n:+.3f} ±{f:.3f}"])
    FILE.write_text(json.dumps((json.loads(FILE.read_text()) if FILE.exists() else {}) | {a.run: {"games": a.games, "repeats": a.repeats, "rows": rows}}, ensure_ascii=False))
    print("\n".join(table(HEAD, rows)))


if __name__ == "__main__":
    main()
