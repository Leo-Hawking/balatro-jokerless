"""报告里解释“为什么”的几个实验，结果存进 data/training/confirm3/。跑法：python -m training.studies.evidence 31 32 33 34（每个种子约 4 分钟）

- curve：最后一版和起点，在训练途中评估用的同一份 2,048 局清单上的 P2，画曲线用；
- planets：开局送某种牌型一级，P2 变多少，旧策略和新策略各量一遍；
- duel：天体包里同花、顺子星球都有时，同一个局面各拿一次再打到底；
- rules：手写规则一处一处改，看商店网络到底好在哪，出牌都用新网络；
- bosses：同一批第二底注 Boss 门口的局面，换上每种 Boss，由旧出牌、新出牌、先推演再出牌各打一遍。

种子 21–28 的两组比较只跑 curve 和 bosses（两组出牌打同一批门口局面，不推演）。
"""

import json
import sys

import numpy as np

from ..ante_two import DATA
from ..evaluate import run
from ..replay import policy, store
from ..runner import by_value
from ..splits import DEV_PILOT, PROBE
from .bosses import measure as fight
from .confirm_joint import OUT, runs
from .probe import PLANETS, STRAIGHTS, duel, measure

UPS = {name: start for name, start in PLANETS.items() if name in ("什么都不送", "同花升一级", "顺子升一级", "对子升一级", "两对升一级", "三条升一级", "葫芦升一级")}


def curve(r):
    p2 = lambda x: float((x["stage"] == 6).mean())
    out = {"start": p2(run(DEV_PILOT, policy(r["start"]), by_value, "ante2"))}
    for arm in r.keys() - {"start"}:
        evals = [json.loads(x) for x in (DATA / r[arm] / "evals.jsonl").read_text().splitlines()]
        last = run(DEV_PILOT, policy(r[arm]), None, "ante2", store(r[arm]))
        out[arm] = [[e["decisions"].get("play", 0), e["P2"]] for e in evals[:-1]] + [[evals[-1]["decisions"]["play"], p2(last)]]
    return out


def planets(r):
    """{旧、新策略: 送的东西 × 4,096 局的胜负}"""
    return {who: np.array([measure(PROBE[:4096], policy(r[who]), start, shop=store(r[who]))[0][:, 1] for start in UPS.values()]) for who in ("start", "final")}


def rules(r):
    """各种商店规则和商店网络（最后一行）× 4,096 局的胜负。"""
    choose, shop = policy(r["final"]), store(r["final"])
    won = [measure(PROBE[:4096], choose, build=build)[0][:, 1] for build in STRAIGHTS.values()]
    return {"won": np.array([*won, measure(PROBE[:4096], choose, shop=shop)[0][:, 1]])}


def main():
    OUT.mkdir(exist_ok=True)
    pairs, final = runs("practice50", "plain50"), runs("final")
    for seed in map(int, sys.argv[1:]):
        r = pairs.get(seed) or final[seed]
        work = {"curve": lambda: curve(r)}
        if seed in pairs:
            work["bosses"] = lambda: fight(r["practice50"], {"old": r["start"], "plain": r["plain50"]}, deep=0)
        else:
            work |= {
                "planets": lambda: planets(r),
                "rules": lambda: rules(r),
                "duel": lambda: {f"{who}_{k}": v for who in ("start", "final") for k, v in zip(("won", "place", "own"), duel(r[who], PROBE[:2048]))},
                "bosses": lambda: fight(r["final"], {"old": r["start"]}, deep=25),
            }  # fmt: skip
        for name, f in work.items():
            path = OUT / f"{seed}-{name}.{'json' if name == 'curve' else 'npz'}"
            if not path.exists():
                x = f()
                path.write_text(json.dumps(x)) if name == "curve" else np.savez_compressed(path, **x)
                print(f"种子 {seed}：{name} 完成", flush=True)


if __name__ == "__main__":
    main()
