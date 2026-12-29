"""第二底注训练的对比：python -m training.reporting.report_two big saved（写标签；空标签写 base；读存好的结果，几秒）

同一个标签下的各次运行，按“起点 + 种子”和 base 一一配对，比较最后一次评估的 P2（固定的 4,096 局）。
"""

import json
import sys

import numpy as np

from ..ante_two import DATA
from ..evaluate import wilson
from ..studies.confirm import interval

FLOOR = 6  # 打过第二底注的 Boss


def load(tag):
    """{(起点, 种子): {config, evals, metrics, stage, boss2}}"""
    runs = {}
    for path in sorted(DATA.glob("A2-*/run.md")):
        out = path.parent
        cfg = json.loads((out / "config.json").read_text())
        if cfg["tag"] != ("" if tag == "base" else tag):
            continue
        evals, metrics = ([json.loads(x) for x in (out / f"{name}.jsonl").read_text().splitlines()] for name in ("evals", "metrics"))
        final = np.load(out / f"roots_{evals[-1]['seen']}.npz")
        runs[cfg["start"], cfg["seed"]] = {"config": cfg, "evals": evals, "metrics": metrics, "root": final["root"], "stage": final["stage"], "boss2": final["boss2"]}
    return runs


def main():
    tags = ["base", *(t for t in sys.argv[1:] if t != "base")]
    groups = {t: load(t) for t in tags}
    share = lambda r, k=FLOOR: (r["stage"] >= k).mean()
    print("| 设置 | 次数 | P1 | P2 | 每次的 P2 | 与 base 之差（配对，t 区间） | 第二底注决策占比 | 每秒决策 |\n|---|---:|---:|---:|---|---|---:|---:|")
    for t, runs in groups.items():
        pairs = sorted(runs.keys() & groups["base"].keys())
        diff = [share(runs[k]) - share(groups["base"][k]) for k in pairs]
        text = "" if t == "base" or not pairs else "{:+.1%} [{:+.1%}, {:+.1%}]".format(*interval(diff))
        antes = [sum(m["antes"].get("2", 0) for m in r["metrics"]) / sum(sum(m["antes"].values()) for m in r["metrics"]) for r in runs.values()]
        speed = [r["metrics"][-1]["seen"] / r["metrics"][-1]["seconds"] for r in runs.values()]
        each = "、".join(f"{a}/s{s} {share(r):.1%}" for (a, s), r in sorted(runs.items()))
        print(f"| {t} | {len(runs)} | {np.mean([share(r, 3) for r in runs.values()]):.1%} | **{np.mean([share(r) for r in runs.values()]):.1%}** | {each} | {text} | {np.mean(antes):.0%} | {np.mean(speed):,.0f} |")
    print("\n训练过程中的 P2（调参清单 2,048 局，各次平均）：")
    for t, runs in groups.items():
        curves = [[(e["seen"], e["P2"]) for e in r["evals"] if e["n"] == 2048] for r in runs.values()]
        print(f"  {t:<10}", " ".join(f"{seen // 1000}k {np.mean([dict(c)[seen] for c in curves]):.1%}" for seen, _ in curves[0]))
    print("\n第二底注各 Boss 的通过率（各次合并）：")
    names = sorted({b for runs in groups.values() for r in runs.values() for b in r["boss2"]} - {""})
    print("| Boss | " + " | ".join(tags) + " |\n|---|" + "---:|" * len(tags))
    for b in names:
        cell = []
        for runs in groups.values():
            n, k = (sum(int(((r["boss2"] == b) & (r["stage"] >= s)).sum()) for r in runs.values()) for s in (5, 6))
            low, high = wilson(k, max(n, 1))
            cell.append(f"{k / max(n, 1):.0%} ±{(high - low) / 2:.0%}")
        print(f"| {b[3:]} | " + " | ".join(cell) + " |")


if __name__ == "__main__":
    main()
