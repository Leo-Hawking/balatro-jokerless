"""第二底注的确认实验：没用过的 16,384 个开局。跑法：python -m training.studies.confirm_two A2-…-s4 A2-…-s5 …（每个策略约 40 秒）

先选好设置，再用新的种子训练，最后只在这里比一次。比的是：训练后的策略、它的起点（只练过第一底注）、追同花规则。
商店都是按价值买星球。开头 4,096 局从根种子逐步重放核对，并统计打法。
"""

import json
import sys

import numpy as np

from ..ante_two import DATA
from ..baselines import chase
from ..evaluate import wilson
from ..replay import describe, play, policy, tally
from ..runner import by_value
from ..splits import CONFIRM2
from ..text import table
from .confirm import interval

REPLAYED = 4096


def main():
    names = sys.argv[1:]
    starts = {n: json.loads((DATA / n / "config.json").read_text())["start"] for n in names}
    (DATA / "confirm2").mkdir(exist_ok=True)
    stage, style = {}, {}
    for name in ["chase", *dict.fromkeys(starts.values()), *names]:
        logs, stage[name] = play(CONFIRM2, chase if name == "chase" else policy(name), by_value, "ante2")
        style[name] = tally(CONFIRM2[:REPLAYED], logs, stage[name]) if name in ("chase", *names) else None
        np.savez_compressed(DATA / "confirm2" / f"{name}.npz", root=np.array(CONFIRM2), stage=stage[name])
        print(f"{name}：P2 {(stage[name] == 6).mean():.2%}", flush=True)
    p1, p2 = ({n: (s >= k).mean() for n, s in stage.items()} for k in (3, 6))
    pct = lambda x: f"{x:+.1%}"
    span = lambda xs: "{} [{}, {}]".format(*map(pct, interval(xs)))
    low, high = wilson((stage["chase"] == 6).sum(), len(CONFIRM2))
    text = ["# 第二底注确认实验", "", f"开局 {CONFIRM2[0]}–{CONFIRM2[-1]}，共 {len(CONFIRM2):,} 个，之前没用过。贪心，无搜索，商店按价值买星球。", ""]
    rows = [[n, starts[n], f"{p1[starts[n]]:.1%} → {p1[n]:.1%}", f"{p2[starts[n]]:.1%} → **{p2[n]:.1%}**", pct(p2[n] - p2[starts[n]])] for n in names]
    text += table(["训练", "起点", "P1：起点 → 训练后", "P2：起点 → 训练后", "P2 提高"], rows)
    text += [
        f"- 追同花规则：P1 {p1['chase']:.1%}，P2 {p2['chase']:.1%} [{low:.1%}, {high:.1%}]",
        f"- 训练后的平均 P2：{'{:.1%} [{:.1%}, {:.1%}]'.format(*interval([p2[n] for n in names]))}",
        f"- 训练带来的提高：{span([p2[n] - p2[starts[n]] for n in names])}",
        f"- 比追同花规则高：{span([p2[n] - p2['chase'] for n in names])}",
        "", "区间按各次训练之间的差异计算（t 分布）。", "",
    ]  # fmt: skip
    total = sum((style[n] for n in names), start=type(style["chase"])())
    text += ["## 训练后的打法", "", f"各策略的前 {REPLAYED:,} 局合在一起，全部从根种子逐步重放核对过。", "", *describe(total), "## 追同花规则的打法", "", *describe(style["chase"])]
    (DATA / "ante_two_confirm.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
