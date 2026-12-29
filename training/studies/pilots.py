"""小规模试验之间的成对比较：各次训练的最终策略打同一批开局，看平均打过几个底注差多少。

    python -m training.studies.pilots T8-T43-s51-line2 T8-T43-s51-flat T8-T43-s51-exp15   # 第一个是对照，每个策略约半分钟，打过的不再打

一共 6,144 局：训练最后一次评估的 2,048 局，加上 DEV 的 4,096 局。区间只含牌局的运气，不含重新训练的运气：
同样的设置重新训练一次，结果也会差几个百分点，所以小差别要多练几次才能下结论。
"""

import json
import sys

import numpy as np

from ..ante_two import DATA
from ..evaluate import run as evaluate
from ..replay import policy, store
from ..splits import DEV
from ..text import table
from .journey import ANTES


def final(run):
    """这次训练的最终策略在公共开局上，每局打过几个盲注。"""
    extra, last = DATA / run / "dev-4096.npz", json.loads((DATA / run / "evals.jsonl").read_text().splitlines()[-1])["update"]
    if not extra.exists():
        np.savez_compressed(extra, stage=evaluate(DEV, policy(run), None, "ante8", store(run))["stage"])
    first = np.load(DATA / run / f"roots_{last}.npz")
    assert len(first["root"]) == 2048, "最后一次评估要用 --dev pilot"
    return np.concatenate([first["stage"], np.load(extra)["stage"]])


def versus(stage, base):
    """平均多打过几个底注，和 95% 区间的一半。"""
    d = stage // 3 - base // 3
    return d.mean(), 1.96 * d.std() / len(d) ** 0.5


def main():
    runs = sys.argv[1:]
    stages = {r: final(r) for r in runs}
    rows = [[r, *(f"{(s >= 3 * a).mean():.1%}" for a in ANTES), f"{(s // 3).mean():.2f}", "对照" if r == runs[0] else "{:+.3f} ±{:.3f}".format(*versus(s, stages[runs[0]]))] for r, s in stages.items()]
    print("\n".join(table(["", *(f"过第 {a} 底注" for a in ANTES), "平均打过几个", "和对照比"], rows)))


if __name__ == "__main__":
    main()
