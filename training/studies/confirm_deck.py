"""改造牌组这一阶段的确认实验：每次训练打自己的 8,192 个没用过的开局，互不重复。

    python -m training.studies.confirm_deck 91 92 &   # 打这几次训练的全部组合，两个进程可以并行
    python -m training.studies.confirm_deck           # 补齐没打的，再汇总。结果写进 data/training/confirm6/

以下约定写在正式训练结束之前。四次独立训练各从上一阶段的一个最终策略（编号 61–64）出发，分两段练：
第一段（编号 81–84，--tag five）教蓝封的用法，开头把策略压平；第二段（编号 91–94，--tag deck）接着练，练习局里把强化集中贴在一类牌上，开头教拿死神去抄强牌。两段的示范都在前 30 次更新里减到 0，之后怎么打由输赢决定。
商店多开放标准包和幻灵包，每次更新有一部分对局开局白送一副改过的牌组。起点都算上一阶段的策略，所以量的是两段合起来的效果。
区间按训练配对、用 t 分布算；开局互不重复，所以区间也包含了牌局的运气。

- 主判据：普通开局平均每局打过几个底注，练完的减起点的，95% 区间在 0 以上才算有提高。
- P1 到 P8 各变了多少也都列出来，照实写，不算进判据。
- 不给开幻灵包、标准包和幻灵包都不给开：同一个策略，只是商店里看不到这些包。看提高有多少来自新的牌源，多少来自打法。

每个组合的前 4,096 局从开局种子逐步重放核对，并按底注统计打法、牌组和账本（journey）。
"""

import json

from ..ante_two import DATA
from ..splits import CONFIRM6
from .confirm_full import FULL, START, main

OUT = DATA / "confirm6"
NO_GHOST, NO_CARDS = "不给开幻灵包", "标准包和幻灵包都不给开"
PAIRS = ((FULL, START), (FULL, NO_GHOST), (FULL, NO_CARDS))


def config(run):
    return json.loads((DATA / run / "config.json").read_text())


def legs(run, root="main"):
    """这次训练是怎么一段段接着练出来的：[上一阶段的最终策略, 第一段, …, run]。上一阶段的编号后缀是 root。"""
    out = [run]
    while config(out[0])["tag"] != root:
        out.insert(0, config(out[0])["start"])
    return out


def cases(tag="deck"):
    """见 confirm_full.cases。"""
    out = {}
    for path in sorted(DATA.glob(f"T8-*-{tag}/config.json")):
        final = path.parent.name
        out[config(final)["seed"]] = {START: (legs(final)[0], None), FULL: (final, None), NO_GHOST: (final, 2), NO_CARDS: (final, 1)}
    return out


if __name__ == "__main__":
    main(cases(), CONFIRM6, OUT, PAIRS)
