"""确认实验：新初始化、没用过的开局（training-plan 08 的 V4）。跑法：python -m training.studies.confirm（约 3 分钟）

以下约定写在看到结果之前：

- 初始化 4、5、6、7、8、10、11 是选定热身长度之后才训练的，主判据只用它们。1、2、3 参与过选择，只列出来对照。
- 开局是 CONFIRM 的 16,384 个根，只用于这一次确认，以后不再拿来选设置。
- 主判据一：热身 5 万步减 2.5 万步的 P1，按初始化配对，看平均差的 95% t 区间。
- 主判据二：热身 5 万步减 G2 的 P1，同样的区间。
- 打法统计只作描述，不作检验。
"""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.stats import t as student

from ..baselines import rule
from ..evaluate import greedy, wilson
from ..replay import describe, play, tally
from ..reporting.report import DATA, averaged, load
from ..runner import b1
from ..splits import CONFIRM
from ..text import table

CHOSEN, FRESH = (1, 2, 3), (4, 5, 6, 7, 8, 10, 11)
ARMS = {"2.5 万": "", "5 万": "-warm50k"}
REPLAYED = 4096  # 逐步重放并统计打法的局数，取清单开头


def interval(x, noise=None):
    """各初始化的平均值和 95% t 区间。noise 是每个数自己的标准误，也就是全凭牌局的运气会差多少：几次训练的数碰巧挨得很近时，t 区间会比运气还窄，所以两种误差取宽的。"""
    x = np.asarray(x, float)
    half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    if noise is not None:
        half = max(half, 1.96 * np.square(noise).sum() ** 0.5 / len(x))
    return x.mean(), x.mean() - half, x.mean() + half


def drop(name):
    """学习曲线从前面的最高点最多跌了多少。"""
    p = np.array([json.loads(x)["P1"] for x in (DATA / f"E10.1b-{name}" / "evals.jsonl").read_text().splitlines()])
    return (np.maximum.accumulate(p) - p).max()


def measure(run, roots, styled=False, recheck=0):
    """一个策略打完整份清单。styled：重放开头一段统计打法，再配 B1 打同一段。recheck：换批次大小重新推理的局数。在子进程里跑。"""
    if run == "G2":
        choose = rule(True)
    else:
        x = load(DATA / f"E10.1b-{run}")
        choose = greedy(x["net"], x["draws"])
    logs, stage = play(roots, choose)
    r = {"stage": stage, "style": tally(roots[:REPLAYED], logs, stage) if styled else None}
    if styled and run != "G2":
        r["shop"] = tally(roots[:REPLAYED], *play(roots[:REPLAYED], choose, b1))
    if recheck:
        again, _ = play(roots[:recheck], greedy(x["net"], x["draws"], size=333))
        r["differ"] = sum(a != b for a, b in zip(again, logs))
    return r


def main(roots=CONFIRM, chosen=CHOSEN, fresh=FRESH, out=DATA / "ante_one_confirm.md", workers=3):
    (DATA / "confirm").mkdir(exist_ok=True)
    pct = lambda x, sign="+": f"{x:{sign}.2%}"
    span = lambda x: "{} [{}, {}]".format(*map(pct, interval(x)))

    recheck = min(2048, len(roots))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:  # 各策略互不依赖
        jobs = {"G2": pool.submit(measure, "G2", roots, True)}
        for arm, tag in ARMS.items():
            for s in (*chosen, *fresh):
                styled = arm == "5 万" and s in fresh
                jobs[arm, s] = pool.submit(measure, f"W-s{s}{tag}", roots, styled, recheck * (styled and s == fresh[0]))
        done = {k: job.result() for k, job in jobs.items()}
    g2, g2_style = done["G2"]["stage"], done.pop("G2")["style"]
    stage = {k: r["stage"] for k, r in done.items()}
    style, shop = ({s: done["5 万", s][key] for s in fresh} for key in ("style", "shop"))
    for (arm, s), won in stage.items():
        np.savez_compressed(DATA / "confirm" / f"W-s{s}{ARMS[arm]}.npz", root=np.array(roots), stage=won)
    p1 = {k: (v == 3).mean() for k, v in stage.items()}
    base = (g2 == 3).mean()

    text = ["# 第一底注确认实验", "", f"开局 {roots[0]}–{roots[-1]}，共 {len(roots):,} 个，之前没用过。贪心，无搜索，商店不购物。", ""]
    rows = [
        [f"{s}{'（参与过选择）' if s in chosen else ''}", *(f"{p1[a, s]:.2%}" for a in ARMS), pct(p1["5 万", s] - p1["2.5 万", s]), *(f"{drop(f'W-s{s}{tag}'):.1%}" for tag in ARMS.values())]
        for s in (*chosen, *fresh)
    ]
    text += table(["初始化", "热身 2.5 万", "热身 5 万", "差值", "2.5 万训练中最大回落", "5 万训练中最大回落"], rows)
    lo, hi = wilson((g2 == 3).sum(), len(roots))
    rows = [["G2 手写规则", f"{base:.2%} [{lo:.2%}, {hi:.2%}]"]]
    for name, group in ((f"{len(fresh)} 个新初始化", fresh), (f"全部 {len(chosen) + len(fresh)} 个", (*chosen, *fresh))):
        for arm in ARMS:
            m, lo, hi = interval([p1[arm, s] for s in group])
            rows.append([f"{name}，热身 {arm}", f"{m:.2%} [{lo:.2%}, {hi:.2%}]"])
        gain = [p1["5 万", s] - p1["2.5 万", s] for s in group]
        rows.append([f"{name}，5 万 − 2.5 万（{sum(g > 0 for g in gain)}/{len(gain)} 个为正）", span(gain)])
        rows.append([f"{name}，5 万 − G2", span([p1["5 万", s] - base for s in group])])
    d, lo, hi = averaged([{"stage": stage["5 万", s]} for s in fresh], [{"stage": g2}])
    text += ["区间按初始化之间的差异计算（t 分布）。", "", *table(["", "平均与 95% 区间"], rows)]
    text += [f"只看开局抽样误差（按根成对 bootstrap），新初始化的 5 万 − G2 是 {pct(d)} [{pct(lo)}, {pct(hi)}]。", ""]

    total = sum(style.values(), start=type(g2_style)())
    text += ["## 热身 5 万步的打法", "", f"{len(fresh)} 个新初始化各打清单里的前 {len(roots[:REPLAYED]):,} 局，合计 {total['Small', 'games']:,} 局，全部从根种子逐步重放核对过。"]
    text += [f"另取初始化 {fresh[0]} 的 {recheck:,} 局，换一种批次大小重新推理，动作不同的有 {done['5 万', fresh[0]]['differ']} 局。", "", *describe(total)]
    per = lambda n, p, key: f"{n[p, key] / max(n[p, 'games'], 1):.2f}"
    share = lambda n, h: f"{sum(n[p, 'hand', h] for p in ('Small', 'Big', 'Boss')) / sum(n[p, 'play'] for p in ('Small', 'Big', 'Boss')):.0%}"
    rows = [
        [name, *(f"{per(n, p, 'play')} / {per(n, p, 'discard')}" for p in ("Small", "Big", "Boss")), *(share(n, h) for h in ("Flush", "Straight", "Full House", "Two Pair", "Pair"))]
        for name, n in {**style, "G2": g2_style}.items()
    ]  # fmt: skip
    text += ["### 各初始化的风格差异", "", "前三列是 出牌次数 / 弃牌次数，后面是各牌型占出牌次数的比例。", ""]
    text += table(["初始化", "小盲", "大盲", "Boss", "同花", "顺子", "葫芦", "两对", "对子"], rows)
    total = sum(shop.values(), start=type(g2_style)())
    same = [((stage["5 万", s][:REPLAYED] == 3).mean(), shop[s]["Boss", "won"] / len(roots[:REPLAYED])) for s in fresh]
    text += ["## 商店换成会买星球牌的规则（B1）", "", "出牌策略不变、没有重新训练，同一批开局。", ""]
    text += [f"P1 从 {np.mean([a for a, _ in same]):.2%} 到 {np.mean([b for _, b in same]):.2%}，差 {span([b - a for a, b in same])}。", ""]
    text += describe(total)[-5:]
    text += ["## G2 的打法，同一批开局", "", *describe(g2_style)]
    out.write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
