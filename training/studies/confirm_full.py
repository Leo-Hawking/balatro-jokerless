"""完整对局训练（目标第八底注）的确认实验：每次训练打自己的 8,192 个没用过的开局，互不重复。

    python -m training.studies.confirm_full 61 62 &   # 打这几次训练的全部组合，两个进程可以并行
    python -m training.studies.confirm_full           # 补齐没打的，再汇总。结果写进 data/training/confirm5/

以下约定写在正式训练结束之前。四次正式训练（编号 61–64，--tag main）各从塔罗牌阶段的一个最终策略（41–44）出发，一直打到输或者通关，
每打过一个底注的 Boss 都给分，越往后给得越多。区间按训练配对、用 t 分布算；开局互不重复，所以区间也包含了牌局的运气。

- 主判据：平均每局打过几个底注（就是 P1 到 P8 相加），练完的减起点的，95% 区间在 0 以上才算有提高。
- P1 到 P8 各变了多少也都列出来。前两个底注的通过率可能会掉一点，照实写，不算进判据。
- 不给买塔罗牌：同一个策略，但是商店里看不到塔罗牌和塔罗包。看牌组改造在后期值多少。

每个组合的前 4,096 局从开局种子逐步重放核对，起点和练完的还按底注统计打法、牌组和账本（journey）。
"""

import gzip
import json
import pickle
import sys

import numpy as np

from ..ante_two import DATA
from ..crew import tour
from ..replay import goods, network, store
from ..splits import CONFIRM5
from ..text import table
from .confirm import interval
from .journey import ANTES, journey

REPLAYED, GAMES = 4096, len(CONFIRM5) // 4
RUNS = (61, 62, 63, 64)  # 这一阶段的四次训练。后来别的阶段也用过 main 这个标签
OUT = DATA / "confirm5"
START, FULL, BAN = "起点", "练到第八底注", "不给买塔罗牌"


def cases(tag="main"):
    """{训练编号: {名目: (用哪次训练的策略, 商店开放到哪一档)}}，不写哪一档就和训练时一样，见 replay.goods。"""
    out = {}
    for path in sorted(DATA.glob(f"T8-*-{tag}/config.json")):
        cfg, final = json.loads(path.read_text()), path.parent.name
        if cfg["seed"] not in RUNS:
            continue
        out[cfg["seed"]] = {
            START: (cfg["start"], None),
            FULL: (final, None),
            BAN: (final, 0),
        }
    return out


def load(seed, name, out=OUT):
    return np.load(out / f"{seed}-{name}.npz")["stage"]


def cleared(stage):
    """打过第 1 到第 8 个底注的比例，最后一项是平均打过几个。"""
    p = [(stage >= 3 * a).mean() for a in ANTES]
    return np.array([*p, sum(p)])


def luck(p, n):
    """cleared 的每个数自己的标准误：打 n 局，全凭牌局的运气会差多少。p 一行一次训练，前面是过各底注的比例，最后一列是平均过几个。"""
    far = p[:, :-1]
    spread = (far * (2 * np.arange(far.shape[1]) + 1)).sum(1) - p[:, -1] ** 2  # 过了几个底注的方差
    return np.sqrt(np.concatenate([far * (1 - far), spread[:, None]], 1) / n)


def gather(todo, *names, out=OUT):
    """每次训练一行：打过各底注的比例，和平均打过几个。names 里有两个名目时返回两者之差。"""
    x = [np.array([cleared(load(s, n, out)) for s in todo]) for n in names]
    return x[0] if len(x) == 1 else x[0] - x[1]


def main(todo=None, unused=CONFIRM5, out=OUT, pairs=((FULL, START), (FULL, BAN))):
    """todo 见 cases，unused 是这个阶段专用的开局，结果存进 out，pairs 是汇总时拿哪个减哪个，第一对是主判据。"""
    out.mkdir(exist_ok=True)
    todo, chosen = todo or cases(), [int(s) for s in sys.argv[1:]]
    for seed in chosen or todo:
        for name, (run, level) in todo[seed].items():
            path = out / f"{seed}-{name}.npz"
            if path.exists():
                continue
            roots = unused[seed % 4 * GAMES :][:GAMES]
            logs, stage = tour(network(run), store(run, raw=True), goods(run) if level is None else level, roots)
            (out / f"{seed}-{name}-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps(logs), 4))  # 留着给 anatomy 逐个盲注拆开看
            n, again = journey(roots[:REPLAYED], logs[:REPLAYED])
            assert (again == stage[:REPLAYED]).all(), "重放和对局时的记录对不上"
            path.with_suffix(".pkl").write_bytes(pickle.dumps(n))
            if name == FULL:  # 走得最远的一局留下完整记录，报告里逐个盲注写出来
                far = int(stage.argmax())
                (out / f"{seed}-farthest.pkl").write_bytes(pickle.dumps((roots[far], logs[far], int(stage[far]))))
            np.savez_compressed(path, root=np.array(roots), stage=stage)
            print(f"训练 {seed} {name}：" + " ".join(f"{p:.1%}" for p in cleared(stage)[:-1]) + f"，平均打过 {cleared(stage)[-1]:.2f} 个底注", flush=True)
    if chosen:
        return
    names = list(next(iter(todo.values())))
    head = ["", *(f"过第 {a} 底注" for a in ANTES), "平均打过几个"]
    show = lambda x, sign="": [*("{:{s}.1%} [{:{s}.1%}, {:{s}.1%}]".format(*interval(c), s=sign) for c in x.T[:-1]), "{:{s}.2f} [{:{s}.2f}, {:{s}.2f}]".format(*interval(x[:, -1]), s=sign)]
    print("\n".join(table(head, [[n, *show(gather(todo, n, out=out))] for n in names] + [[f"{a}减{b}", *show(gather(todo, a, b, out=out), "+")] for a, b in pairs])))
    d = gather(todo, *pairs[0], out=out)[:, -1]
    print(f"主判据：平均多打过 {'{:+.2f} [{:+.2f}, {:+.2f}]'.format(*interval(d))} 个底注，{(d > 0).sum()}/{len(d)} 次训练为正")


if __name__ == "__main__":
    main()
