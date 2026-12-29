"""改花色的来源多一些，能不能改得更远、走得更远：都指定改花色，用固定规则把它漏掉的来源补上，别的照它自己的打。

    python -m training.studies.supply 101 102 103   # 两档各 2,048 局，三次训练约 6 分钟
    python -m training.studies.supply               # 只读存好的结果

数过第一次训练的牌局：指定改花色时，每局货架上单卖的、对得上主花色的塔罗牌有 1.71 张，它只买 0.28 张；包里的 1.62 张大多拿了。
商店网络靠“往后看一步涨多少”知道一张牌能不能帮着改花色，这个数只给卡包里的牌算，货架上单卖的没有，所以指定不指定改花色，它在货架前的做法都一样。

第一档：货架上、包里对得上主花色的一定拿，拿到就用。第二档：再加上货架前有买得起的塔罗包就开。
改得更多也走得更远，说明卡在来源上；改得更多却没有走得更远，说明就算有来源也不划算。和 confirm_plans 打过的同一批开局成对比较。
"""

import argparse
import pickle

import numpy as np
import torch

from ..crew import HELPERS, always
from ..plans import NAMES
from ..shopnet import MID_ITEM_F
from ..splits import CONFIRM7
from ..text import table
from .confirm import interval
from .confirm_plans import GAMES, HOME, OLD, OUT, RUNS, cases, path, play_out, take_apart

FREE, SUIT = NAMES[:2]
ARMS = ("货架上对得上的也买", "再加上见到塔罗包就开")
ARCANA_COL = MID_ITEM_F - 5  # 商店网络的输入里，这个选项是不是塔罗包


def rules(n):
    """(改商店的选择, 改战斗的选择)。前 n 局是第一档，后面的是第二档。"""
    take, use = always(HELPERS["suit"])

    def buy(x, act, ids):
        pack = x.valid & (x.item[..., ARCANA_COL] > 0) & (torch.as_tensor(ids, device=act.device) >= n)[:, None]
        return take(x, torch.where(pack.any(1), pack.long().argmax(1), act))  # 对得上的牌先拿，再开包

    return buy, use


def gather(seeds=RUNS):
    """{名目: 每次训练一份 {stage, homes, did}}。前两行是它自己决定的，取 confirm_plans 的。"""
    own = lambda s, way: pickle.loads(path(s, f"{OLD}·{way}", ".pkl").read_bytes()) | {k: np.load(path(s, f"{OLD}·{way}"))[k] for k in ("stage", "built")}
    return {way: [own(s, way) for s in seeds] for way in (FREE, SUIT)} | {arm: [pickle.loads((OUT / f"supply-{s}-{arm}.pkl").read_bytes()) for s in seeds] for arm in ARMS}


def far(x):
    return np.array([(p["stage"] // 3).mean() for p in x])


def tell(got, ante=5):
    """每种做法一列。"""
    did = lambda x, kind, what: np.mean([sum(v for k, v in p["did"].items() if k[1] == kind and k[2] in what) / len(p["stage"]) for p in x])
    suit = lambda x: np.mean([p["homes"][p["homes"][:, 1] == ante][:, HOME.index("suit")].mean() for p in x])
    say = lambda x: "{:+.2f}（{:+.2f} 到 {:+.2f}）".format(*interval(x)).replace("-", "−")
    ways = got.items()
    rows = [
        ["开几个塔罗包", *(f"{did(x, 'pack', ('arcana',)):.1f}" for _, x in ways)],
        ["货架上单买几张改花色的", *(f"{did(x, 'tarot', HELPERS['suit']):.2f}" for _, x in ways)],
        ["一共用几张改花色的", *(f"{did(x, 'used', HELPERS['suit']):.2f}" for _, x in ways)],
        [f"到第 {ante} 底注，最多的花色占几成", *(f"{suit(x):.0%}" for _, x in ways)],
        ["最后改到几成", *("–" if name == FREE else f"{np.mean([p['built'].mean() for p in x]):.0%}" for name, x in ways)],
        ["平均过几个底注", *(f"{far(x).mean():.2f}" for _, x in ways)],
        [f"比{SUIT}、它自己决定多过几个", *("" if name in (FREE, SUIT) else say(far(x) - far(got[SUIT])) for name, x in ways)],
        [f"比{FREE}多过几个", *("" if name == FREE else say(far(x) - far(got[FREE])) for name, x in ways)],
    ]
    return table(["", f"{FREE}，它自己决定", f"{SUIT}，它自己决定", *ARMS], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    for seed in args.seeds:
        files, roots = [OUT / f"supply-{seed}-{arm}.pkl" for arm in ARMS], CONFIRM7[seed % 4 * 2 * GAMES :][:GAMES]
        if all(f.exists() for f in files):
            continue
        whole = play_out(cases(seed)[f"{OLD}·{SUIT}"][0], 1, [*roots] * len(ARMS), rules=rules(GAMES))
        for k, (arm, file) in enumerate(zip(ARMS, files)):
            logs, stage, made = (x[k * GAMES : (k + 1) * GAMES] for x in whole)
            file.write_bytes(pickle.dumps(take_apart(roots, logs) | {"stage": stage, "built": made}))
            print(f"训练 {seed}，{SUIT}，{arm}：平均过 {(stage // 3).mean():.2f} 个底注，牌组改到 {made.mean():.1%}", flush=True)
    if not args.seeds:
        print("\n".join(tell(gather())))


if __name__ == "__main__":
    main()
