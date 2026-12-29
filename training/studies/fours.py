"""点数集中的牌组，策略会不会用：开局就送，看它打什么、走多远，再和两条笨规则比。

    python -m training.studies.fours 101 102 103   # 三档牌组 × 四种打法，每格每次训练 256 局，三次训练约 10 分钟
    python -m training.studies.fours               # 只读存好的结果

headstart 量出送点数集中的牌组没有好处。可能是这种牌组本来就不强，也可能是它不会用。两条笨规则：
“专打四条”只换战斗里的打法，有四条以上就打分最高的，没有就把不是主点数的牌弃掉（formed.specialist），商店仍由策略自己决定。
“专打四条，也专升四条”再加一条：商店里见到升四条、五条的星球牌就拿。连这么笨的都走得更远，就是不会用。
送的牌组和 headstart 一样：3、6、9 成分别是同一个点数 8、12、16 张。
"""

import argparse
import pickle
from collections import Counter

import numpy as np
import torch
from balatro_rl import HANDS

from ..crew import Crew, drive
from ..encoding import H
from ..plans import NAMES, PLANS
from ..replay import HAND, goods, network, store
from ..shopnet import FRESH, KINDS, NEW_KINDS
from ..splits import CONFIRM7
from ..tarot import decide
from ..text import table
from .confirm import interval
from .confirm_plans import OLD, RUNS, cases
from .formed import follow, specialist
from .headstart import OUT, ROOM, SHARES, given

GAMES, COUNTED, RANK = 256, 128, PLANS.index("rank")
WAYS = (NAMES[0], f"指定{NAMES[RANK]}", "专打四条", "专打四条，也专升四条")
EARLY, ALL = -1, 4  # formed.follow 的 stop：数到第 3 底注为止，和数到底
SELL = FRESH + 1 + NEW_KINDS["sell"]


def raise_fours(x, act, ids, first):
    """第 first 局起，商店里见到升五条、四条的星球牌就拿，五条优先，别的照策略自己的选。"""
    for hand in ("Four of a Kind", "Five of a Kind"):
        here = x.valid & (x.item[..., len(KINDS) + H[hand]] > 0) & (x.item[..., SELL] == 0) & (x.item[..., KINDS["pick"]] + x.item[..., KINDS["buy_and_use"]] > 0)
        act = torch.where(here.any(1) & (torch.as_tensor(ids, device=act.device) >= first), here.long().argmax(1), act)
    return act


@torch.no_grad()
def run(seed):
    """{(几成, 怎么打): (每局走到第几个盲注, 前 3 个底注打了什么, 整局打了什么)}。"""
    name, roots, out = cases(seed)[f"{OLD}·{NAMES[0]}"][0], CONFIRM7[seed % 4 * 2 * 2048 :][:GAMES], {}
    play, shop, crew, rule = network(name), store(name, raw=True), Crew(goods(name), 8), specialist("Four of a Kind")
    cells = [(share, r, given(np.random.default_rng((r, RANK)), RANK, share)) for share in SHARES for r in roots]
    for ways, fight in ((WAYS[:2], lambda x, _: decide(x, play).greedy()), (WAYS[2:], lambda x, _: rule(x))):  # 两种打法一批，省时间
        starts = [(r, {"deck": deck}, 1.0, RANK * (way == WAYS[1])) for way in ways for _, r, deck in cells]
        first = len(cells) if WAYS[3] in ways else len(starts)
        crew.start(starts)
        drive(play, shop, crew, lambda x, ids: raise_fours(x, shop(x).logp.argmax(1), ids, first), fight)
        done, logs = crew.results(), crew.logs()
        for k, (way, share) in enumerate((w, s) for w in ways for s in SHARES):
            at = range(k * GAMES, (k + 1) * GAMES)
            some = [starts[i] for i in at[:COUNTED]], [logs[i] for i in at[:COUNTED]]
            out[share, way] = np.array([done[i]["stage"] for i in at]), follow(*some, stop=EARLY)[1], follow(*some, stop=ALL)[1]
    crew.close()
    return out


def gather(seeds=RUNS):
    return [pickle.loads((OUT / f"fours-{s}.pkl").read_bytes()) for s in seeds]


def far(found, share, way):
    """平均过几个底注，每次训练一个数。"""
    return np.array([(x[share, way][0] // 3).mean() for x in found])


def tell(found):
    big = ("Four of a Kind", "Five of a Kind", "Flush House", "Flush Five")
    say = lambda x: "{:+.2f}（{:+.2f} 到 {:+.2f}）".format(*interval(x)).replace("-", "−") if len(x) > 1 else f"{x[0]:+.2f}".replace("-", "−")
    rows = []
    for share in SHARES:
        for way in WAYS:
            hands = [sum((x[share, way][k] for x in found), Counter()) for k in (1, 2)]
            part = lambda h, names: f"{sum(h[n] for n in names) / sum(h.values()):.0%}"
            rows.append([f"{4 + round(ROOM[RANK] * share)} 张，{way}", f"{far(found, share, way).mean():.2f}", "" if way == WAYS[0] else say(far(found, share, way) - far(found, share, WAYS[0])),
                         part(hands[0], big), part(hands[1], big), *(part(hands[1], [h]) for h in ("Straight", "Flush"))])  # fmt: skip
    return table(["同一个点数几张，怎么打", "平均过几个底注", f"比{WAYS[0]}多过几个", "四条以上，前 3 个底注", "四条以上，整局", *(f"{HAND[h]}，整局" for h in ("Straight", "Flush"))], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    assert set(HAND) >= set(HANDS)
    for seed in args.seeds:
        file = OUT / f"fours-{seed}.pkl"
        if not file.exists():
            file.write_bytes(pickle.dumps(run(seed)))
        print(f"训练 {seed}：" + "；".join(f"{4 + round(ROOM[RANK] * s)} 张，{w} {(x[0] // 3).mean():.2f}" for (s, w), x in pickle.loads(file.read_bytes()).items()), flush=True)
    if not args.seeds:
        print("\n".join(tell(gather())))


if __name__ == "__main__":
    main()
