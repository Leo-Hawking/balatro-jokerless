"""联合训练的确认实验：没用过的 16,384 个开局。

    python -m training.studies.confirm_joint 21 22 23 24 &   # 打这几个种子的全部组合，两个进程可以并行
    python -m training.studies.confirm_joint                 # 补齐没打的，再汇总。结果写进 data/training/confirm3/

以下约定写在看到结果之前。同一个种子的几次训练从同一个旧出牌网络出发，区间都按种子配对、用 t 分布算：

- 比较（种子 21–28，各练 50 次更新，出牌决策数相同）：加 Boss 练习的 P2 减去纯新局的 P2，看值不值得练 Boss。
- 冻结对照（种子 21–24，纯新局，出牌学习率为 0，只训练商店）：纯新局的 P2 减去它的 P2，看出牌要不要一起练。
- 最终设置（种子 31–34，新的训练种子，练 200 次更新），主判据：P2 减去它的起点（旧出牌 + 按价值买星球）的 P2。
- 提高来自哪一边：旧出牌、新出牌分别配按价值买的规则和新商店，四种组合打同一批开局。
- 新商店和我手写得最好的规则（按价值买，留 5 元，其余拿去刷新）比，出牌都用新网络。

每个组合的前 4,096 局从根种子逐步重放核对，最终设置和起点还统计打法。
"""

import json
import pickle
import sys

import numpy as np

from ..ante_two import DATA
from ..replay import play, policy, store, tally
from ..runner import by_value
from ..splits import CONFIRM3
from ..text import table
from .confirm import interval
from .probe import reroll
from .study import study

REPLAYED = 4096
OUT = DATA / "confirm3"
RULES = {"value": by_value, "reroll": reroll(5)}
OLD, NEW = "旧出牌+按价值", "新出牌+新商店"
CONTRASTS = (
    ("联合训练比起点", NEW, OLD), ("旧出牌只换新商店", "旧出牌+新商店", OLD), ("按价值买，只换新出牌", "新出牌+按价值", OLD),
    ("有了新商店，再换新出牌", NEW, "旧出牌+新商店"), ("新商店比最好的手写规则", NEW, "新出牌+最好的规则"),
)  # fmt: skip


def runs(*tags):
    """{种子: {标签: 运行名, "start": 旧出牌网络}}，只取这些标签都跑完的种子。"""
    found = {}
    for path in DATA.glob("J-*/run.md"):
        cfg = json.loads((path.parent / "config.json").read_text())
        if cfg["tag"] in tags:
            found.setdefault(cfg["seed"], {"start": cfg["start"]})[cfg["tag"]] = path.parent.name
    return {s: r for s, r in sorted(found.items()) if len(r) == len(tags) + 1}


def cases():
    """{种子: {名目: (出牌, 商店, 是否统计打法)}}。"""
    pairs = {s: {"加 Boss 练习": (r["practice50"], r["practice50"], False), "纯新局": (r["plain50"], r["plain50"], False)} for s, r in runs("practice50", "plain50").items()}
    for s, r in runs("frozen50").items():
        pairs[s]["冻结出牌"] = (r["frozen50"], r["frozen50"], False)
    final = {
        s: {
            OLD: (r["start"], "value", True), NEW: (r["final"], r["final"], True), "新出牌+按价值": (r["final"], "value", False),
            "旧出牌+新商店": (r["start"], r["final"], False), "新出牌+最好的规则": (r["final"], "reroll", False),
        } for s, r in runs("final").items()
    }  # fmt: skip
    return pairs | final


def load(seed, name):
    return np.load(OUT / f"{seed}-{name}.npz")["stage"]


def main():
    OUT.mkdir(exist_ok=True)
    todo, chosen = cases(), [int(s) for s in sys.argv[1:]]
    for seed in chosen or todo:
        for name, (player, shop, styled) in todo[seed].items():
            path = OUT / f"{seed}-{name}.npz"
            if path.exists():
                continue
            logs, s = play(CONFIRM3, policy(player), RULES.get(shop), "ante2", shop=None if shop in RULES else store(shop))
            counts = tally(CONFIRM3[:REPLAYED], logs, s)  # 逐步重放，对不上会报错
            if styled:
                path.with_suffix(".pkl").write_bytes(pickle.dumps({"tally": counts, "study": study(CONFIRM3[:REPLAYED], logs)}))
            np.savez_compressed(path, root=np.array(CONFIRM3), stage=s)
            print(f"种子 {seed} {name}：P1 {(s >= 3).mean():.2%} P2 {(s == 6).mean():.2%}", flush=True)
    if chosen:
        return
    show = lambda x: "{:.1%} [{:.1%}, {:.1%}]".format(*interval(x))
    for group, contrasts in ((("加 Boss 练习", "纯新局"), (("加 Boss 练习比纯新局", "加 Boss 练习", "纯新局"),)), (("冻结出牌", "纯新局"), (("一起练比冻结出牌", "纯新局", "冻结出牌"),)), ((OLD, "新出牌+按价值", "旧出牌+新商店", "新出牌+最好的规则", NEW), CONTRASTS)):
        seeds = [s for s, r in todo.items() if group[0] in r]
        if not seeds:
            continue
        p1, p2 = ({n: np.array([(load(s, n) >= k).mean() for s in seeds]) for n in group} for k in (3, 6))
        print("\n".join(table(["组合", *(f"种子 {s}" for s in seeds), "平均 P2", "平均 P1"], [[n, *(f"{x:.1%}" for x in p2[n]), show(p2[n]), show(p1[n])] for n in group])))
        for title, a, b in contrasts:
            d = p2[a] - p2[b]
            print(f"- {title}：" + "{:+.1%} [{:+.1%}, {:+.1%}]".format(*interval(d)) + f"，{(d > 0).sum()}/{len(d)} 个种子为正")


if __name__ == "__main__":
    main()
