"""塔罗牌训练的确认实验：每个训练种子打自己的 8,192 个没用过的开局，互不重复。

    python -m training.studies.confirm_tarot 41 42 &   # 打这几个种子的全部组合，两个进程可以并行
    python -m training.studies.confirm_tarot           # 补齐没打的，再汇总。结果写进 data/training/confirm4/

以下约定写在正式训练结束之前。训练种子 41–44 各从联合训练的一个最终策略（31–34）出发，各练两次：
一次能用塔罗牌，一次不能，其余设置完全相同。区间按种子配对、用 t 分布算；开局互不重复，所以区间也包含了牌局的运气。

- 主判据：能用塔罗牌的 P2 减去不能用的 P2，95% 区间在 0 以上才算塔罗牌有用。
- 只多练不加塔罗牌的 P2 减去起点的 P2：看提高里有多少只是多练的功劳。
- 学到的东西各值多少，都用练好的塔罗牌策略，每次只改一处，打同一批开局：
  不给买塔罗牌；到手后第一次能用就用（不会挑时机）；目标随便挑（不会挑牌）；不许开塔罗包。
- 看过前两次训练输掉的局以后补的一项：只剩最后一次出牌、最高分也不够时，先把塔罗牌用掉。用来估计“输了手里还有牌”值多少。
- 和手写规则比：起点策略不变，离店前有钱有空位就买一张要选牌的塔罗牌，留到第二底注 Boss，往后看一步挑目标用掉。

每个组合的前 4,096 局从根种子逐步重放核对，主要的几个还统计打法、账本、塔罗牌的去向，和全部 8,192 局的第二底注 Boss 战。
"""

import json
import pickle
import sys

import numpy as np
import torch
from balatro_rl import Env

from ..ante_two import DATA, snapshot
from ..encoding import encode
from ..evaluate import greedy
from ..replay import network, play, store, tally
from ..runner import entry_name
from ..shopnet import ARCANA, shopping
from ..splits import CONFIRM4
from ..tarot import AIMED, options, search
from ..text import table
from .confirm import interval
from .study import study
from .tarot_study import ledger, showdowns

REPLAYED, GAMES = 4096, 8192
OUT = DATA / "confirm4"
START, PLAIN, TAROT, RULE = "起点", "只多练", "加塔罗牌", "起点+手写的塔罗规则"
BAN, SOON, ANYWHERE, NO_PACKS, RESCUE = "不给买塔罗牌", "到手就用", "目标随便挑", "不开塔罗包", "最后一手先用掉"
CONTRASTS = (
    ("加塔罗牌比不加（主判据）", TAROT, PLAIN), ("只多练比起点", PLAIN, START), ("加塔罗牌比起点", TAROT, START), ("加塔罗牌比手写的塔罗规则", TAROT, RULE),
    ("买得到塔罗牌值多少", TAROT, BAN), ("会挑时机值多少", TAROT, SOON), ("会挑目标值多少", TAROT, ANYWHERE), ("塔罗包值多少", TAROT, NO_PACKS),
    ("最后一手先用掉，还能多过", RESCUE, TAROT),
)  # fmt: skip


def saver(net):
    """手写规则的用法：留到第二底注 Boss，一开打就把涨得最多的那张用掉，直到没有能涨的。"""
    own = greedy(net)

    def choose(obs):
        kinds, subs = map(list, own(obs))
        rows = [i for i, o in enumerate(obs) if o["consumables"] and entry_name(o) == "Boss2"]
        if rows:
            raw = encode([obs[i] for i in rows])
            aim, gain = search(net, raw, options(raw))
            best, k = gain.max(1)
            for i, j, a, g in zip(rows, k.tolist(), aim.gather(1, k[:, None])[:, 0].tolist(), best.tolist()):
                if g > 0:
                    kinds[i], subs[i] = 2 + j, a
        return kinds, subs

    return choose


def buyer(shop):
    """手写规则的买法：原来的商店策略要离店时，有钱有空位就买一张要选牌的塔罗牌。"""

    def choose(obs, envs):
        out = []
        for o, a in zip(obs, shop(obs, envs)):
            if a == ("leave_shop",) and len(o["consumables"]) < o["consumable_slots"]:
                a = next((("buy_card", i) for i, (key, cost) in enumerate(o["shop"]) if key in AIMED and cost <= o["dollars"]), a)
            out.append(a)
        return out

    return choose


def no_packs(shop_net, play_net):
    """练好的商店网络，但是当塔罗包不存在。"""
    shop = shopping(shop_net, play_net, True)
    return lambda obs, envs: shop([{**o, "shop_packs": [(None if k in ARCANA else k, c) for k, c in o["shop_packs"]]} for o in obs], envs)


def bosses(roots, logs):
    """每局第二底注的 Boss，没走到第二底注的是空串。"""
    out = []
    for root, log in zip(roots, logs):
        env, boss = Env(root), ""
        for a in log:
            if a[0] == "play_blind" and (o := env.observe())["ante"] == 2:
                boss = o["blinds"][2]
            env.step(a)
        out.append(boss)
    return np.array(out)


def cases():
    """{种子: {名目: (出牌函数, 商店函数, 是否统计打法)}}，都是调用时才装入网络。正式训练的 --tag 都是 main。"""
    out = {}
    for path in sorted(DATA.glob("T-*-main/config.json")):
        cfg, final = json.loads(path.read_text()), path.parent.name
        seed, start, plain = cfg["seed"], cfg["start"], final.replace("T-", "J-", 1)
        net = lambda name=final, **habit: greedy(network(name), snapshot(name)["config"]["draws"], **habit)
        out[seed] = {
            START: (lambda n=start: net(n), lambda n=start: store(n), True),
            PLAIN: (lambda n=plain: net(n), lambda n=plain: store(n), True),
            TAROT: (lambda n=final: net(n), lambda n=final: store(n), True),
            RULE: (lambda n=start: saver(network(n)), lambda n=start: buyer(store(n)), True),
            BAN: (lambda n=final: net(n), lambda n=final: shopping(store(n, raw=True)), False),
            SOON: (lambda n=final: net(n, soon=True), lambda n=final: store(n), False),
            ANYWHERE: (lambda n=final: net(n, anywhere=True), lambda n=final: store(n), False),
            NO_PACKS: (lambda n=final: net(n), lambda n=final: no_packs(store(n, raw=True), network(n)), False),
            RESCUE: (lambda n=final: net(n, rescue=True), lambda n=final: store(n), False),
        }
    return out


def load(seed, name, what="stage"):
    return np.load(OUT / f"{seed}-{name}.npz")[what]


def main():
    OUT.mkdir(exist_ok=True)
    todo, chosen = cases(), [int(s) for s in sys.argv[1:]]
    for seed in chosen or todo:
        for name, (player, shop, styled) in todo[seed].items():
            path = OUT / f"{seed}-{name}.npz"
            if path.exists():
                continue
            torch.manual_seed(0)  # “目标随便挑”要用到
            roots = CONFIRM4[seed % 4 * GAMES :][:GAMES]
            few = roots[:REPLAYED]
            logs, s = play(roots, player(), None, "ante2", shop=shop())
            counts = tally(few, logs, s)  # 逐步重放，对不上会报错
            if styled:
                path.with_suffix(".pkl").write_bytes(pickle.dumps({"tally": counts, "study": study(few, logs), "tarot": ledger(few, logs), "fights": showdowns(roots, logs)}))
            np.savez_compressed(path, root=np.array(roots), stage=s, boss=bosses(roots, logs))
            print(f"种子 {seed} {name}：P1 {(s >= 3).mean():.2%} P2 {(s == 6).mean():.2%}", flush=True)
    if chosen:
        return
    names, show = list(next(iter(todo.values()))), lambda x: "{:.1%} [{:.1%}, {:.1%}]".format(*interval(x))
    p1, p2 = ({n: np.array([(load(s, n) >= k).mean() for s in todo]) for n in names} for k in (3, 6))
    print("\n".join(table(["组合", *(f"种子 {s}" for s in todo), "平均 P2", "平均 P1"], [[n, *(f"{x:.1%}" for x in p2[n]), show(p2[n]), show(p1[n])] for n in names])))
    for title, a, b in CONTRASTS:
        d = p2[a] - p2[b]
        print(f"- {title}：" + "{:+.1%} [{:+.1%}, {:+.1%}]".format(*interval(d)) + f"，{(d > 0).sum()}/{len(d)} 个种子为正")


if __name__ == "__main__":
    main()
