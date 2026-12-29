"""解释完整对局策略的三组小实验，结果存进这次训练自己的目录，报告会用到。

    python -m training.studies.full_evidence T8-T41-s61-main                  # 三组都做，约 10 分钟。--games 调小就快，误差也大
    python -m training.studies.full_evidence T8-T41-s61-main --only 玻璃 钢铁  # 只量名字里有这些字的

- 白送：开局多给一样东西，什么时候用、怎么用由策略自己定，看平均多打过几个底注。用来决定下一步往商店里加什么。
- 说错底注：牌局不变，只骗网络。骗商店网络时底注编号和目标分一起换，让它一直按那个底注的样子买东西；
  骗出牌网络时只换底注编号，目标分照实说，不然它连一手能不能过关都会看错。掉得越多，说明按底注换打法越有用。
- 新旧拼接：前两个底注和后面的底注分别用训练前或训练后的策略，看进步来自哪一段。

只看差值，不算成绩：用的是探路专用的开局（splits.PROBE），每次训练打自己的一批。
"""

import argparse
import json

import numpy as np
from balatro_rl import SUITS, Env

from ..ante_two import DATA
from ..encoding import SLOTS
from ..replay import policy, store
from ..runner import Game, play_all
from ..text import table
from .probe import GOODS, VOUCHERS, changed
from .tarot_evidence import block
from .whatif import amounts, moved

GAMES, GOAL, EARLY = 1024, 8, 2
NOTHING = "什么都不送"
STARTS = {
    NOTHING: None,
    "多 6 元": GOODS["多 6 元"],
    "4 张 A 变成玻璃牌": changed([(s, 14) for s in SUITS], "m_glass"),
    "4 张 2 变成钢铁牌": changed([(s, 2) for s in SUITS], "m_steel"),
    **{name: start for name, start in GOODS.items() if name.startswith(("标准包", "幻灵"))},
    **{name: start for name, start in VOUCHERS.items() if start},
}
SHOP_TOLD, PLAY_TOLD = (1, 2, 3, 5, 8), (1, 8)
MIXES = {"全程用起点策略": {"early": False, "late": False}, "前两个底注换回起点策略": {"early": False}, "第三底注起换回起点策略": {"late": False}}


def relay(first, then, last=EARLY):
    """前 last 个底注用 first，后面用 then。两者都是出牌函数，或者都是商店函数。"""

    def act(obs, *envs):
        out = [None] * len(obs)
        for f, mine in ((first, [i for i, o in enumerate(obs) if o["ante"] <= last]), (then, [i for i, o in enumerate(obs) if o["ante"] > last])):
            if mine:
                got = f(*([x[i] for i in mine] for x in (obs, *envs)))
                for i, a in zip(mine, got if envs else zip(*got)):  # 出牌函数返回两列，商店函数返回一列
                    out[i] = a
        return out if envs else tuple(zip(*out))

    return act


def climb(run, roots, start=None, shop_told=None, play_told=None, early=True, late=True):
    """每局打过几个盲注（0 到 24）。start 是开局白送的东西；两个 told 是告诉商店网络、出牌网络的底注，不给就照实说；
    early、late 为假时，前两个底注、后面的底注换回这次训练的起点策略。"""
    base, old = amounts() if shop_told else None, None if early and late else json.loads((DATA / run / "config.json").read_text())["start"]
    player, keeper = (f(run) if early and late else relay(f(run if early else old), f(run if late else old)) for f in (policy, store))
    choose = (lambda obs: player([{**o, "ante": play_told} for o in obs])) if play_told else player
    shop = (lambda obs, envs: keeper([moved(o, shop_told, base) for o in obs], envs)) if shop_told else keeper
    games, stage = [Game(Env(r, start), None) for r in roots], np.zeros(len(roots), np.int8)
    for i, before, *_, cleared in play_all(games, choose, f"ante{GOAL}", shop):
        if cleared:
            stage[i] = 3 * (before["ante"] - 1) + SLOTS[before["next_blind"]] + 1
    return stage


def path(run, n=GAMES):
    return DATA / run / f"evidence-{n}.json"


def tests():
    """{名目: climb 的参数}。第一项是对照。"""
    lies = {**{f"商店一直以为是第 {a} 底注": {"shop_told": a} for a in SHOP_TOLD}, **{f"出牌一直以为是第 {a} 底注": {"play_told": a} for a in PLAY_TOLD}}
    return {**{name: {"start": s} for name, s in STARTS.items()}, **lies, **MIXES}


def load(run, n=GAMES):
    p = path(run, n)
    return {k: np.array(v) for k, v in json.loads(p.read_text()).items()} if p.exists() else {}


def gain(stage, base):
    """平均多打过几个底注，和按局算的标准误。"""
    d = stage // 3 - base // 3
    return d.mean(), d.std() / len(d) ** 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=GAMES)
    parser.add_argument("--only", nargs="*", default=[""], help="只量名字里有这些字的，对照总是要打")
    args = parser.parse_args()
    done, roots = {k: v.tolist() for k, v in load(args.run, args.games).items()}, block(args.run, args.games)
    for name, how in tests().items():
        if name not in done and (name == NOTHING or any(word in name for word in args.only)):
            done[name] = climb(args.run, roots, **how).tolist()
            path(args.run, args.games).write_text(json.dumps(done, ensure_ascii=False))
    base = np.array(done[NOTHING])
    rows = [[name, "{:+.2f} ±{:.2f}".format(*(x * y for x, y in zip(gain(np.array(s), base), (1, 1.96)))), *(f"{(np.array(s) >= 3 * a).mean():.1%}" for a in range(1, GOAL + 1))] for name, s in done.items()]
    print("\n".join(table([f"{args.run}，{len(base):,} 局", "平均多打过几个底注", *(f"过第 {a} 底注" for a in range(1, GOAL + 1))], rows)))


if __name__ == "__main__":
    main()
