"""全部动作放开以后，新动作用得多不多，天文台学会没有。把考过的整局逐步重放，只数，不训练，也不问网络，每个版本约 20 秒。

    python -m training.studies.opened one-mean win          # 写考试的名目；--fresh 在前面时看确认最终版的那批开局

数法：
主力星球      等级最高的那种牌型的星球（一样高看打过几次）
买得起天文台  店里摆着、钱够，同一家店只算一次
天文台的倍数  打出去的那一手，因为槽位里留着星球，倍率乘了多少
"""

import gzip
import multiprocessing
import pickle
import sys
import time

import numpy as np
from balatro_rl import Env

from .. import rounds, text
from ..ante_two import DATA
from ..encoding import OBSERVATORY
from ..runner import PLANET_HAND

OUT = DATA / "opened"
NEW = ("买星球牌留着", "天体包里不拿", "选盲注时用牌", "选盲注时卖牌", "拆包时卖牌", "买货架上的游戏牌", "提前重置 Boss")
CARDS = ("v_magic_trick", "v_illusion", "v_omen_globe", "v_directors_cut", "v_retcon", OBSERVATORY)
MORE = ("有望远镜", "有天文台", "买得起天文台", "其中买了", "有天文台时打的盲注", "开打时留着主力星球", "有天文台时出的牌", "其中乘上了", "天文台倍数的对数")
KEEP = (*NEW, *CARDS, *MORE)
AT = {k: i for i, k in enumerate(KEEP)}
STAR = 1.5  # 每张乘多少，tables/vouchers.json


def main_of(o):
    return max(o["levels"], key=lambda h: (o["levels"][h], o["times_played"][h]))


def watch(job):
    """一局 → KEEP 里每件事几次。"""
    root, log = job
    env, n, shop = Env(int(root)), np.zeros(len(KEEP)), None
    more = lambda k, by=1: n.__setitem__(AT[k], n[AT[k]] + by)
    for a in log:
        o, kind = env.observe(), a[0]
        phase, eye = o["phase"], OBSERVATORY in o["vouchers"]
        if phase == "shop":
            offer = next((cost for k, cost in o["shop_vouchers"] if k == OBSERVATORY), None)
            if offer is not None and o["dollars"] >= offer and shop != o["round"]:
                shop = o["round"]
                more("买得起天文台")
            if kind == "buy_card":
                key = o["shop"][a[1]][0]
                more("买货架上的游戏牌", isinstance(key, tuple)), more("买星球牌留着", not isinstance(key, tuple) and key in PLANET_HAND)
            if kind == "buy_voucher":
                key = o["shop_vouchers"][a[1]][0]
                if key in CARDS:
                    more(key)
                more("其中买了", key == OBSERVATORY)
        more("天体包里不拿", phase == "planet_pack" and kind == "skip_pack")
        more("选盲注时用牌", phase == "blind_select" and kind == "use"), more("选盲注时卖牌", phase == "blind_select" and kind == "sell")
        more("拆包时卖牌", phase.endswith("_pack") and kind == "sell"), more("提前重置 Boss", phase == "blind_select" and kind == "reroll_boss")
        events = env.step(a)[2]
        if kind == "play_blind" and eye:
            star = [k for k, h in PLANET_HAND.items() if h == main_of(o)]
            more("有天文台时打的盲注"), more("开打时留着主力星球", sum(k in star for k, _ in o["consumables"]))
        if kind == "play" and eye:
            hand = next(e[1] for e in events if e[0] == "hand_scored")
            held = sum(PLANET_HAND.get(k) == hand for k, _ in o["consumables"])
            more("有天文台时出的牌"), more("其中乘上了", held > 0), more("天文台倍数的对数", held * np.log(STAR))
    last = env.observe()["vouchers"]
    more("有望远镜", "v_telescope" in last), more("有天文台", OBSERVATORY in last)
    return n


def count(name, fresh=False, workers=10):
    """一局一行。数过就读存下的；考试重考过就重数。"""
    f, source = OUT / f"{name}{'-final' if fresh else ''}.npy", rounds.path(name, fresh)
    if f.exists() and f.stat().st_mtime > source.stat().st_mtime:
        return np.load(f)
    begun, logs = time.time(), pickle.loads(gzip.decompress(rounds.path(name, fresh, tail="-logs.pkl.gz").read_bytes()))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        n = np.array(pool.map(watch, zip(np.load(source)["root"], logs), chunksize=32))
    OUT.mkdir(exist_ok=True)
    np.save(f, n)
    print(f"{name}：{len(logs):,} 局，{time.time() - begun:.0f} 秒", flush=True)
    return n


def summary(n):
    """一局平均几次；天文台那几项换成比例。"""
    s = dict(zip(KEEP, n.sum(0)))
    rate = lambda a, b: s[a] / max(s[b], 1)
    return {k: s[k] / len(n) for k in (*NEW, *CARDS)} | {
        "有望远镜的局": s["有望远镜"] / len(n), "有天文台的局": s["有天文台"] / len(n), "摆着又买得起天文台时买它": rate("其中买了", "买得起天文台"),
        "有天文台时，开打前留着几张主力星球": rate("开打时留着主力星球", "有天文台时打的盲注"), "有天文台时，出的牌乘上了的": rate("其中乘上了", "有天文台时出的牌"),
        "有天文台时，倍率平均乘多少": float(np.exp(rate("天文台倍数的对数", "有天文台时出的牌"))),
    }  # fmt: skip


def main():
    fresh = "--fresh" in sys.argv
    names = [x for x in sys.argv[1:] if x != "--fresh"]
    told = {k: summary(count(k, "final" if fresh else False)) for k in names}
    print("\n".join(text.table(["一局平均", *names], [[k, *(f"{told[n][k]:.3f}" for n in names)] for k in told[names[0]]])))


if __name__ == "__main__":
    main()
