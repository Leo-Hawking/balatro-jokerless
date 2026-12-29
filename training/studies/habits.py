"""一个版本有哪些习惯：把考过的 8,192 局逐步重放，数几件教过它、或者想知道它学没学到的事。不训练，只用处理器，每个版本约 15 秒。

    python -m training.studies.habits mean0 r1-same r1-new    # 没数过的先数，再和第一个比，一局平均几次，成对相减

数法：
星球白丢    过关时手里留着的蓝封，比真的变出来的星球多几张（多半是槽满了）
腾槽        过关的那个盲注里，最后一手之前手里的蓝封比空槽多，先用掉了一张塔罗牌
拆包时用手里的牌  拆塔罗包、幻灵包时用掉一张槽位里的牌
先贴再抄    包里有死神、手里有正义或战车时，先用掉手里那张
最后一家店  第 8 底注 Boss 前的那家：离店时剩几元、在里面卖了几张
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
from ..tarot import AIMED

OUT = DATA / "habits"
KEEP = ("星球白丢", "蓝封变出的星球", "槽不够时先腾槽", "槽不够时没腾", "战斗中用掉塔罗牌", "拆包时用手里的牌", "包里有死神、手里有正义或战车", "其中先贴", "走到最后一家店", "最后一家店剩几元", "最后一家店卖几张", "跳过盲注", "刷新货架")
AT = {k: i for i, k in enumerate(KEEP)}


def watch(job):
    """一局 → KEEP 里每件事几次。"""
    root, log = job
    env, n, pasted = Env(int(root)), np.zeros(len(KEEP)), None
    for a in log:
        o, kind = env.observe(), a[0]
        phase, held = o["phase"], [k for k, _ in o["consumables"]]
        if kind == "use":
            if phase == "hand":
                n[AT["战斗中用掉塔罗牌"]] += 1
                blue = sum(1 for c in o["hand"] if c and c[4] == "Blue" and not c[6])
                n[AT["槽不够时先腾槽"]] += held[a[1]] in AIMED and blue > o["consumable_slots"] - len(held)
            elif phase in ("tarot_pack", "spectral_pack"):
                n[AT["拆包时用手里的牌"]] += 1
        if phase == "tarot_pack" and "c_death" in o["pack"] and {"c_justice", "c_chariot"} & {*held}:
            if pasted is None:  # 一个包只算第一步
                pasted = kind == "use" and held[a[1]] in ("c_justice", "c_chariot")
                n[AT["包里有死神、手里有正义或战车"]] += 1
                n[AT["其中先贴"]] += pasted
        elif phase != "tarot_pack":
            pasted = None
        last = o["ante"] == 8 and o["next_blind"] == "Boss" and phase == "shop"
        if last and kind == "sell":
            n[AT["最后一家店卖几张"]] += 1
        if last and kind == "leave_shop":
            n[AT["走到最后一家店"]] += 1
            n[AT["最后一家店剩几元"]] += o["dollars"]
        n[AT["跳过盲注"]] += kind == "skip_blind"
        n[AT["刷新货架"]] += kind == "reroll"
        events = env.step(a)[2]
        if kind == "play" and any(e[0] == "blind_defeated" for e in events):
            kept = sum(1 for i, c in enumerate(o["hand"]) if c and c[4] == "Blue" and not c[6] and not a[1] >> i & 1)
            got = sum(e[0] == "consumable_created" for e in events)
            n[AT["蓝封变出的星球"]] += got
            n[AT["星球白丢"]] += max(kept - got, 0)
            n[AT["槽不够时没腾"]] += kept > o["consumable_slots"] - len(held) and any(k in AIMED for k in held)
    return n


def count(name, workers=12):
    """数过就读存下的；考试重考过（文件比存下的新）就重数。"""
    if (f := OUT / f"{name}.npy").exists() and f.stat().st_mtime > rounds.path(name).stat().st_mtime:
        return np.load(f)
    begun, x = time.time(), np.load(rounds.path(name))
    logs = pickle.loads(gzip.decompress(rounds.path(name, tail="-logs.pkl.gz").read_bytes()))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        n = np.array(pool.map(watch, zip(x["root"], logs), chunksize=32))
    OUT.mkdir(exist_ok=True)
    np.save(f, n)
    print(f"{name}：{len(logs):,} 局，{time.time() - begun:.0f} 秒", flush=True)
    return n


def tell(names):
    """每件事一局平均几次，后面的版本和第一个比：(名目, 第一个的平均, [(平均, (差, 误差))])。
    最后一家店的两项只算走到那里的局；各版本走到的不是同一批局，所以不成对，误差按两边各算各的合起来。"""
    every, out = {k: count(k) for k in names}, []
    first = every[names[0]]
    for i, k in enumerate(KEEP):
        if k.startswith("最后一家店"):
            there = [x[x[:, AT["走到最后一家店"]] > 0, i] for x in every.values()]
            mean, wide = [float(x.mean()) if len(x) else 0.0 for x in there], [float(x.var() / max(len(x), 1)) if len(x) else 0.0 for x in there]
            out.append((k, mean[0], [(m, (m - mean[0], 1.96 * (w + wide[0]) ** 0.5)) for m, w in zip(mean[1:], wide[1:])]))
        else:
            out.append((k, first[:, i].mean(), [(every[n][:, i].mean(), rounds.versus(every[n][:, i], first[:, i], 1)) for n in names[1:]]))
    return out


def main():
    names = sys.argv[1:] or ["mean0"]
    rows = [[k, f"{base:.3f}", *(f"{m:.3f}（{d:+.3f} ±{e:.3f}）" for m, (d, e) in rest)] for k, base, rest in tell(names)]
    print("\n".join(text.table(["一局平均几次", *names], rows)))


if __name__ == "__main__":
    main()
