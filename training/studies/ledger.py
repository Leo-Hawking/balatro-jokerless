"""把存好的牌局逐步重放，记四本账。只用处理器。

    python -m training.studies.ledger base main main-mean vote    # confirm10 里存好的名目，每个约 1 分钟，存成 data/training/answers/ledger-名目.npz

antes  每局每个底注一行：从上一个 Boss 打完的第一家店，到这个底注的 Boss 打完。列见 A
doors  每次选小盲、大盲：打还是跳。列见 D
packs  每个塔罗包、幻灵包：第一眼见到哪几张、最后拿了哪几张。每张牌一行：局、底注、下一个盲注、第几种牌（KEYS）、拿没拿、Boss
shelf  货架上每张牌一行：局、底注、下一个盲注、第几种牌、买得起吗、有空位吗、买没买、那时的钱、Boss
"""
import gzip
import multiprocessing
import pickle
import sys
import time

import numpy as np
from balatro_rl import HANDS, TAGS, Env

from ..ante_two import DATA
from ..encoding import SLOTS, TAROTS, table
from ..runner import PLANET_HAND
from .anatomy import clean
from .journey import main_hand, whole_deck
from .study import BOSS

BOSS, TAGS = list(BOSS), list(TAGS)
KEYS = [t["key"] for name in ("tarots", "planets", "spectrals") for t in table(name)]
K = {k: i for i, k in enumerate(KEYS)}
TAROT_KEYS = [k for k in KEYS if k in TAROTS]
VOUCHERS = [v["key"] for v in table("vouchers")]
A = ("game", "ante", "boss0", "boss1", "tag0", "tag1", "cash0", "cash1", "held0", "held1", "planet1", "slots1", "stored", "picked", "used_small", "used_big", "used_shop", "used_boss",
     "arcana", "celestial", "standard", "spectral", "rolls", "bought_vouchers", "skip0", "skip1", "rerolled", "won", "straight0", "flush0", "same0", "straight1", "flush1", "same1",
     "size0", "size1", "glass0", "glass1", "steel0", "steel1", "blue0", "suit0", "ends0", "glass_played", "glass_broken", "hanged", "thinned", "director", "hand1", "plays_boss", "discards_boss", "one1", "target1",
     "sold", "spent", "stage", "main0", "justice", "death", "end_cash")  # fmt: skip
D = ("game", "ante", "slot", "tag", "boss", "cash", "skip", "held", "step")
C = {c: i for i, c in enumerate(A)}
SAME = ("Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five")


def family(levels):
    return levels["Straight"], levels["Flush"], max(levels[h] for h in SAME)


def one(job):
    game, root, log, stage = job
    env, antes, doors, packs, shelf, held_kinds = Env(root), [], [], [], [], []
    row, fight, shown, pack = None, None, None, None  # fight：正在打哪个盲注；shown：货架上现在摆着的（第几行）；pack：正在拆的包
    for step, a in enumerate(log):
        o, kind = env.observe(), a[0]
        if row is None or o["ante"] != row[C["ante"]] and fight is None:  # 新的底注开始（象形文字退一个底注也算新的一行）
            deck, lv = whole_deck(o), family(o["levels"])
            row = [0.0] * len(A)
            antes.append(row)
            put = lambda **kw: [row.__setitem__(C[k], v) for k, v in kw.items()]
            put(game=game, ante=o["ante"], boss0=BOSS.index(o["blinds"][2]), boss1=-1, tag0=TAGS.index(o["skip_tags"][0]), tag1=TAGS.index(o["skip_tags"][1]), cash0=o["dollars"],
                held0=sum(k in TAROTS for k, _ in o["consumables"]), straight0=lv[0], flush0=lv[1], same0=lv[2], size0=len(deck), glass0=sum(c[2] == "m_glass" for c in deck), steel0=sum(c[2] == "m_steel" for c in deck),
                blue0=sum(c[4] == "Blue" for c in deck), suit0=max(sum(c[0] == s and c[2] != "m_stone" for c in deck) for s in ("Spades", "Hearts", "Clubs", "Diamonds")) / max(1, len(deck)),
                ends0=sum(c[1] in (2, 3, 4, 11, 12, 13, 14) for c in deck) / max(1, len(deck)), stage=stage, main0=HANDS.index(main_hand(o)))  # fmt: skip
        add = lambda k, v=1: row.__setitem__(C[k], row[C[k]] + v)
        slot = SLOTS[o["next_blind"]]
        boss = BOSS.index(o["blinds"][2])
        if o["phase"] == "shop":
            state = [(i, p) for i, p in o["shop"]]
            if shown is None or kind == "reroll" or shown[1] != o["round"]:
                pass
            if shown is None:
                shown = [[game, o["ante"], slot, K.get(i, -1), p <= o["dollars"], o["consumable_slots"] > len(o["consumables"]), 0, o["dollars"], boss, step] for i, p in state]
                shelf.extend(shown)
        if kind in ("buy_and_use", "buy_card"):
            key = o["shop"][a[1]][0]
            for r in shown:
                if r[3] == K.get(key, -1) and not r[6]:
                    r[6] = 1 if kind == "buy_and_use" else 2
                    break
            add("stored", kind == "buy_card" and key in TAROTS)
        if kind in ("reroll", "leave_shop", "open_pack"):
            if kind != "open_pack":
                shown = None
            add("rolls", kind == "reroll")
        if kind == "open_pack":
            name = o["shop_packs"][a[1]][0].split("_")[1]
            add(name if name in ("arcana", "celestial", "standard", "spectral") else "standard")
        if o["phase"] in ("tarot_pack", "spectral_pack"):
            if pack is None or sorted(r[3] for r in pack if not r[4]) != sorted(K.get(k, -1) for k in o["pack"]):  # 标签送的包会紧跟着上一个
                pack = [[game, o["ante"], slot, K.get(k, -1), 0, boss, o["dollars"]] for k in o["pack"]]
                packs.extend(pack)
            if kind == "pick":
                key = o["pack"][a[1]]
                [r for r in pack if r[3] == K.get(key, -1) and not r[4]][0][4] = 1
                add("picked", key in TAROTS)
        if o["phase"] not in ("tarot_pack", "spectral_pack", "planet_pack", "standard_pack"):
            pack = None
        if kind in ("use", "buy_and_use", "pick"):
            key = o["consumables"][a[1]][0] if kind == "use" else o["shop"][a[1]][0] if kind == "buy_and_use" else o["pack"][a[1]] if o["phase"] != "standard_pack" else ""
            if key in TAROTS:
                if kind == "use":
                    add({0: "used_small", 1: "used_big", 2: "used_boss"}[fight] if fight is not None else "used_shop")
                    held_kinds.append((game, o["ante"], 3 if fight is None else fight, K[key], boss))
                add("hanged", key == "c_hanged_man"), add("justice", key == "c_justice"), add("death", key == "c_death")
        if kind == "sell":
            add("sold")
        if kind == "buy_voucher":
            add("bought_vouchers")
        if kind == "reroll_boss":
            add("rerolled")
        if kind in ("play_blind", "skip_blind") and slot < 2:
            doors.append((game, o["ante"], slot, TAGS.index(o["skip_tags"][slot]), boss, o["dollars"], kind == "skip_blind", sum(k in TAROTS for k, _ in o["consumables"]), step))
            if kind == "skip_blind":
                add(f"skip{slot}")
        if kind == "play_blind" and slot == 2:
            deck, lv = whole_deck(o), family(o["levels"])
            put(boss1=boss, cash1=o["dollars"], held1=sum(k in TAROTS for k, _ in o["consumables"]), planet1=sum(k in PLANET_HAND for k, _ in o["consumables"]), slots1=o["consumable_slots"], straight1=lv[0], flush1=lv[1], same1=lv[2],
                size1=len(deck), glass1=sum(c[2] == "m_glass" for c in deck), steel1=sum(c[2] == "m_steel" for c in deck), director=any(v in ("v_directors_cut", "v_retcon") for v in o["vouchers"]),
                hand1=o["hand_size"], one1=clean(o["levels"]), target1=o["targets"][2])  # fmt: skip
            for k, _ in o["consumables"]:
                if k in TAROTS:
                    held_kinds.append((game, o["ante"], 4, K[k], boss))
        glass = 0
        if kind == "play":
            glass = sum(c is not None and c[2] == "m_glass" and not c[6] for i, c in enumerate(o["hand"]) if a[1] >> i & 1)
            add("glass_played", glass)
            add("plays_boss", fight == 2)
        add("discards_boss", kind == "discard" and fight == 2)
        for e in env.step(a)[2]:
            if e[0] == "blind_started":
                fight = slot
            elif e[0] in ("blind_defeated", "won", "lost"):
                if fight == 2:
                    put(won=e[0] != "lost")
                fight = None
            elif e[0] == "card_destroyed" and glass:
                add("glass_broken")
            elif e[0] == "card_destroyed":
                add("thinned")
            elif e[0] == "dollars_changed" and e[1] < 0 if len(e) > 1 and isinstance(e[1], (int, float)) else False:
                add("spent", -e[1])
    return [np.array(x, np.float32).reshape(-1, n) for x, n in ((antes, len(A)), (doors, len(D)), (packs, 7), (shelf, 10), (held_kinds, 5))]


if __name__ == "__main__":
    out = DATA / "answers"
    out.mkdir(exist_ok=True)
    with multiprocessing.get_context("fork").Pool(14) as pool:
        for name in sys.argv[1:]:
            t, parts, off = time.time(), [], 0
            for p in (1, 2, 3):
                f = DATA / "confirm10" / f"{name}-{p}"
                logs, z = pickle.loads(gzip.decompress(open(f"{f}-logs.pkl.gz", "rb").read())), np.load(f"{f}.npz")
                parts += pool.map(one, [(off + i, int(r), l, int(s)) for i, (r, l, s) in enumerate(zip(z["root"], logs, z["stage"]))], chunksize=16)
                off += len(logs)
            got = [np.concatenate(x) for x in zip(*parts)]
            np.savez_compressed(f"{out}/ledger-{name}.npz", games=off, **dict(zip(("antes", "doors", "packs", "shelf", "held"), got)))
            print(name, off, "局", [len(x) for x in got], f"{time.time() - t:.0f} 秒", flush=True)
