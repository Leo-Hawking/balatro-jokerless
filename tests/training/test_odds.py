"""算概率的弃法：凑齐的机会和手算的一样；只改“要弃牌、手里还没有主力”的局面；要留的、钢铁牌不弃，被强制选中的一定弃；最好的机会不比它自己的差。"""

import math

import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training.baselines import chase  # noqa: E402
from training.encoding import C, CODE, DEVICE, GRID, N_DECK, NUMS, PAD, H, Raw, encode, preview, rules, width  # noqa: E402
from training.studies import odds  # noqa: E402

S, D = "Spades", "Diamonds"
RANKS = {"T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}


def card(text, enh=None):
    """"S5" → 牌的编号。"""
    suit = {"S": S, "D": D, "H": "Hearts", "C": "Clubs"}[text[0]]
    return CODE[suit, RANKS.get(text[1]) or int(text[1]), enh, None, None, False, False]


def state(hand, unseen, discards=1, forced=0):
    """一手牌、牌库里剩下的、还能弃几次 → 网络的输入。hand 里带 * 的是钢铁牌。"""
    cards, nums = torch.full((1, 8 + 2 * N_DECK), PAD, device=DEVICE), torch.zeros((1, 200), device=DEVICE)
    cards[0, : len(hand)] = torch.tensor([card(h[:2], "m_steel" if h.endswith("*") else None) for h in hand], device=DEVICE)
    cards[0, 8 : 8 + len(unseen)] = torch.tensor([card(c) for c in unseen], device=DEVICE)
    nums[0, NUMS.index("discards")], nums[0, NUMS.index("n_hand")], nums[0, NUMS.index("forced")] = discards, len(hand), forced
    return Raw(cards, nums)


FULL = [s + r for s in "SDHC" for r in "23456789TJQKA"]


def rest(hand):
    return [c for c in FULL if c not in {h[:2] for h in hand}]


def mask(*at):
    return sum(1 << i for i in at)


def test_flush_chance_by_hand():
    """四张黑桃，弃掉另外 4 张，牌库 44 张里有 9 张黑桃：1 − C(35,4)/C(44,4)。两次弃牌就是抽 8 张。钢铁牌不弃，就少抽一张。"""
    hand = ["S2", "S5", "S9", "SK", "D3", "H7", "C7", "DJ"]
    miss = lambda n: 1 - math.comb(35, n) / math.comb(44, n)
    for discards, tail, draws in ((1, "", 4), (2, "", 8), (1, "*", 3)):
        some = [*hand[:-1], hand[-1] + tail]
        chance, keep = odds.search(state(some, rest(some), discards), torch.tensor([H["Flush"]], device=DEVICE))
        assert chance.argmax() == 10 + ["Spades", "Hearts", "Clubs", "Diamonds"].index("Spades") or keep[0, chance.argmax()].tolist() == [True] * 4 + [False] * 4
        assert chance.max().item() == pytest.approx(miss(draws), abs=1e-5)
        got = odds.tossed(state(some, rest(some), discards), keep[torch.arange(1), chance.argmax(1)])
        assert got.item() == mask(4, 5, 6, *([] if tail else [7]))


def test_straight_prefers_the_open_end():
    """5678 两头都能接，9JQK 只差一张 10：留前一种。机会是 1 − C(36,4)/C(44,4)，抽样算，误差几个百分点。"""
    hand = ["S5", "D6", "H7", "C8", "SJ", "DQ", "HK", "C2"]
    chance, keep = odds.search(state(hand, rest(hand)), torch.tensor([H["Straight"]], device=DEVICE), torch.Generator(DEVICE).manual_seed(0))
    assert keep[0, chance.argmax()].tolist() == [True] * 4 + [False] * 4
    assert chance.max().item() == pytest.approx(1 - math.comb(36, 4) / math.comb(44, 4), abs=0.1)


def test_forced_card_goes_and_never_more_than_five():
    hand = ["S2", "S5", "S9", "DK", "D3", "H7", "C7", "DJ"]
    some = state(hand, rest(hand), 1, forced=mask(0))
    keep = torch.tensor([[True, True, True] + [False] * 5], device=DEVICE)
    assert odds.tossed(some, keep).item() == mask(0, 4, 5, 6, 7) and odds.tossed(state(hand, rest(hand)), keep).item() == mask(3, 4, 5, 6, 7)


def test_only_touches_discards_without_the_main_hand():
    """真的局面：出牌的、手里已经有主力的一概不改；改过的都是合法的弃法，没弃钢铁牌；最好的机会不比原来那样弃的低（顺子的机会是抽样算的，留一点余量）。"""
    seen = []
    for root in range(60):
        env = Env(root)
        env.step(("play_blind",))
        for _ in range(6):
            o = env.observe()
            if o["phase"] != "hand":
                break
            seen.append(o)
            kind, sub = chase([o])
            hand = [i for i in range(len(o["hand"])) if GRID[16].masks[sub[0]].item() >> i & 1]
            env.step(("discard" if kind[0] else "play", hand if not isinstance(env.legal_actions()[0][1], int) else GRID[16].masks[sub[0]].item()))
    raw = encode(seen)
    w = width(raw.cards)
    kind = torch.tensor([int(o["discards_left"] > 0 and k % 4 > 0) for k, o in enumerate(seen)], device=DEVICE)
    sub = torch.randint(0, 218, (len(seen),), device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(1))
    main = torch.tensor([H[("Straight", "Flush")[k % 2]] for k in range(len(seen))], device=DEVICE)
    new, has, hit, own, best = odds.advise(raw, kind, sub, main, torch.Generator(DEVICE).manual_seed(2))
    kinds = preview(raw.cards[:, :w], raw.nums[:, NUMS.index("n_hand")], rules(raw)).kind
    assert has.tolist() == [any(k in (m, H["Straight Flush"]) for k in row) for row, m in zip(kinds.tolist(), main.tolist())]
    moved = new != sub
    assert moved.sum() > 50 and not (moved & ((kind == 0) | has)).any() and not hit[kind == 1].any()
    on = ~own.isnan()
    assert torch.equal(on, (kind == 1) & ~has) and (best[on] >= own[on] - 0.12).all() and (best[on] - own[on]).mean() > 0.05
    for k in moved.nonzero()[:, 0].tolist():
        bits = GRID[16].masks[new[k]].item()
        assert 0 < bits < 1 << len(seen[k]["hand"]) and bits.bit_count() <= 5
        assert not any(bits >> i & 1 and C["held"][raw.cards[k, i]] > 1 for i in range(w))
