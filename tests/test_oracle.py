"""M2: the original driver plays whole runs, all 15 actions work, and results can be repeated."""

import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))
from client import SOURCE, Illegal, Oracle  # noqa: E402

pytestmark = pytest.mark.skipif(not SOURCE.exists(), reason="the original source is missing")

ACTIONS = {
    "play_blind", "skip_blind", "reroll_boss", "play", "discard", "buy_card", "buy_and_use", "buy_voucher",
    "open_pack", "reroll", "leave_shop", "pick", "skip_pack", "use", "sell",
}
SEEDS = [f"M2SEED{i}" for i in range(1, 9)]
STEPS = 400
EASY = set(SEEDS[:4])  # in these runs the target is almost zero, so that some of them are won


def propose(rng, s):
    """Proposes a random action, which need not be legal."""
    def index(area):
        return {"index": rng.randint(1, max(1, len(s[area])))}

    def cards(most):
        n = len(s["hand"])
        return rng.sample(range(1, n + 1), min(n, rng.randint(1, most)))

    if s["consumables"] and rng.random() < 0.25:
        if rng.random() < 0.25:
            return "sell", index("consumables")
        return "use", {**index("consumables"), "targets": cards(3) if rng.random() < 0.7 else []}
    phase = s["phase"]
    if phase == "blind_select":
        return rng.choices(["play_blind", "skip_blind", "reroll_boss"], [5, 3, 1])[0], {}
    if phase == "hand":
        return rng.choice(["play", "play", "discard"]), {"cards": cards(5)}
    if phase == "shop":
        name, area = rng.choice([
            ("buy_card", "shop"), ("buy_and_use", "shop"), ("buy_voucher", "shop_vouchers"),
            ("open_pack", "shop_packs"), ("reroll", None), ("leave_shop", None),
        ])
        return name, index(area) if area else {}
    if rng.random() < 0.1:
        return "skip_pack", {}
    return "pick", {**index("pack"), "targets": cards(3) if rng.random() < 0.7 else []}


def play(oracle, seed, speed=4, wait=0):
    """Plays one random run and returns (action, state) for every step. Low targets and plenty of money let the runs go far."""
    rng = random.Random(seed)
    s = oracle.start(seed, speed=speed, score_scale=0.0005 if seed in EASY else 0.02)
    s = oracle.set_state(dollars=300, vouchers=["v_directors_cut"])
    log = [(None, s)]
    while len(log) < STEPS and s["phase"] not in ("won", "lost"):
        name, args = propose(rng, s)
        try:
            s = oracle.step(name, **args)
        except Illegal:
            assert oracle.dump() == s, f"the illegal action {name} {args} changed the state"
            continue
        if wait and s["phase"] not in ("won", "lost"):
            assert oracle.dump(wait=wait) == s, f"the state was not stable yet after {name} {args}"
        log.append(((name, args), s))
    return log


def fresh(seed, **options):
    with Oracle() as oracle:
        return play(oracle, seed, **options)


def same(a, b):
    for i, ((act, x), (act2, y)) in enumerate(zip(a, b)):
        assert act == act2
        assert x == y, f"step {i} {act}: {[(k, x[k], y[k]) for k in x if x[k] != y[k]]}"
    assert len(a) == len(b)


@pytest.fixture(scope="module")
def runs():
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(SEEDS, pool.map(fresh, SEEDS)))


def test_all_actions_run(runs):
    done = Counter(act[0] for log in runs.values() for act, _ in log if act)
    print(dict(done), {k: (len(v), v[-1][1]["phase"], v[-1][1]["ante"]) for k, v in runs.items()})
    assert set(done) == ACTIONS
    assert {log[-1][1]["phase"] for log in runs.values()} == {"won", "lost"}


def test_repeat_in_new_process(runs):
    with ThreadPoolExecutor(8) as pool:
        for seed, log in zip(SEEDS, pool.map(fresh, SEEDS)):
            same(runs[seed], log)


def test_repeat_in_same_process(runs):
    """One run must not affect the next."""
    with Oracle() as oracle:
        for seed in SEEDS[:4]:
            same(runs[seed], play(oracle, seed))


def test_state_is_settled(runs):
    with ThreadPoolExecutor(8) as pool:
        for seed, log in zip(SEEDS, pool.map(lambda s: fresh(s, wait=240), SEEDS)):
            same(runs[seed], log)


def test_speed_does_not_matter(runs):
    with ThreadPoolExecutor(8) as pool:
        for seed, log in zip(SEEDS, pool.map(lambda s: fresh(s, speed=1), SEEDS)):
            same(runs[seed], log)


def test_start_is_jokerless():
    with Oracle() as oracle:
        s = oracle.start("BBBBBBB")
        assert (s["seed"], s["challenge"], s["jokers"], s["joker_slots"]) == ("BBBBBBB", "c_jokerless_1", 0, 0)
        assert (s["phase"], s["ante"], s["dollars"], len(s["deck"])) == ("blind_select", 1, 4, 52)
        assert (s["round_hands"], s["round_discards"], s["hand_limit"], s["consumable_limit"]) == (4, 3, 8, 2)


def test_first_shuffle_matches_our_rng():
    """The first shuffle depends only on the seed, so our own random numbers give the same order."""
    balatro_jokerless = pytest.importorskip("balatro_jokerless")
    with Oracle() as oracle:
        for seed in ["BBBBBBB", "M2SEED1", "7LB2WVPK"]:
            deck = [c["id"] for c in oracle.start(seed)["deck"]]
            assert deck == balatro_jokerless.Streams(seed).shuffled("shuffle", 52)


def test_call_original_function():
    with Oracle() as oracle:
        oracle.start("BBBBBBB")
        oracle.set_state(ante=3, dollars=50)
        assert oracle.call("get_blind_amount", 3) == [2000]
        oracle.step("play_blind")
        assert oracle.call("G.GAME.blind:get_type") == ["Small"]


def test_set_state_round_trip():
    hand = [
        {"card": "S_A", "center": "m_glass", "edition": "polychrome", "seal": "Red"},
        {"card": "H_K", "center": "m_steel", "edition": "foil", "seal": "Purple", "perma_bonus": 10},
        {"card": "D_2", "center": "c_base"},
    ]
    with Oracle() as oracle:
        oracle.start("BBBBBBB")
        oracle.step("play_blind")
        s = oracle.set_state(
            hand=hand, deck=[{"card": "C_3"}, {"card": "C_4"}], discard=[], blind="bl_goad",
            levels={"Pair": 5}, consumables=["c_pluto"], hands_left=2, discards_left=1, hand_limit=3,
        )
        for want, got in zip(hand, s["hand"], strict=True):
            assert {k: got.get(k) for k in want} == want
        assert [c["debuff"] for c in s["hand"]] == [True, False, False]
        assert [c["card"] for c in s["deck"]] == ["C_3", "C_4"]
        assert (s["blind"]["name"], s["hands"]["Pair"]["level"], s["hands_left"], s["discards_left"], s["hand_limit"]) == (
            "The Goad", 5, 2, 1, 3)
        assert [c["center"] for c in s["consumables"]] == ["c_pluto"]


def test_skip_pack_with_empty_deck():
    """With an empty deck the original's skip button does not work and the run freezes; we let it pass, see docs/DIVERGENCES.md."""
    with Oracle() as oracle:
        oracle.start("BBBBBBB")
        oracle.set_state(deck=[], tags=["tag_charm"])
        s = oracle.step("skip_blind")
        assert (s["phase"], len(s["hand"]), len(s["pack"])) == ("tarot_pack", 0, 5)
        assert oracle.step("skip_pack")["phase"] == "blind_select"
