"""M6: the Python interface. The main tests for leaks are in engine/tests/leak.rs; this checks again from the Python side."""

import random

import pytest
from balatro_jokerless import BOSSES, CONSUMABLES, HANDS, VOUCHERS, Env

FLIPS = ["bl_house", "bl_wheel", "bl_fish", "bl_mark"]


def choose(rng, env):
    """Picks the kind of action first, then its arguments."""
    actions = env.legal_actions()
    kind = rng.choice(sorted({a[0] for a in actions}))
    return rng.choice([a for a in actions if a[0] == kind])


def view(env):
    """repr tells 1, 1.0 and True apart, so it is stricter than ==."""
    return repr((env.observe(), env.legal_actions()))


def test_resampling_changes_nothing_visible():
    rng, hidden, wins, kinds = random.Random(0), 0, 0, set()
    for game in range(400):
        env = Env(game if game % 4 else f"PY{game or ''}".replace("0", "Z"), score_scale=[1.0, 0.05, 1e-6][game % 3])
        ante, done = None, False
        while not done:
            seen = env.observe()
            if seen["phase"] == "blind_select" and seen["ante"] != ante:
                ante = seen["ante"]
                env.set_boss(rng.choice(FLIPS if rng.random() < 0.5 else BOSSES))
            before, other = view(env), env.clone()
            other.resample_hidden(rng.getrandbits(64))
            assert view(other) == before
            hidden += None in env.observe()["hand"]
            action = choose(rng, env)
            kinds.add(action[0])
            other.step(action)  # the action is just as legal in the resampled position
            assert view(env) == before  # moving in the copy does not affect the original position
            reward, done, events = env.step(action)
            assert reward == (("won",) in events) and done == (events[-1:] in ([("won",)], [("lost",)]))
        assert env.legal_actions() == []
        wins += reward
    assert hidden > 300 and wins > 20 and len(kinds) == 15, (hidden, wins, kinds)


def test_face_down_cards_are_guessed_from_sorting():
    env, n, sure = Env(0), 0, 0
    for game in range(300):
        env.reset(game)
        env.step(("skip_blind",)), [env.step(("skip_pack",)) for _ in range(9) if env.observe()["phase"].endswith("_pack")]
        if env.observe()["next_blind"] == "Big":
            env.step(("skip_blind",)), [env.step(("skip_pack",)) for _ in range(9) if env.observe()["phase"].endswith("_pack")]
        env.set_boss("bl_fish")
        env.step(("play_blind",))
        assert env.observe()["maybe"] == []
        if env.step(("play", 1))[1]:
            continue
        o = env.observe()
        dark = o["hand"].count(None)
        assert dark and len(o["maybe"]) == 12 and all(len(v) == dark and set(v) <= set(o["unseen"]) for v in o["maybe"])
        assert all([c[1] for c in v] == sorted((c[1] for c in v), reverse=True) for v in o["maybe"])  # from high to low
        n, sure = n + 1, sure + (len(set(map(tuple, o["maybe"]))) == 1)
    assert n > 250 and sure > 20, (n, sure)


def test_same_seed_same_game():
    for seed in (5, "ABC123"):
        logs = []
        for _ in range(2):
            env, rng, log, done = Env(seed), random.Random(1), [], False
            while not done:
                _, done, events = env.step(choose(rng, env))
                log.append((repr(events), view(env)))
            logs.append(log)
        assert logs[0] == logs[1]


def test_clones_differ_after_unseeded_resample():
    env = Env(1)
    env.step(("play_blind",))
    hands = set()
    for _ in range(20):
        c = env.clone()
        c.resample_hidden()
        c.step(("discard", 0b11111))
        hands.add(repr(c.observe()["hand"]))
    assert len(hands) > 15
    env.reset(1)
    assert view(env) == view(Env(1))


def test_start_state():
    start = {
        "deck": [("Spades", 14, "m_glass", "polychrome", "Red"), ("Hearts", 2)] * 6,
        "vouchers": ["v_palette", "v_paint_brush", "v_hieroglyph", "v_overstock_norm", "v_crystal_ball"],
        "dollars": 77,
        "levels": {"Pair": 5},
        "consumables": ["c_pluto", "c_death", "c_fool"],
    }
    env = Env(3, start, 0.2)
    o = env.observe()
    assert (o["ante"], o["dollars"], o["hand_size"], o["round_hands"]) == (1, 77, 10, 3)
    assert o["targets"][0] == 60 and o["levels"]["Pair"] == 5 and o["consumable_slots"] == 3
    assert [c for c, _ in o["consumables"]] == start["consumables"]
    assert o["unseen"].count(("Spades", 14, "m_glass", "polychrome", "Red", False, False)) == 6
    env.step(("play_blind",))
    assert len(env.observe()["hand"]) == 10

    o = Env(3, {"ante": 5, "dollars": 9}).observe()
    assert (o["ante"], o["round"], o["dollars"], o["next_blind"], sum(o["bosses_used"].values())) == (5, 12, 9, "Small", 5)
    assert o["targets"][0] == Env(3, {"ante": 5}).observe()["targets"][0] > Env(3).observe()["targets"][0] and o["voucher"]

    env = Env(3, {"deck": []})
    assert env.step(("play_blind",))[:2] == (0, True)

    for bad in [
        {"deck": [("Spades", 15)]},
        {"deck": [("Spades",)]},
        {"vouchers": ["v_palette"]},
        {"vouchers": ["v_antimatter", "v_blank"]},
        {"vouchers": ["v_blank", "v_blank"]},
        {"levels": {"Pair": 0}},
        {"levels": {"Twins": 2}},
        {"consumables": ["c_pluto"] * 3},
        {"consumables": ["c_judgement"]},
        {"consumables": ["c_sigil"]},
        {"cards": []},
        {"ante": 0},
        {"ante": 9},
    ]:
        with pytest.raises(ValueError):
            Env(1, bad)
    for seed in ["", "abc", "ABCDEFGHI", "A0"]:
        with pytest.raises(ValueError):
            Env(seed)
    for scale in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            Env(1, score_scale=scale)


def test_illegal_actions():
    env = Env(1)
    before = view(env)
    for bad in [(), ("fly",), ("play", 1), ("play_blind", 1), ("leave_shop",), ("sell", 0), ("use", 0), ("pick", 0, None)]:
        with pytest.raises(ValueError):
            env.step(bad)
    assert view(env) == before
    env.step(("play_blind",))
    for bad in [("play", 0), ("play", 0b111111), ("discard", 1 << 8), ("play", 1 << 63)]:
        with pytest.raises(ValueError):
            env.step(bad)


def test_set_boss():
    for key in BOSSES:
        env = Env(1)
        env.set_boss(key)
        assert env.observe()["blinds"][2] == key
        env.step(("skip_blind",))
        while env.observe()["phase"].endswith("_pack"):
            env.step(("skip_pack",))
    for bad in ["bl_small", "bl_big", "bl_nope"]:
        with pytest.raises(ValueError):
            Env(1).set_boss(bad)


def test_names():
    assert (len(CONSUMABLES), len(VOUCHERS), len(HANDS), len(BOSSES)) == (48, 31, 12, 25)
