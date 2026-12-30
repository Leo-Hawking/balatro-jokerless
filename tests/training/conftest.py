"""Positions and a small network shared by these tests. Without PyTorch the whole folder is skipped: the simulator does not need it."""

import random

import pytest

try:
    import torch
except ImportError:
    collect_ignore_glob = ["test_*.py"]
else:
    from balatro_jokerless import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env

    from training.crew import Squad, drive
    from training.encoding import DEVICE, N_HAND, PICKS, encode, features
    from training.game import Game
    from training.learn import WORTH
    from training.network import OneNet, decide, what
    from training.tables import AIMED, BOSS, OBSERVATORY

    KIT = ["c_justice", "c_death", "c_fool", "c_hermit", "c_emperor", "c_high_priestess", "c_star", "c_saturn", "c_jupiter", "c_hanged_man", "c_temperance", "c_strength"]
    VOUCHERS = (
        ["v_crystal_ball", "v_omen_globe"], ["v_magic_trick", "v_illusion"], ["v_telescope", OBSERVATORY], ["v_directors_cut"],
        ["v_crystal_ball", "v_magic_trick", "v_telescope", OBSERVATORY], [],
    )  # fmt: skip


def opening(i):
    """Arguments of Env for the i-th test game: very low targets, so that random play gets far, and different vouchers and consumables from the start."""
    vouchers = VOUCHERS[i % len(VOUCHERS)]
    held = [KIT[(i + k * 5) % len(KIT)] for k in range(2 + ("v_crystal_ball" in vouchers))]
    return 7_900 + i, {"dollars": 70, "vouchers": vouchers, "consumables": held}, 0.02


@pytest.fixture(scope="session")
def net():
    """Small, and shaken a little, so that every part of the input matters."""
    torch.manual_seed(0)
    net = OneNet(d=32, hidden=64, z=48, head=32).to(DEVICE)
    with torch.no_grad():
        net.far.worth.copy_(torch.from_numpy(WORTH))
        for p in net.parameters():
            p.add_((torch.randn(p.shape) * 0.05).to(p))
    return net


@pytest.fixture(scope="session")
def walks(net):
    """A few games played at random to the end: before every decision the position, a copy of the engine, and what was done then."""
    out, luck = [], torch.Generator().manual_seed(3)

    class Spy(Game):
        def _do(self, action):
            out.append((self.obs, self.env.clone(), action))
            return super()._do(action)

    squad = Squad([Spy(Env(*opening(i))) for i in range(36)])
    draw = lambda logp: torch.multinomial(logp.exp().cpu(), 1, generator=luck)[:, 0].to(DEVICE)
    drive(net, squad, lambda x, _: draw(net(x).logp), lambda x, _: what(draw(decide(x, net).joint())), 0.05)
    assert not any(g.obs for g in squad.games.values())
    return out


def random_deck(rng, share):
    """Every card may have an enhancement, an edition and a seal. Some decks have few suits and ranks, so that the rarest hand types occur as well."""
    maybe = lambda xs, p: rng.choice(xs) if rng.random() < p * share else None
    suits, low, high = rng.choice([(SUITS[:2], 11, 13), (SUITS[2:3], 5, 10), *[None] * 5]) or (None, 0, 0)
    base = [(rng.choice(suits), rng.randint(low, high)) if suits else (s, r) for s in SUITS for r in range(2, 15)]
    return [(*c, maybe(ENHANCEMENTS, 0.6), maybe(EDITIONS, 0.3), maybe(SEALS, 0.4)) for c in base]


def to_hand(env):
    """Go on to the next decision in a blind of Ante 1. False if there is none."""
    while (o := env.observe())["phase"] in ("blind_select", "shop") and o["ante"] == 1:
        env.step(("play_blind",) if o["phase"] == "blind_select" else ("leave_shop",))
    return o["phase"] == "hand" and o["ante"] == 1 and len(o["hand"]) <= N_HAND


@pytest.fixture(scope="session")
def fights():
    """12 games per Boss, mostly with random levels and decks, two Tarots that need targets in hand: a copy of the engine and the position before every play."""
    rng, out, live = random.Random(0), [], []
    for i in range(12 * len(BOSS)):
        start = {"levels": {h: rng.randint(1, 5) for h in HANDS}, "consumables": rng.sample(AIMED, 2)}
        if i % 5:
            start["deck"] = random_deck(rng, rng.choice([0.3, 1.0]))
        env = Env(i, start)
        env.set_boss(sorted(BOSS)[i % len(BOSS)])
        live.append(env)
    while live := [e for e in live if to_hand(e)]:
        obs = [e.observe() for e in live]
        for env, o, top in zip(live, obs, features(encode(obs)).score.argmax(1).tolist()):
            boss = o["next_blind"] == "Boss"
            if boss or rng.random() < 0.3:
                out.append((env.clone(), o))
            plain = [a for a in env.legal_actions() if a[0] in ("play", "discard")]
            env.step(rng.choice(plain) if boss and rng.random() < 0.7 else ("play", PICKS[top]))
    assert {o["blinds"][2] for _, o in out if o["next_blind"] == "Boss"} == set(BOSS)
    return out


MARKED = [(s, r, ("m_steel", "m_glass", None, None)[(r + i) % 4], ("foil", "polychrome", None)[r % 3], None) for i, s in enumerate(("Spades", "Hearts", "Clubs", "Diamonds")) for r in range(2, 15)]
LARGE = {"brush": ["v_paint_brush"], "palette": ["v_paint_brush", "v_palette"], "serpent": [], "serpent with palette": ["v_paint_brush", "v_palette"]}


@pytest.fixture(scope="session")
def large():
    """Hands of 8 to 16 cards, from vouchers and The Serpent: a copy of the engine, the position, and where the large hand comes from."""
    rng, out = random.Random(3), []
    for i in range(110):
        name = list(LARGE)[i % len(LARGE)]
        env = Env(i, {"vouchers": LARGE[name], "levels": {h: 3 for h in HANDS}, "consumables": rng.sample(AIMED, 2), **({"deck": MARKED} if i % 3 else {})}, 30.0)
        if "serpent" in name:
            env.set_boss("bl_serpent")
            while (o := env.observe())["next_blind"] != "Boss" or o["phase"] != "hand":
                env.step(("skip_pack",) if o["phase"].endswith("_pack") else ("play_blind",) if o["next_blind"] == "Boss" else ("skip_blind",))
            if o["blinds"][2] != "bl_serpent":  # a Tag for skipping replaced the Boss
                continue
        else:
            env.step(("play_blind",))
        for _ in range(7):
            o = env.observe()
            if o["phase"] != "hand" or len(o["hand"]) > 16 or len(o["consumables"]) > 3:
                break
            out.append((env.clone(), o, name))
            size = len(o["hand"])
            many = (rng.choice((1, 1, 2)) if size <= 14 else 3) if "serpent" in name else rng.randint(1, 3 if size > 9 else 5)
            env.step(("discard" if o["discards_left"] and rng.random() < 0.5 else "play", sum(1 << j for j in rng.sample(range(size), many))))
    assert {len(o["hand"]) for _, o, _ in out} >= set(range(8, 17))
    return out
