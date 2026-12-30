"""Consumables: which cards each Tarot can be used on, what the position is like afterwards, and which targets the look-ahead chooses. Always compared with the
engine really doing it."""

import random
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_jokerless import Env  # noqa: E402

from training.consumables import AIMS, N_AIMS, allowed, apply, held_tarots, prospects  # noqa: E402
from training.encoding import DEVICE, HOLD, N_HAND, N_HOLD, WIDE, by_width, encode, features, num, rows, width  # noqa: E402
from training.lookahead import _linked, aim, as_opening, changed, choose, dealt, scout, search, to_aim, to_try, trials, worth  # noqa: E402
from training.network import USE, refreshed  # noqa: E402
from training.tables import AIMED, AURA, CHOSEN, PAD, PLANET_HAND, T, TAROTS  # noqa: E402


def targets(raw):
    """allowed for the held cards: n × N_HOLD × targets."""
    return allowed(raw.cards[:, : width(raw.cards)], held_tarots(raw), num(raw, "forced"))


def test_targets_are_the_legal_ones(fights):
    """Everything the engine allows can be chosen, except hidden cards, the whole hand for The Hanged Man, and cards that would not change (choosing fewer
    cards then has the same effect)."""
    fights = fights[::3]
    ok, left = targets(encode([o for _, o in fights])).cpu().numpy(), Counter()
    for (env, o), table in zip(fights, ok):
        legal, hand = {a for a in env.legal_actions() if a[0] == "use" and a[2] is not None}, o["hand"]
        mine = {("use", slot, AIMS[j]) for slot in range(len(o["consumables"])) for j in table[slot].nonzero()[0]}
        assert mine <= legal
        for action in legal - mine:
            _, slot, target = action
            touched = [i for i in range(len(hand)) if (target >> i & 1 if isinstance(target, int) else i in target)]
            if any(hand[i] is None for i in touched):
                left["hidden"] += 1
            elif o["consumables"][slot][0] == "c_hanged_man":
                assert len(touched) == len(hand)
            else:
                after = env.clone()
                after.step(action)
                different = sum(a[:6] != b[:6] for a, b in zip(hand, after.observe()["hand"]) if a and b)
                assert different < len(touched) - (not isinstance(target, int)), (o["consumables"][slot], target, hand)  # Death changes one card only
                left["same"] += 1
    assert left["hidden"] and left["same"]


def test_never_destroys_the_whole_hand():
    env = Env(0, {"deck": [("Spades", 5), ("Hearts", 9)], "consumables": ["c_hanged_man"]})
    env.step(("play_blind",))
    ok = targets(encode([env.observe()]))[0, 0]
    assert {AIMS[j] for j in ok.nonzero()[:, 0].tolist()} == {1, 2} and ("use", 0, 3) in env.legal_actions()


def same_position(mine, real):
    """The same position up to the order of the consumable slots, and of what the network works out itself."""
    w, v = width(mine.cards), width(real.cards)
    held = lambda r: sorted(tuple(round(x, 3) for x in row) for row in r.nums[0, HOLD].reshape(N_HOLD, -1).tolist() if row[0])
    hand = lambda r, n: [c for c in r.cards[0, :n].tolist() if c != PAD]
    rest = lambda r, n: r.cards[0, n:].tolist()
    return hand(mine, w) == hand(real, v) and rest(mine, w) == rest(real, v) and mine.nums[0, : HOLD.start].equal(real.nums[0, : HOLD.start]) and len(held(mine)) == len(held(real))


def test_using_a_tarot_equals_the_engine(fights, large):
    """The position worked out on the graphics card is the one the engine produces, for every Tarot, in hands of 8 to 16 cards."""
    rng, used = random.Random(1), Counter()
    for env, o in [(e, o) for e, o in rng.sample(fights, 500)] + [(e, o) for e, o, _ in large[::2]]:
        raw = encode([o])
        ((_, raw),) = by_width(raw)
        ok = targets(raw)[0]
        for slot in range(len(o["consumables"])):
            able = ok[slot].nonzero()[:, 0].tolist()
            for j in rng.sample(able, min(2, len(able))):
                after = env.clone()
                after.step(("use", slot, AIMS[j]))
                got = apply(raw, held_tarots(raw)[:, slot], torch.tensor([j], device=DEVICE), torch.tensor([slot], device=DEVICE))
                assert same_position(got, encode([after.observe()])), (o["consumables"][slot], AIMS[j], o["hand"])
                used[o["consumables"][slot][0]] += 1
    assert set(used) == set(AIMED) and sum(used.values()) > 1_000


def test_the_network_sees_the_changed_position(net, fights):
    """After looking one step ahead everything the network is shown is up to date, so it values the position like the real one."""
    rng, some = random.Random(2), [(env, o) for env, o in fights if None not in o["hand"] and o["blinds"][2] != "bl_final_bell"]
    before, after, how = [], [], []
    for env, o in rng.sample(some, 150):
        uses = [a for a in env.legal_actions() if a[0] == "use" and a[2] is not None]
        if uses:
            e, a = env.clone(), rng.choice(uses)
            e.step(a)
            before.append(o), after.append(e.observe()), how.append((T[o["consumables"][a[1]][0]], AIMS.index(a[2]), a[1]))
    got = apply(encode(before), *torch.tensor(how, device=DEVICE).unbind(1))
    true = encode(after)
    with torch.no_grad():
        assert torch.allclose(worth(net, got), worth(net, true), atol=1e-4)
    assert len(before) > 100 and torch.allclose(refreshed(got)[0], refreshed(true)[0], atol=1e-5)


def test_best_play_after_using_a_tarot_equals_trying_all(fights):
    """What the network is told about a held Tarot: how much better the best play gets if it is used as well as possible."""
    sample = random.Random(3).sample(fights, 30)
    raw = encode([o for _, o in sample])
    (use, can), ok, n = prospects(raw), targets(raw), 0
    for i, (env, o) in enumerate(sample):
        for slot in range(len(o["consumables"])):
            assert can[i, slot] == ok[i, slot].any()
            if not can[i, slot]:
                continue
            after = []
            for j in ok[i, slot].nonzero()[:, 0].tolist():
                e = env.clone()
                e.step(("use", slot, AIMS[j]))
                after.append(e.observe())
            best, now = features(encode(after)).score.max(), features(rows(raw, slice(i, i + 1))).score.max()
            assert use[i, slot, -1].item() == pytest.approx((torch.log1p(best) - torch.log1p(now)).item(), abs=1e-4)
            n += 1
    assert n > 20


# ---------------------------------------------------------------- looking one step ahead


def test_search_finds_the_best_target(net, fights):
    """The target chosen for a held Tarot is the one after which the value head likes the real position most. heat makes other targets possible."""
    sample = random.Random(4).sample([x for x in fights if None not in x[1]["hand"]], 20)  # what hidden cards can be depends on the visible ones, so using a card changes it
    raw = encode([o for _, o in sample])
    tarot, slot = held_tarots(raw)[:, :1], torch.zeros(len(sample), 1, dtype=torch.long, device=DEVICE)
    best, gain = search(net, raw, tarot, slot)
    ok = targets(raw)[:, 0]
    for i, (env, o) in enumerate(sample):
        if not ok[i].any():
            assert best[i, 0] == -1 and gain[i, 0] == 0
            continue
        value, after = {}, []
        for j in ok[i].nonzero()[:, 0].tolist():
            e = env.clone()
            e.step(("use", 0, AIMS[j]))
            value[j] = len(after)
            after.append(e.observe())
        real, now = worth(net, encode(after)), worth(net, rows(raw, slice(i, i + 1))).item()
        assert real[value[int(best[i, 0])]].item() == pytest.approx(real.max().item(), abs=1e-5) and gain[i, 0].item() == pytest.approx(real.max().item() - now, abs=1e-5)
    kind = torch.full((len(sample),), USE, device=DEVICE)
    chosen = aim(net, raw, kind, torch.zeros_like(kind))
    assert chosen.equal(best[:, 0]) and not aim(net, raw, kind, torch.zeros_like(kind), heat=10.0).equal(chosen)


def whole(o):
    """The deck, in no particular order."""
    return Counter(c[:5] for zone in ("hand", "unseen", "discard") for c in o[zone])


def packs_of(walks, *kinds):
    return [(o, env) for o, env, _ in walks if o["phase"] in kinds]


def test_spectral_cards_equal_the_engine(walks):
    """What the look-ahead tries for a Spectral card is what the engine does with it."""
    seen = Counter()
    for o, env in packs_of(walks, "spectral_pack", "tarot_pack"):
        for i, key in enumerate(o["pack"]):
            if key not in CHOSEN or len(o["hand"]) > WIDE:
                continue
            for j in range(0, len(o["hand"]), 3):
                after = env.clone()
                after.step(("pick", i, 1 << j))
                true, tries = whole(after.observe()), [whole(new) for _, new in changed(dealt(o), key, j)]
                assert true in tries if tries else true == whole(o)
                assert not tries or sum(p for p, _ in changed(dealt(o), key, j)) == pytest.approx(1)
                seen[key] += 1
    assert set(seen) == set(CHOSEN) and set(AURA) == {"foil", "holo", "polychrome"}, seen


def test_cards_on_offer_are_priced(net, walks):
    """Every playing card on offer gets a price: how much better the deck is with it, averaged over the same few deals. Better cards get a different price."""
    n = 0
    for o, _ in packs_of(walks, "standard_pack")[:12]:
        spots, after = trials(o)
        assert to_try(o) and len(spots) == len(after)
        target, price = choose(net, encode(after), np.zeros(len(spots)), np.array(spots, float), 1)
        value = worth(net, encode(after)).cpu().numpy()
        for i in range(len(o["pack"])):
            mine = [value[k] - next(value[m] for m in range(k, -1, -1) if spots[m][0] == -1) for k in range(len(spots)) if spots[k][0] == i]
            assert price[0, i] == pytest.approx(np.mean(mine), abs=1e-6) and target[0, i] == -1
            n += 1
        assert (price[0, len(o["pack"]) :] == 0).all()
    assert n > 10


def test_open_packs_are_looked_at_together_with_held_cards(net, walks):
    """In an Arcana Pack the held Tarots can be used too. Death is looked at together with every card that could go before or after it: the first of the two is
    then worth at least as much as alone."""
    held = [("c_death", 1), ("c_justice", 1)]
    some = [{**o, "consumables": held[: i % 3]} for i, (o, _) in enumerate(packs_of(walks, "tarot_pack")) if len(o["hand"]) <= N_HAND][:40]
    some = [(o, x) for o in some if (x := to_aim(o))]
    tries, more = np.array([x for _, x in some]), np.array([o["pack_choices"] > 1 for o, _ in some])
    opening = encode([dealt(o) for o, _ in some])
    target, gain, can = scout(net, opening, tries, more)
    linked = _linked(tries[..., 0], tries[..., 1], tries[..., 2] > 0, more)
    tarot, slot = (torch.from_numpy(tries[..., k]).to(DEVICE) for k in (0, 1))
    _, alone = search(net, opening, tarot, slot)
    first = linked.any(-1)
    assert (gain[first] >= alone[first] - 1e-5).all() and (gain[first] > alone[first] + 1e-6).any() and torch.allclose(gain[~first], alone[~first], atol=1e-5)
    for i, (o, _) in enumerate(some):
        for k, key in enumerate(o["pack"][:5]):
            assert (target[i, k] >= 0) == (key in AIMED and bool(can[i, k])), key
        assert as_opening(o)["next_blind"] == "Big" and as_opening(o)["target"] in o["targets"]


def test_target_numbers():
    """The targets for 8 cards come first, so a target has the same number in every hand. Every planet and every Tarot has its place."""
    assert N_AIMS == {8: 148, 10: 265, 12: 430, 14: 651, 16: 936} and len(set(AIMS)) == len(AIMS)
    assert all(max(a.bit_length() if isinstance(a, int) else max(a) + 1 for a in AIMS[:n]) == w for w, n in N_AIMS.items())
    assert len(TAROTS) == 22 and len(PLANET_HAND) == 12
