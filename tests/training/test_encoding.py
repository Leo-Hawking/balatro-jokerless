"""What the network is told about a blind: which selections are possible, what each scores, what the next draw can bring, and nothing the player cannot see."""

import itertools
import random
from collections import Counter, defaultdict

import pytest

torch = pytest.importorskip("torch")

from balatro_jokerless import HANDS, SUITS, Env  # noqa: E402

from training.encoding import (  # noqa: E402
    DEVICE, GRID, N_DECK, N_HAND, N_SUB, PICKS, RUNS, WIDE, C, at_boss, by_width, digits, encode, features, guesses, num, potentials, preview, relabel_suits,
    rows, rules, sense, upload, width,
)  # fmt: skip
from training.network import decide, pack  # noqa: E402
from training.tables import HIDDEN, OBSERVATORY, PAD  # noqa: E402

FLIPS = ("bl_house", "bl_wheel", "bl_fish", "bl_mark")  # Bosses that deal hidden cards


def scored(env, action):
    """What the engine says about a play: (hand type, points)."""
    hand = next(e for e in env.clone().step(action)[2] if e[0] == "hand_scored")
    return hand[1], hand[4]


def seen(raw):
    return preview(raw.cards[:, : width(raw.cards)], num(raw, "n_hand"), rules(raw))


def test_every_play_scores_what_the_engine_says(fights):
    """Against every Boss, with every kind of card: the possible selections are the legal ones, and hand type and score are right. Where luck is involved, the
    sure score is never too high."""
    rng, raw, count = random.Random(1), encode([o for _, o in fights]), Counter()
    f, p = features(raw), seen(raw)
    for (env, o), valid, can, *values in zip(fights, f.valid.tolist(), f.can_discard.tolist(), p.mean.tolist(), p.sure.tolist(), p.kind.tolist()):
        assert {(k, m) for m, ok in zip(PICKS, valid) if ok for k in ("play", "discard")[: 1 + can]} == {a for a in env.legal_actions() if a[0] in ("play", "discard")}
        hand, hook = o["hand"], o["blinds"][2] == "bl_hook" and o["next_blind"] == "Boss"
        if None in hand:  # a hidden card may turn out to add something
            continue
        by_kind = defaultdict(list)
        for i, ok in enumerate(valid):
            if ok:
                by_kind[values[2][i]].append(i)
        for i in [i for some in by_kind.values() for i in rng.sample(some, min(6, len(some)))]:
            mean, sure, kind = (v[i] for v in values)
            played, held = ([c for j, c in enumerate(hand) if PICKS[i] >> j & 1 == want] for want in (1, 0))
            name, points = scored(env, ("play", PICKS[i]))
            slack = max(1, points * 2e-6) if any(c[2] or c[3] for c in hand) else 0
            assert HANDS[kind] == name
            if any(c[2] == "m_lucky" for c in played) or hook and any(c[2] == "m_steel" for c in held):
                assert sure <= points + slack and sure <= mean
                count["luck"] += 1
            else:
                assert abs(mean - points) <= slack and mean == sure, (o["blinds"][2], played, held, points)
                count["exact"] += 1
                count[name] += 1
    assert count["exact"] > 10_000 and count["luck"] > 500 and all(count[h] for h in HANDS), count


def test_expected_score_is_the_average():
    """Lucky Cards, and Steel Cards that The Hook may throw out: the expected score is the average over many redraws."""
    deck = [(s, r, ("m_lucky", "m_steel", "m_glass")[(r + i) % 3], ("polychrome", None)[r % 2], ("Red", None)[r % 2]) for i, s in enumerate(SUITS) for r in range(2, 15)]
    for boss in ("bl_hook", "bl_wall"):
        env = Env(5, {"deck": deck, "levels": {h: 30 for h in HANDS}})
        env.set_boss(boss)
        while (o := env.observe())["next_blind"] != "Boss" or o["phase"] != "hand":
            env.step({"blind_select": ("play_blind",), "shop": ("leave_shop",)}.get(o["phase"]) or ("play", PICKS[int(features(encode([o])).score[0].argmax())]))
        score = features(encode([o])).score[0]
        for i in score.topk(2).indices.tolist():
            total = 0
            for seed in range(3000):
                trial = env.clone()
                trial.resample_hidden(seed)
                total += scored(trial, ("play", PICKS[i]))[1]
            assert total / 3000 == pytest.approx(score[i].item(), rel=0.06)


def test_observatory_scores_like_the_engine():
    """Every held Planet card of the hand type played multiplies the mult by 1.5 once Observatory is owned, and not otherwise."""
    more = 0
    for i in range(24):
        held, owned = [["c_saturn"] * 3, ["c_jupiter", "c_jupiter", "c_mercury"], ["c_pluto", "c_mercury", "c_death"]][i % 3], i % 4 != 3
        env = Env(8_300 + i, {"vouchers": ["v_crystal_ball", "v_telescope"] + [OBSERVATORY] * owned, "consumables": held, "levels": {"Straight": 5, "Flush": 4}, "ante": 3 + i % 5})
        while (o := env.observe())["phase"] != "hand":
            env.step(("play_blind",))
        if None in o["hand"] or o["blinds"][2] == "bl_hook":
            continue
        ((_, raw),) = by_width(encode([o]))
        p = seen(raw)
        for k in range(0, N_SUB, 5):
            if PICKS[k] < 1 << len(o["hand"]):
                assert p.mean[0, k].item() == pytest.approx(scored(env, ("play", PICKS[k]))[1], rel=1e-5), (held, owned, PICKS[k])
                more += owned and rules(raw).times[0, p.kind[0, k]].item() > 1
    assert more > 50


# ---------------------------------------------------------------- the next draw


def brute(kept, deck, k):
    """Chances found by going through every possible draw. Cards are (suit, place of the rank)."""
    ranks = [r for _, r in kept]
    pairs, trips = ([r for r in set(ranks) if ranks.count(r) in n] for n in ((2,), (3, 4)))
    singles = [r for r in set(ranks) if ranks.count(r) == 1]
    total, flush, straight, three, four, real = 0, [0] * 4, [0] * 10, [0] * 13, [0] * 13, 0
    house = dict.fromkeys(singles or [None], 0)  # with a single pair, one route for each single card that could become the triple's partner
    for drawn in itertools.combinations(deck, k):
        suits, now, new = [s for s, _ in kept + list(drawn)], [r for _, r in kept + list(drawn)], [r for _, r in drawn]
        total += 1
        for s in range(4):
            flush[s] += suits.count(s) >= 5
        for w in range(10):
            straight[w] += set(RUNS[w]) <= set(now)
        for r in range(13):
            three[r] += now.count(r) >= 3
            four[r] += now.count(r) >= 4
        groups = sorted((now.count(r) for r in set(now)), reverse=True) + [0]
        real += groups[0] >= 3 and groups[1] >= 2
        for q in house:
            if trips:
                house[q] += bool(pairs) or len(trips) > 1 or any(r in new for r in singles)
            elif len(pairs) > 1:
                house[q] += any(r in new for r in pairs)
            else:
                house[q] += bool(pairs) and q is not None and pairs[0] in new and q in new
    return [[x / total for x in xs] for xs in (flush, straight, three, four, [max(house.values())], [real])]


def test_draw_chances_equal_going_through_every_draw():
    rng, sample = random.Random(1), []
    for i in range(50):
        env = Env(i)
        env.step(("play_blind",))
        for _ in range(i % 4):
            env.step(("discard" if i % 2 else "play", 1 << rng.randrange(8) | 1 << rng.randrange(8)))
        if env.observe()["phase"] == "hand":
            sample.append(env.observe())
    raw = encode(sample)
    cards, _ = relabel_suits(raw.cards)
    pot = potentials(cards[:, :N_HAND], cards[:, N_HAND : N_HAND + N_DECK], rules(raw), *(num(raw, x) for x in ("size", "n_hand", "n_deck", "n_unseen")), at_boss(raw, "bl_serpent"))
    plain = lambda row: [(int(C["suit"][c]), int(C["rank"][c])) for c in row if C["ranks"][c].any()]
    for i in range(len(sample)):
        hand, pile = plain(cards[i, :N_HAND]), plain(cards[i, N_HAND : N_HAND + N_DECK])
        for size in (1, 1, 1, 2):
            sub = rng.choice([j for j, m in enumerate(PICKS[:N_SUB]) if m.bit_count() == size and m < 1 << len(hand)])
            kept, k = [c for p, c in enumerate(hand) if not PICKS[sub] >> p & 1], int(pot["k"][i, sub])
            assert k == min(size, len(pile))
            *want, (real,) = brute(kept, pile, k)
            got = [pot[name][0][i, sub].tolist() for name in ("flush", "straight", "trips", "quads", "house")]
            for w, g in zip(want, got):
                assert g == pytest.approx(w, abs=2e-6)
            assert got[4][0] <= real + 2e-6  # one route is never more likely than any full house


# ---------------------------------------------------------------- what the player cannot see


def test_nothing_hidden_reaches_the_network(net, fights):
    """Redrawing the order of the deck and everything else the player cannot see changes nothing at all, also with hidden cards in hand."""
    sample = random.Random(2).sample(fights, 150)
    assert sum(None in o["hand"] for _, o in sample) > 10
    with torch.no_grad():
        base = decide(pack(encode([o for _, o in sample])), net)
        for seed in (11, 12):
            others = []
            for env, _ in sample:
                other = env.clone()
                other.resample_hidden(seed)
                others.append(other.observe())
            again = decide(pack(encode(others)), net)
            assert again.joint().equal(base.joint()) and again.value.equal(base.value)


@pytest.fixture(scope="module")
def dark(fights):
    out = [o for _, o in fights if None in o["hand"]]
    assert {o["blinds"][2] for o in out} >= set(FLIPS)
    return out


def turned(o, guess):
    """The position with the hidden cards turned over according to a guess."""
    left, guess = list(o["unseen"]), list(guess)
    for c in guess:
        left.remove(c)
    return {**o, "hand": [c if c else guess.pop(0) for c in o["hand"]], "unseen": left, "maybe": []}


def test_every_guess_is_used(dark):
    """observe() lists what hidden cards can be, given how the hand is sorted (checked in engine/tests/leak.rs). All of it is used, equal guesses only once."""
    raw = encode(dark)
    g, row, share = guesses(raw)
    assert torch.allclose(torch.zeros(len(dark), device=DEVICE).index_add_(0, row, share), torch.ones(len(dark), device=DEVICE)) and (g.cards[:, :N_HAND] != HIDDEN).all()
    split = lambda cards: (tuple(cards[:N_HAND]), tuple(sorted(cards[N_HAND : N_HAND + N_DECK])))
    found = [set() for _ in dark]
    for cards, n, i in zip(g.cards.tolist(), num(g, "n_unseen").tolist(), row.tolist()):
        found[i].add(split(cards))
        assert n == sum(c < PAD for c in cards[N_HAND : N_HAND + N_DECK])
    for i, o in enumerate(dark[:100]):
        assert found[i] == {split(c) for c in encode([turned(o, v) for v in o["maybe"]]).cards.tolist()}
    assert sum(len(x) == 1 for x in found) > 0 < sum(len(x) > 1 for x in found)  # sometimes sorting gives a card away


def test_hidden_cards_count_as_the_average_of_all_guesses(dark):
    x, checked = sense(encode(dark)), 0
    for i, o in enumerate(dark[:60]):
        y = features(encode([turned(o, v) for v in o["maybe"]]))
        # Two columns differ on purpose: how many hidden cards are selected (46), and the score of the likeliest flush (24), where ties depend on suit numbers
        same = [k for k in range(y.cand.shape[-1]) if k not in (24, 46)]
        assert torch.allclose(x.cand[i][..., same].float(), y.cand.float().mean(0)[..., same], atol=4e-3)
        assert torch.allclose(x.score[i], y.score.mean(0), rtol=1e-4, atol=0.01) and (x.valid[i] == y.valid[0]).all()
        checked += len(set(map(tuple, o["maybe"]))) > 1
    assert checked > 10


# ---------------------------------------------------------------- more than 8 cards in hand


def test_large_hands_equal_the_engine(large):
    """9 to 16 cards: everything legal can be chosen, except what would let The Serpent grow the hand beyond 16. Scores are right."""
    rng, checked = random.Random(1), Counter()
    for env, o, name in large:
        raw = encode([o])
        assert width(raw.cards) == (N_HAND if len(o["hand"]) <= N_HAND else WIDE)
        ((_, raw),) = by_width(raw)
        x, p = features(raw), seen(raw)
        able = x.valid[0].nonzero()[:, 0].tolist()
        fits = lambda m: "serpent" not in name or len(o["hand"]) - m.bit_count() + 3 <= WIDE
        assert {PICKS[i] for i in able} == {a[1] for a in env.legal_actions() if a[0] == "play" and fits(a[1])}
        for i in rng.sample(able, 12):
            kind, points = scored(env, ("play", PICKS[i]))
            assert HANDS[p.kind[0, i]] == kind and abs(p.mean[0, i].item() - points) <= max(1, points * 2e-6), (name, o["hand"], PICKS[i])
            checked[len(o["hand"])] += 1
    assert all(checked[n] >= 24 for n in range(8, 17)), checked


def test_ways_to_select_keep_their_numbers():
    """The 218 ways for 8 cards come first in the list for 16, so a way has the same number in every hand."""
    for grid in GRID.values():
        assert PICKS[: grid.n] == grid.masks.tolist() and grid.size.tolist() == [m.bit_count() for m in PICKS[: grid.n]]
    assert N_SUB == GRID[8].n == 218


def test_batches_of_all_kinds(net, large, dark):
    """Computed together or alone, a position gets the same answer; also after samples were stored with 16 places."""
    obs = [o for _, o, _ in large[::9]] + dark[:20]
    x = pack(upload(*digits(obs)))
    with torch.no_grad():
        whole, stored = decide(x, net), decide(x.wide(), net)
        assert torch.allclose(whole.joint().exp(), stored.joint().exp(), atol=1e-5) and torch.allclose(whole.joint().exp().sum(1), torch.ones(len(obs), device=DEVICE), atol=1e-4)
        for i in range(0, len(obs), 4):
            one = decide(pack(encode([obs[i]])), net)
            n = one.sub.shape[2]
            assert torch.allclose(one.sub[0].exp(), whole.sub[i, :, :n].exp(), atol=1e-4) and torch.allclose(one.use[0].exp(), whole.use[i].exp(), atol=1e-4)
            assert torch.allclose(one.value[0], whole.value[i], atol=1e-4) and rows(x, slice(i, i + 1)).cards.shape[0] == 1
