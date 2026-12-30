"""Training: who gets credit for what, that learning sees exactly what was played, and that a run can be continued."""

import itertools
import json
import pickle
import zlib
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_jokerless import SUITS, Env  # noqa: E402

from training import learn, network, pool, splits  # noqa: E402
from training.crew import Crew, Squad, Start, drive  # noqa: E402
from training.decks import PLAIN, random_start  # noqa: E402
from training.encoding import DEVICE, N_HAND, WIDE, num, width  # noqa: E402
from training.learn import GOAL, WORTH, Track, Train, chain, credit, launcher, ratio_error, roll_on, update  # noqa: E402
from training.network import OneNet, decide  # noqa: E402
from training.pool import FINAL, SHORT, Pool, spots  # noqa: E402
from training.splits import train_root  # noqa: E402
from training.tables import BOSS_ANTE, OBSERVATORY, PLANET_HAND  # noqa: E402

# ---------------------------------------------------------------- credit


def test_credit_by_hand():
    """Two games, no discount, λ = 0.5. Game 0 is won after three decisions, game 1 is still running: its last decision only says what came after the one before."""
    who = [np.array([0, 1]), np.array([0]), np.array([0, 1])]
    value = np.array([[0.2], [0.5], [0.4], [0.7], [0.6]], np.float32)  # game 0: 0.2, 0.4, 0.7; game 1: 0.5, 0.6
    adv = credit(who, value, np.array([[1.0], [0.0]]), 0.5, np.array([False, True]))
    third = 1 - 0.7
    second = 0.7 - 0.4 + 0.5 * third
    assert adv[:, 0] == pytest.approx([0.4 - 0.2 + 0.5 * second, 0.6 - 0.5, second, third, 0.0], abs=1e-6)


def test_blinds_and_shops_form_one_line():
    """The decisions of both sides, put in the order they were made, get the same credit as each game worked out alone, step by step from the end."""
    rng, n, clock = np.random.default_rng(0), 12, itertools.count()
    tracks = {k: SimpleNamespace(who=[], when=[], rows=[], states=lambda: "x") for k in ("play", "shop")}
    lines, left = [[] for _ in range(n)], rng.integers(3, 15, n)
    while (live := np.flatnonzero(left > 0)).size:
        side = rng.random(len(live)) < 0.5
        for k, on in (("shop", side), ("play", ~side)):
            if not on.any():
                continue
            t, who, value = tracks[k], live[on], torch.from_numpy(rng.random((on.sum(), GOAL)).astype(np.float32)).to(DEVICE)
            spot, one = sum(len(w) for w in t.who), torch.ones(len(who), device=DEVICE)
            t.who.append(who), t.when.append(next(clock)), t.rows.append((0 * one, 0 * one, value, one))
            for j, g in enumerate(who):
                lines[g].append((k, spot + j, value[j].cpu().numpy()))
        left[live] -= 1
    outcome, waiting = (rng.random((n, GOAL)) < 0.5).astype(np.float32), rng.random(n) < 0.4
    out = chain(tracks, outcome, 0.95, waiting)
    for g, line in enumerate(lines):
        after, acc = (line[-1][2] if waiting[g] else outcome[g]), 0.0
        for step, (side, row, value) in enumerate(reversed(line)):
            acc = after - value + 0.95 * acc
            after = value
            assert out[side]["adv"][row].item() == pytest.approx(acc[-1], abs=1e-5)  # only the last Ante pays
            assert np.allclose(out[side]["ret"][row].cpu().numpy(), acc + value, atol=1e-5)
            assert out[side]["free"][row].item() == float(not (waiting[g] and step == 0))
    assert WORTH.tolist() == [0] * 7 + [1]


def test_learning_sees_what_was_played():
    """Samples from hands of 8 and of 9 cards are stored together; the probabilities worked out again are those from playing, and an update runs."""
    torch.manual_seed(0)
    net = OneNet(d=16, hidden=32, z=32, head=16).to(DEVICE)
    net.far.worth.copy_(torch.from_numpy(WORTH))
    rich = lambda i: {"dollars": 50, "levels": dict.fromkeys(("Straight", "Flush", "Pair"), 9)} | ({"vouchers": ["v_paint_brush"], "consumables": ["c_strength"]} if i % 2 else {})
    crew = Crew(2, lambda i: Start(train_root(0, i), rich(i))).flow(16)
    tracks = {"play": Track(200), "shop": Track(200)}
    ids, passed = roll_on(net, crew, tracks, 0.01, 12)
    crew.close()
    assert (passed >= 0).sum() >= 12 and len(ids) == len(passed) and max(w.max() for t in tracks.values() for w in t.who) < len(ids)
    batches = chain(tracks, (passed[:, None] > np.arange(GOAL)).astype(np.float32), 0.95, passed < 0)
    n = num(batches["play"]["x"].raw(), "n_hand")
    assert width(batches["play"]["x"].cards) == WIDE and (n > N_HAND).sum() > 20 and (n <= N_HAND).sum() > 20
    assert max(ratio_error(net, batches[k], [len(w) for w in t.who]) for k, t in tracks.items()) < 1e-3
    old, opt, cfg = {k: v.clone() for k, v in net.state_dict().items()}, torch.optim.Adam(net.parameters(), 1e-3), Train("x", "x", 0, minibatch=128, epochs=1)
    changed = lambda: {k.split(".")[0] for k, v in net.state_dict().items() if not torch.equal(v, old[k])}
    update(net, opt, batches, cfg, False)
    assert changed() == {"far"}  # first only the value head learns
    told = update(net, opt, batches, cfg, True)
    assert {"trunk", "card", "slot", "item", "pick", "keep", "kind", "sub"} <= changed() and all(0 <= told[k]["kl"] < 0.5 for k in tracks)


# ---------------------------------------------------------------- where games start


def test_ranges_never_overlap():
    """Exam openings, those kept for the final version, those nobody has seen, and those for training."""
    fixed = [x for x in vars(splits).values() if isinstance(x, range)]
    ends = sorted((r[0], r[-1]) for r in fixed)
    assert len(fixed) == 3 and all(a[1] < b[0] for a, b in zip(ends, ends[1:])) and len(splits.EXAM) == len(splits.FRESH) == 8192
    assert ends[-1][1] < train_root(0, 0) and train_root(99, splits._BLOCK - 1) < splits.branch_seed(0, 0)


def test_random_decks():
    """All kinds of changed decks occur, the engine accepts them, and the same random numbers give the same deck."""
    seen, sizes = Counter(), []
    for i in range(200):
        s = random_start(np.random.default_rng(i))
        assert s == random_start(np.random.default_rng(i)) and Env(i, s).observe()["ante"] == 1
        deck = s["deck"]
        sizes.append(len(deck))
        seen.update({"suit": max(sum(c[0] == x for c in deck) for x in SUITS) > 15, "blue": any(c[4] == "Blue" for c in deck), "glass": any(c[2] == "m_glass" for c in deck)})
        seen.update({"star": any(sum(x is not None for x in c[2:]) > 1 for c in deck), "thin": len(deck) < 52, "money": "dollars" in s, "death": "consumables" in s})
    assert all(seen[k] > 10 for k in ("suit", "blue", "glass", "star", "thin", "money", "death")) and max(sizes) == len(PLAIN) == 52


EASY = 0.03  # targets this low let an untrained network get far


@pytest.fixture(scope="module")
def store(net, tmp_path_factory):
    """A small collection of practice positions, made from games of the untrained network."""
    roots, crew = range(7_300, 7_340), Squad([begin_easy(Start(r)) for r in range(7_300, 7_340)])
    drive(net, crew, lambda x, _: net(x).logp.argmax(1), lambda x, _: decide(x, net).greedy())
    logs = [crew.games[i].log for i in range(len(roots))]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pool, "Env", lambda root: Env(root, None, EASY))
        found = [x for i, r in enumerate(roots) for x in spots((i, r, logs[i]))]
    out = tmp_path_factory.mktemp("data")
    (out / "pool").mkdir()
    (out / "pool" / "tiny.pkl").write_bytes(pickle.dumps({"roots": [*roots], "logs": [zlib.compress(pickle.dumps(x)) for x in logs], "spots": np.array(found)}))
    return out, found, logs


def begin_easy(start):
    """begin with low targets, because these positions come from such games."""
    from training.game import Game

    env = Env(start.seed, start.state, EASY)
    for a in start.actions:
        env.step(a)
    if start.boss:
        env.set_boss(start.boss)
    if start.reseed is not None:
        env.resample_hidden(start.reseed)
    return Game(env, start.until)


@pytest.fixture
def tiny(store, monkeypatch):
    monkeypatch.setattr(pool, "DATA", store[0])
    monkeypatch.setattr(pool, "Env", lambda root: Env(root, None, EASY))
    monkeypatch.setattr("training.crew.begin", begin_easy)
    kept = Pool.__init__

    def small(self, name):  # accept Antes with only a few positions
        kept(self, name)
        ante, door = self.spots[:, 2], self.spots[:, 3] == 1
        self.rows = {at: {a: r for a in range(2, 9) if len(r := np.flatnonzero((door == at) & (ante == a)))} for at in (False, True)}

    monkeypatch.setattr(Pool, "__init__", small)
    return Pool("tiny")


def test_positions_are_first_shops_and_boss_doors(store):
    _, found, logs = store
    assert len(found) > 100 and max(ante for _, _, ante, _ in found) >= 5
    for game, step, ante, door in found[::7]:
        env = Env(7_300 + game, None, EASY)
        for a in logs[game][:step]:
            env.step(a)
        o = env.observe()
        assert o["ante"] == ante and o["next_blind"] == ("Boss" if door else "Small") and o["phase"] == ("blind_select" if door else "shop")


def test_practice_games(tiny):
    """The same random numbers give the same start. The Boss is the one asked for and allowed in this Ante; what comes later depends on the redraw."""
    seen = set()
    for i in range(60):
        kind = ("door", "ante")[i % 2]
        a, b = (tiny.start(kind, np.random.default_rng(i), 5) for _ in range(2))
        assert a == b
        game = begin_easy(a)
        assert game.obs is None or game.obs["ante"] == a.until and game.obs["blinds"][2] == a.boss
        assert a.until == 8 if a.boss in FINAL else BOSS_ANTE[a.boss] <= a.until <= 7
        seen.add(a.boss)
    assert len(seen) > 8 and set(SHORT) == {"door", "ante"}


def test_blue_seals_and_observatories_to_practise_with(tiny):
    """Only what the kind is about is changed: 1 to 4 more Blue Seals and sometimes a Death; or both vouchers and any number of held Planet cards."""
    more, stars = set(), Counter()
    for i in range(60):
        s = tiny.start("blue", np.random.default_rng(i), 1_000 + i)
        assert s.seed == 1_000 + i and s.until == 0 and s.state["ante"] < 6
        o = Env(s.seed, s.state).observe()
        assert o["ante"] == s.state["ante"] and len(s.state["consumables"]) <= o["consumable_slots"]
        more.add(sum(c[4] == "Blue" for c in s.state["deck"]))
        s = tiny.start("scope", np.random.default_rng(i), 1_000 + i).state
        o = Env(1, s).observe()
        assert {"v_telescope", OBSERVATORY} <= set(o["vouchers"]) and len(s["consumables"]) <= o["consumable_slots"]
        stars[max([0, *Counter(k for k in s["consumables"] if k in PLANET_HAND).values()])] += 1
    assert min(more) >= 1 and len(more) >= 4 and set(stars) >= {0, 1, 2}


# ---------------------------------------------------------------- a whole run


def test_a_run_and_its_continuation(tiny, store, net, monkeypatch):
    """A tiny training with practice games: the probabilities agree, practice games stop early, and after a break it continues with new games."""
    monkeypatch.setattr(learn, "DATA", store[0])
    (store[0] / "old").mkdir()
    torch.save({"net": net.state_dict()}, store[0] / "old" / "policy_1.pt")
    cfg = Train("old", "new", 7, "tiny", updates=4, warm=1, games=8, gift=4, drill="door:12,ante:6,blue:1,scope:1", flow=24, crew=2, save=2, minibatch=256, epochs=1)
    launch, block = launcher(cfg)
    assert block == 32 and launch(3) == Start(train_root(7, 3)) and launch(9).state["deck"] and launch(12).until and launch(31).state["vouchers"] and launch(32).seed == train_root(7, 32)
    assert launcher(cfg, 3)[0](5) == launch(5 + 3 * block)
    learn.train(cfg)
    out = store[0] / "new-7"
    told = lambda: [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    whole = told()
    assert [r["update"] for r in whole] == [1, 2, 3, 4] and whole[0]["ratio error"] < 1e-3 and all(np.isfinite(r["play"]["critic"]) for r in whole)
    half = learn.saved("new-7", 2)
    assert "adam" in half and "adam" not in learn.saved("new-7") and learn.last("new-7") == 4 and network.load(half["net"]).far.worth.tolist() == WORTH.tolist()
    (out / "policy_4.pt").unlink()
    learn.train(replace(cfg, resume=2))
    rows = told()
    assert [r["update"] for r in rows] == [1, 2, 3, 4] and rows[:2] == whole[:2] and rows[2]["launched"] > whole[-1]["launched"] and rows[2]["ratio error"] < 1e-3
    assert any((learn.saved("new-7")["net"][k] != v).any() for k, v in half["net"].items())
