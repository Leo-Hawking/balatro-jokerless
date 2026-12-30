"""Rounds: calibration moves one constant, averages are averages, exams are not repeated, a broken training continues, and games can be read."""

import gzip
import json
import pickle

import numpy as np
import pytest
from conftest import opening

torch = pytest.importorskip("torch")

from balatro_jokerless import Env  # noqa: E402

from training import learn, replay, rounds  # noqa: E402
from training.crew import Squad, Start, begin, drive, play_out  # noqa: E402
from training.encoding import DEVICE  # noqa: E402
from training.learn import WORTH, Train, last  # noqa: E402
from training.network import OneNet, decide, size  # noqa: E402
from training.rounds import shift  # noqa: E402


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Runs and exams are written to an empty folder; exams have 6 openings."""
    for module in (learn, rounds):
        monkeypatch.setattr(module, "DATA", tmp_path)
    monkeypatch.setattr(rounds, "FOLDER", tmp_path / "exams")
    monkeypatch.setattr(rounds, "EXAM", range(7_500, 7_506))
    for k in range(3):
        torch.manual_seed(k)
        net = OneNet(d=16, hidden=16, z=16, head=16).to(DEVICE)
        net.far.worth.copy_(torch.from_numpy(WORTH))
        (tmp_path / f"tiny-{k}").mkdir()
        torch.save({"net": net.state_dict(), "update": 33}, tmp_path / f"tiny-{k}" / "policy_33.pt")
    return tmp_path


def test_shift_finds_the_constant():
    """Results made up with known constants give back these constants. Antes already beaten do not count."""
    rng, by = np.random.default_rng(0), np.array([0.4, -0.7])
    told = rng.uniform(0.05, 0.9, (200_000, 2))
    told[:50_000, 0] = 1.0
    moved = 1 / (1 + np.exp(-np.log(told.clip(max=1 - 1e-9)) + np.log1p(-told.clip(max=1 - 1e-9)) - by))
    assert np.abs(shift(told, (rng.random(told.shape) < moved).astype(float)) - by).max() < 0.03


def test_calibration_changes_the_value_head_only(home):
    rounds.calibrate("tiny-0", games=8, batches=1)
    old, new = learn.saved("tiny-0")["net"], learn.saved("tiny-0-fit")["net"]
    assert {k for k in old if not torch.equal(old[k], new[k])} == {"far.net.2.bias"}


def test_mean_exam_and_table(home, monkeypatch):
    """The average is the average. An exam saves every action, is not played twice, and the table says what one finds by hand."""
    runs = [f"tiny-{k}" for k in range(3)]
    rounds.mean("tiny-mean", runs)
    states, mean = [learn.saved(r)["net"] for r in runs], learn.saved("tiny-mean")["net"]
    assert all(torch.allclose(v.float(), torch.stack([s[k].float() for s in states]).mean(0), atol=1e-6) for k, v in mean.items())
    for run in ("tiny-0", "tiny-mean"):
        rounds.exam(run)
        games, saved = pickle.loads(gzip.decompress(rounds.path(run, "-games.pkl.gz").read_bytes())), np.load(rounds.path(run, ".npz"))
        assert [r for r, _ in games] == saved["root"].tolist() == [*range(7_500, 7_506)]
        for (root, log), stage in zip(games, saved["stage"]):
            env, won = Env(root), 0
            for a in log:
                won += sum(e[0] in ("blind_defeated", "won") for e in env.step(a)[2])
            assert not env.legal_actions() and won <= stage <= 24
    monkeypatch.setattr(rounds, "play_out", None)
    rounds.exam("tiny-0")  # would fail if it were played again
    a, b = np.array([24, 24, 3, 0]), np.array([24, 9, 6, 0])
    for name, stage in (("a", a), ("b", b)):
        np.savez(rounds.path(name, ".npz"), root=np.arange(4), stage=stage)
    lines = rounds.tell(["a", "b"])
    margin = 1.96 * np.std([0, -100, 0, 0], ddof=1) / 2
    assert lines[0].startswith("| 4 openings | won |") and f"| b | 25.00% | -25.00 ±{margin:.2f} | 3.250 |" in lines[3]
    assert lines[-3] == "| a | 75.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% |"


def test_go_continues_and_skips_what_is_done(home, monkeypatch):
    """The first training breaks off after update 11, the second before it saved anything: one continues, the other starts again. Later nothing is repeated."""
    calls, done, crash = [], [], {1: 11, 2: 0}

    def fake(command, **_):
        calls.append(command[3:])
        assert command[1:3] == ["-m", "training.learn"]
        start, tag, seed, *more = command[3:]
        at = int(more[more.index("--resume") + 1])
        folder = home / f"{tag}-{seed}"
        assert start == "tiny-0-fit" and bool(at) == folder.exists()  # an existing folder without continuing would be an error
        folder.mkdir(exist_ok=True)
        end = crash.pop(int(seed), Train.updates)
        for u in (11, Train.updates):
            if u <= end:
                (folder / f"policy_{u}.pt").touch()

    monkeypatch.setattr(rounds.subprocess, "run", fake)
    monkeypatch.setattr(rounds, "calibrate", lambda run: (home / f"{run}-fit").mkdir() or (home / f"{run}-fit" / "policy_1.pt").touch())
    monkeypatch.setattr(rounds, "mean", lambda new, runs: done.append((new, runs)))
    monkeypatch.setattr(rounds, "exam", lambda run: done.append(run))
    monkeypatch.setattr(rounds, "games_of", lambda run: f"games of {run}")
    monkeypatch.setattr(rounds.practice, "path", lambda name: home / name)
    monkeypatch.setattr(rounds.practice, "build", lambda name, games: done.append((name, games)) or (home / name).touch())
    rounds.go("tiny-0", "next", [1, 2, 3], "pool")
    assert [(c[2], c[c.index("--resume") + 1]) for c in calls] == [("1", "0"), ("1", "11"), ("2", "0"), ("2", "0"), ("3", "0")]
    end = [("next-mean", ["next-1", "next-2", "next-3"]), "next-mean"]
    assert done == ["tiny-0", ("pool", "games of tiny-0"), *end] and len([*home.glob("*-broken-*")]) == 1
    rounds.go("tiny-0", "next", [1, 2, 3], "pool")
    assert len(calls) == 5 and last("next-3") == Train.updates and done[4:] == ["tiny-0", *end]


def test_games_can_be_read(net, monkeypatch):
    """Every action of a game becomes text, whatever it was: cards by name, with what was added to them."""
    starts = {i: opening(i) for i in range(6)}
    squad = Squad([begin(Start(seed, state)) for seed, state, _ in starts.values()])
    drive(net, squad, lambda x, _: net(x).logp.argmax(1), lambda x, _: decide(x, net).greedy())
    text = ""
    for i, (seed, state, _) in starts.items():
        with monkeypatch.context() as patch:
            patch.setattr(replay, "Env", lambda root, state=state: Env(root, state))
            story = replay.story(seed, squad.games[i].log)
        assert story.startswith(f"Opening {seed}") and story.count("| play ") + story.count("| discard ") == sum(a[0] in ("play", "discard") for a in squad.games[i].log)
        text += story
    assert "points to go" in text and "| lost" in text and "None" not in text
    assert replay.card(("Spades", 10, "m_glass", "holo", "Red", False, True)) == "x10♠[glass, holographic, red seal]" and replay.card(None) == "hidden"


def test_games_for_the_real_game(net):
    """Every action has a note, and the first option in it is the one that was taken."""
    for seed in ("7QK2M4XA", "1234ABCD", "ZZZZ9999"):
        game, env = replay.watched(net, seed), Env(seed)
        assert len(game["actions"]) == len(game["notes"]) and json.dumps(game)
        for a, note in zip(game["actions"], game["notes"]):
            o = env.observe()
            if note["rows"]:
                assert note["rows"][0][0] == replay.say(o, (*a[:2], None) if a[0] in ("use", "pick") else a, lambda j: f"hidden card @{j}@") and all(0 <= p <= 1 for _, p in note["rows"])
                assert (note["dark"] is not None) == (None in o["hand"])
            else:
                assert a == ("play_blind",)
            env.step(a)
        assert not env.legal_actions()


def test_hidden_cards_in_words(fights):
    """What each hidden card can be, as the panel in the real game shows it: at most five cards by name, otherwise nothing."""
    told = 0
    for o in [o for _, o in fights if None in o["hand"]][:80]:
        out = replay.dark(o)
        assert [i for i, _ in out] == [i for i, c in enumerate(o["hand"]) if c is None]
        for j, (_, text) in enumerate(out):
            some = {v[j][:2] if v[j][2] != "m_stone" else None for v in o["maybe"]}
            assert text is None if len(some) > 5 else len(text.replace("a Stone Card", "stone").split()) == len(some)
            told += text is not None
    assert told > 5


def test_the_player_that_comes_with_the_code(home):
    """training/player.pt is found as the run "player" when there is no folder of that name, and it is a whole network that wins or loses real games."""
    assert learn.PLAYER.exists() and last("player") == 1 and last("nobody") == 0
    net = rounds.player("player")
    assert size(net) == size(OneNet()) and net.far.worth.tolist() == WORTH.tolist()
    logs, stage = play_out(net, [2_190_000, 2_190_001], workers=1)
    assert all(logs) and (stage >= 0).all() and (stage <= 24).all()
    (home / "player").mkdir()
    torch.save({"net": net.state_dict()}, home / "player" / "policy_7.pt")
    assert last("player") == 7
