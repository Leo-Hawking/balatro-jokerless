"""一轮一轮接着练：断了能接上、考试的开局不撞、参数真的取了平均、考过的不重考、两边的差算得对。"""

import gzip
import pickle
from dataclasses import fields

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

import training.ante_two  # noqa: E402
import training.vote  # noqa: E402
from training import rounds  # noqa: E402
from training.crew import Crew  # noqa: E402
from training.encoding import DEVICE  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.onelearn import Train  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.runner import HANDY  # noqa: E402
from training.shopnet import ShopNet  # noqa: E402
from training.splits import CONFIRM11, TEST  # noqa: E402


def test_the_two_halves_never_meet():
    """平时考试用的、确认第一版的、确认最终版的，互不相交，也碰不到封存的那批；存结果的文件也各是各的。"""
    usual, fresh, final = (rounds.openings(x) for x in (False, True, "final"))
    assert len(usual) == len(fresh) == len(final) == 8192 == len({*usual, *fresh, *final}) / 3
    assert {*usual, *fresh} == {*CONFIRM11} and not {*usual, *fresh, *final} & {*TEST}
    assert len({rounds.path("x", f) for f in (False, True, "final")}) == 3


def test_versus_by_hand():
    a, b = np.array([24, 24, 3, 0]), np.array([24, 9, 6, 0])
    win, far = rounds.versus(a == 24, b == 24), rounds.versus(a // 3, b // 3, 1)
    assert win[0] == 25 and win[1] == pytest.approx(1.96 * 50 / 2)  # 四局的差是 0、100、0、0
    assert far[0] == 1 and far[1] == pytest.approx(1.96 * np.std([0, 5, -1, 0], ddof=1) / 2)


@pytest.mark.parametrize("one", [False, True])
def test_go_resumes_and_skips_finished_steps(one, tmp_path, monkeypatch):
    """第一次训练在第 11 次更新以后断掉，第二次还没存档就断掉：前一个接着练，后一个重来；全做完以后再跑一遍，什么都不重做。起点是合成一个的网络，就换成 onelearn 练，别的一样。"""
    monkeypatch.setattr(rounds, "DATA", tmp_path)
    monkeypatch.setattr(rounds, "snapshot", lambda name: {"one": {}} if one else {"net": {}, "shop": {}})
    monkeypatch.setattr(rounds, "OUT", tmp_path / "rounds")
    calls, merged, crash = [], [], {201: 11, 202: 0}

    def fake(cmd, **_):
        what, at = cmd[3], lambda name: cmd[cmd.index(name) + 1]
        calls.append(cmd[4:])
        if what == "training.calibrate":
            (tmp_path / f"{cmd[4]}-fit").mkdir()
            return (tmp_path / f"{cmd[4]}-fit" / "policy_66.pt").touch()
        assert what == ("training.onelearn" if one else "training.joint")
        if one:  # 给的参数它都认得
            assert cmd[4:6] == ["train", "T8-old-mean-fit"] and {n[2:] for n in cmd[6::2]} <= {f.name for f in fields(Train)} | {"last"}
            seed, name = int(at("--seed")), f"T8-one-s{at('--seed')}-{at('--tag')}"
        else:
            cfg = rounds.Config(**{k: type(getattr(rounds.Config, k))(at(f"--{k}")) for k in ("start", "seed", "tag", "goal", "tarot")})
            seed, name = cfg.seed, cfg.name
        assert ("--resume" in cmd) == (tmp_path / name).exists()  # 目录在，又不是接着练，会报错
        (tmp_path / name).mkdir(exist_ok=True)
        whole = Train.updates if one else rounds.UPDATES
        end = crash.pop(seed, whole)
        for u in (11, whole):
            if u <= end:
                (tmp_path / name / f"policy_{u}.pt").touch()

    monkeypatch.setattr(rounds.subprocess, "run", fake)
    monkeypatch.setattr(rounds, "merge", lambda name, runs: merged.append((name, runs)))
    monkeypatch.setattr(rounds, "exam", lambda tag, runs: merged.append((tag, runs)))
    assert rounds.go("T8-old-mean", "r9", [201, 202, 203], ["--last", "12"]) == "T8-r9-mean"
    trained = [c for c in calls if "--seed" in c]
    assert len(calls) == 6 and [c[c.index("--seed") + 1] for c in trained] == ["201", "201", "202", "202", "203"]
    assert [c[c.index("--resume") + 1] if "--resume" in c else "" for c in trained] == ["", "11", "", "", ""]
    assert all("T8-old-mean-fit" in c and c[c.index("--last") + 1] == "12" for c in trained)
    runs = [f"T8-{'one' if one else 'oldmeanfit'}-s{k}-r9" for k in (201, 202, 203)]
    assert merged == [("T8-r9-mean", runs), ("r9", ["T8-r9-mean"])]
    assert len([*tmp_path.glob("*-broken-*")]) == 1
    rounds.go("T8-old-mean", "r9", [201, 202, 203])
    assert len(calls) == 6


@pytest.mark.parametrize("wins, done", [([400, 440, 480, 481, 482, 700], 4), ([400, 380, 390, 700], 2), ([400, 440, 480, 520], 3)])
def test_on_stops_when_two_rounds_add_nothing(wins, done, monkeypatch, capsys):
    """每一轮从上一轮的结果接着练，编号不重用；最近两轮合起来涨得看得出来就继续，看不出来就停，编号用完也停。"""
    scores = {n: np.where(np.arange(1000) < w, 24, 9) for n, w in zip(["win", *(f"on{k}" for k in range(1, 9))], wins)}
    ran = []
    monkeypatch.setattr(rounds, "stage", lambda name, fresh=False: scores[name])
    monkeypatch.setattr(rounds, "go", lambda *a: ran.append(a) or f"T8-{a[1]}-mean")
    assert rounds.on("T8-win-mean", "win", "on", [*range(253, 253 + 3 * (len(wins) - 1))]) == ["win", *(f"on{k}" for k in range(1, done + 1))]
    assert [r[0] for r in ran] == ["T8-win-mean", *(f"T8-on{k}-mean" for k in range(1, done))]
    assert [s for r in ran for s in r[2]] == [*range(253, 253 + 3 * done)]
    assert ("还没有练到涨不动" in capsys.readouterr().out) == (done == len(wins) - 1 and wins[-1] == 520)


def test_recipe_is_what_the_trainer_understands():
    """练法里的每个参数，training.joint 都认得，名目也都对；能做的动作全部放开，接着练才不会丢掉已经学会的。"""
    names, values = rounds.RECIPE[::2], rounds.RECIPE[1::2]
    cfg = rounds.Config(**{n[2:]: type(getattr(rounds.Config, n[2:]))(v) for n, v in zip(names, values)})
    assert cfg.goods == HANDY and cfg.updates == rounds.UPDATES and cfg.save == rounds.KEEP and len(cfg.drills) == 2060


def test_one_round(tmp_path, monkeypatch, capsys):
    """三份小网络取平均，考 6 局：练的时候能做的动作考试时也都放开；存下的动作照着走一遍，走到的地方和记的一样；再考一次不重打；汇总里的差和手算的一样。"""
    for module in (training.ante_two, training.vote):
        monkeypatch.setattr(module, "DATA", tmp_path)
    monkeypatch.setattr(rounds, "OUT", tmp_path / "rounds")
    monkeypatch.setattr(rounds, "HALF", 6)
    config, runs = dict(goal=8, draws=1, tarot=1, standard=1, spectral=1, voucher=1, skip=1, handy=1, ban=""), []
    levels, start = set(), Crew.start
    monkeypatch.setattr(Crew, "start", lambda self, games, *more: (levels.update(int(g[4]) for g in games), start(self, games, *more))[1])
    for k in range(3):
        torch.manual_seed(k)
        play, shop = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
        for net in (play, shop):
            net.far.worth.copy_(torch.from_numpy(worths("exp1.5", 8)))
        runs.append(f"T8-tiny-s{k}")
        (tmp_path / runs[-1]).mkdir()
        torch.save({"net": play.state_dict(), "shop": shop.state_dict(), "config": config, "seen": 22}, tmp_path / runs[-1] / "policy_22.pt")
    monkeypatch.setattr("sys.argv", ["rounds", "mean", "T8-tiny-mean", *runs])
    rounds.main()
    each, mean = [training.ante_two.snapshot(r) for r in runs], training.ante_two.snapshot("T8-tiny-mean")
    for part in ("net", "shop"):
        for name, w in mean[part].items():
            assert torch.allclose(w.float(), torch.stack([x[part][name].float() for x in each]).mean(0), atol=1e-6), name
    for tag, run in (("one", "T8-tiny-mean"), ("three", ",".join(runs))):
        monkeypatch.setattr("sys.argv", ["rounds", "exam", tag, run])
        rounds.main()
        logs, stage = pickle.loads(gzip.decompress(rounds.path(tag, tail="-logs.pkl.gz").read_bytes())), rounds.stage(tag)
        assert len(logs) == len(stage) == 6 and np.load(rounds.path(tag))["runs"].tolist() == run.split(",")
        for root, log, far in zip(rounds.openings(), logs, stage):
            env, passed = Env(int(root)), 0
            for a in log:
                passed += sum(e[0] == "blind_defeated" for e in env.step(a)[2])
            assert not env.legal_actions() and passed <= far < 24
    assert levels == {HANDY}
    before = rounds.path("one").stat().st_mtime_ns
    rounds.exam("one", ["T8-tiny-mean"])
    assert rounds.path("one").stat().st_mtime_ns == before
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["rounds", "tell", "one", "three"])
    rounds.main()
    rows = [r for r in capsys.readouterr().out.splitlines() if r.startswith(("| one", "| three"))]
    far = rounds.versus(rounds.stage("three") // 3, rounds.stage("one") // 3, 1)
    assert len(rows) == 2 and f"{far[0]:+.3f} ±{far[1]:.3f}" in rows[1]
