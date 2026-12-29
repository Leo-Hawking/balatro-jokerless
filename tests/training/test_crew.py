"""几个进程分头推进对局：抽到的动作、样本、结果都要和一个进程逐局推进时完全一样。"""

import json
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

import training.ante_two  # noqa: E402
import training.average  # noqa: E402
import training.crew  # noqa: E402
import training.evaluate  # noqa: E402
import training.joint  # noqa: E402
import training.replay  # noqa: E402
from training.studies import watch  # noqa: E402

from training.crew import Crew, Squad, begin, contest, drive, tour  # noqa: E402
from training.decks import altered  # noqa: E402
from training.encoding import DEVICE, PICKS, encode  # noqa: E402
from training.evaluate import aimed, greedy, place, run  # noqa: E402
from training.joint import Config, Track, credit, launcher, roll_on, rollout  # noqa: E402
from training.models import PlayNet, what  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.replay import play as play_out  # noqa: E402
from training.runner import Game  # noqa: E402
from training.shopnet import GAIN_COL, GHOST_COLS, N_PICKS, PRICE_COL, ShopNet, shopping, visit  # noqa: E402
from training.tarot import decide, pack  # noqa: E402

GOODS, GOAL, HEAT = 3, 8, 0.01
STARTS = [(7_000 + i, {"dollars": 40}, 0.03) for i in range(24)]  # 目标分调得很低，乱打也能走到后面，拆得到各种包


@pytest.fixture(scope="module")
def nets():
    """没练过，但是参数都加了噪声：新网络的价值头从 0 开始，不加的话塔罗牌用在哪里都一样好，核对不出毛病。
    噪声都在处理器上抽，有没有显卡都是同一对网络。"""
    torch.manual_seed(0)
    pair = PlayNet(goal=GOAL).to(DEVICE), ShopNet(goal=GOAL).to(DEVICE)
    with torch.no_grad():
        for net in pair:
            net.far.worth.copy_(torch.from_numpy(worths("line2", GOAL)))
            for p in net.parameters():
                p.add_((torch.randn(p.shape) * 0.05).to(p))
    return pair


@torch.no_grad()
def one_by_one(play, shop, games, plays, visits):
    """没有分进程以前的写法：每局直接在这里走，塔罗包先挑目标再编码。"""
    passed, live = np.zeros(len(games), int), list(range(len(games)))
    while live:
        shops = [i for i in live if games[i].obs["phase"] != "hand"]
        hands = [i for i in live if games[i].obs["phase"] == "hand"]
        if shops:
            slots, x = visit(play, [games[i].obs for i in shops], [games[i].env for i in shops], GOODS, HEAT)
            act = visits.add(x, shop(x), shops, (x.valid.sum(1) > 1).float())
            for i, row, a in zip(shops, slots, act.tolist()):
                games[i].shop(row[a])
        if hands:
            raw = encode([games[i].obs for i in hands])
            x = pack(raw)
            act = plays.add(x, decide(x, play), hands, torch.ones(len(hands), device=DEVICE))
            kind, sub = what(act)
            sub = aimed(play, raw, kind, sub, HEAT)
            for i, k, s in zip(hands, kind.tolist(), sub.tolist()):
                before = games[i].obs
                if games[i].play(f"ante{GOAL}", k, s)[2] and before["next_blind"] == "Boss":
                    passed[i] = before["ante"]
        live = [i for i in live if games[i].obs]
    return passed


def samples(track):
    """这一方的全部样本：谁做的、网络输入、动作、概率、价值。"""
    rows = [torch.cat(c).cpu().numpy() for c in zip(*track.rows)]
    return [np.concatenate(track.who), *(f[: track.n].cpu().numpy() for f in track.store), *rows]


@pytest.mark.parametrize("workers", [0, 3])
def test_same_samples(nets, workers, monkeypatch):
    monkeypatch.setattr(training.crew, "HOLD", 1)  # 每轮都交，抽样的次序才和一局一局算一样
    fresh = lambda: [Game(Env(*x), None) for x in STARTS]
    results = []
    for how in ("old", "new"):
        torch.manual_seed(1)
        plays, visits = Track(100), Track(100)
        if how == "old":
            passed = one_by_one(*nets, fresh(), plays, visits)
        else:
            passed = rollout(*nets, Crew(GOODS, GOAL, workers).start(STARTS) if workers else fresh(), plays, visits, GOODS, HEAT, GOAL)
        results.append((passed, samples(plays), samples(visits)))
    (passed, *old), (again, *new) = results
    assert passed.max() >= 3 and (passed == again).all()
    for a, b in zip(old, new):
        assert len(a[0]) > 300 and all((x == y).all() for x, y in zip(a, b, strict=True))
    gain, ghosts = old[1][2][:, :N_PICKS, GAIN_COL], old[1][2][:, :N_PICKS, GHOST_COLS].any((1, 2))
    assert gain[ghosts].any() and gain[~ghosts].any()  # 商店样本里有挑好目标的塔罗包和幻灵包
    assert old[1][2][:, :N_PICKS, PRICE_COL].any(1).sum() > 5  # 也有估过价的标准包


def test_same_contest(nets, monkeypatch):
    for module in (training.crew, training.evaluate):  # 目标分调低，不然没练过的网络首盲就输
        monkeypatch.setattr(module, "Env", lambda root: Env(root, None, 0.03))
    roots = range(7_100, 7_140)
    a = run(roots, greedy(nets[0]), None, f"ante{GOAL}", shopping(nets[1], nets[0], GOODS))
    b = contest(*nets, Crew(GOODS, GOAL, 3), roots)
    assert a.keys() | {"built"} == b.keys() and a["stage"].max() > 6 and a["shop"].any(0).sum() > 4
    assert all((a[k] == b[k]).all() for k in a)


def test_contest_with_the_copying_rule(nets):
    """整局套上“拿死神抄强牌”的规则：战斗中只在强牌进手时用死神。没练过的网络自己几乎不用。"""
    star = altered([("Spades", r) for r in (3, 8)], enhancement="m_steel", edition="polychrome", seal="Red")
    starts = [(r, {"deck": star, "consumables": ["c_death"] * 2}, 0.03) for r in range(7_200, 7_240)]
    crew, used = Crew(GOODS, GOAL, 3), {}
    for rule in (None, "copy"):
        contest(*nets, crew, range(len(starts)), starts, rule)
        used[rule] = []
        for i, log in crew.logs().items():
            env = Env(*starts[i])
            for action in log[:60]:
                o = env.observe()
                if action[0] == "use" and o["phase"] == "hand" and o["consumables"][action[1]][0] == "c_death":
                    used[rule].append(any(c and sum(x is not None for x in c[2:5]) > 1 for c in o["hand"]))
                env.step(action)
    assert len(used["copy"]) > 20 and all(used["copy"]) and len(used[None]) < 5


def test_average_of_checkpoints(tmp_path, nets, monkeypatch):
    """几个存档取平均：参数就是逐项平均，范围以外的存档不算；只取一个存档，就和它自己一样。"""
    for module in (training.average, training.ante_two):
        monkeypatch.setattr(module, "DATA", tmp_path)
    run, states = "T8-T1-s9-deck", {}
    (tmp_path / run).mkdir()
    for u in (0, 20, 40, 60, 100):
        states[u] = [{k: v + 0.01 * u * torch.randn_like(v) if v.is_floating_point() else v for k, v in net.state_dict().items()} for net in nets]
        torch.save({"net": states[u][0], "shop": states[u][1], "config": {}, "seen": u}, tmp_path / run / f"policy_{u}.pt")
    assert training.average.saved(run) == [0, 20, 40, 60, 100] and training.average.saved(run, 20, 60) == [20, 40, 60] and training.average.saved(run, 60) == [60, 100]
    for updates in ([20, 40, 60], [100]):
        for i, net in enumerate(training.average.average(run, updates)):
            for k, v in net.state_dict().items():
                want = sum(states[u][i][k] for u in updates) / len(updates) if v.is_floating_point() else states[20][i][k]
                assert v.dtype == states[20][i][k].dtype and torch.allclose(v, want, atol=1e-6)


def test_watch(nets):
    """回放网页的数据：分层抽到的局确实属于那一层；每个动作一条，重算的首选和当时打的一样（不一样 trace 自己会报错）。"""
    crew = Crew(GOODS, GOAL, 2)
    stage = contest(*nets, crew, range(len(STARTS)), STARTS)["stage"]
    logs, book, kinds = crew.logs(), watch.Book(), set()
    layers = watch.draw(stage)
    assert sum(len(there) for _, there, _ in layers) == len(stage)
    for name, low, high in watch.LAYERS:
        assert all(i in there and (there == np.flatnonzero((low <= stage) & (stage <= high))).all() for n, there, i in layers if n == name)
    for i in sorted(logs, key=lambda i: len(logs[i]))[-4:]:  # 走得最远的几局，什么动作都有
        steps, scenes = watch.trace(*nets, GOODS, Env(*STARTS[i]), logs[i], book)
        assert [s["k"] for s in steps] == [a[0] for a in logs[i]] and scenes[0]["at"] == 0
        assert sum(c.get("won", False) for c in scenes if c["kind"] == "fight") == stage[i] and [c["kind"] for c in scenes[:2]] == ["fight", "shop"][: len(scenes)]
        for s in steps:
            kinds.add(s["k"])
            assert "mind" in s or "auto" in s or s["k"] == "play_blind"
            assert len(s["hand"]) + len(s["un"]) + len(s["go"]) >= 40 and max((*s["hand"], *s["un"], *s["go"])) < len(book.cards)
            if s["k"] in ("play", "discard"):
                assert abs(sum(s["mind"]["kinds"]) - 1) < 0.01 and len(s["mind"]["see"]) == GOAL and s["sel"] in [w.get("sel") for w in s["mind"]["ways"]]
    assert {"play", "discard", "leave_shop", "open_pack", "skip_pack"} <= kinds  # 没练过的网络拆包以后从来不拿
    json.dumps([steps, scenes, book.items, list(book.cards)])  # 都写得进网页


def test_tour_records_every_step(nets, monkeypatch):
    """几个进程一起打，每局的动作记录和逐局打的一样。"""
    for module in (training.crew, training.replay):
        monkeypatch.setattr(module, "Env", lambda root, start=None: Env(root, start, 0.03))
    roots = range(7_100, 7_130)
    logs, stage = tour(*nets, GOODS, roots, block=16)
    old, before = play_out(roots, greedy(nets[0]), None, f"ante{GOAL}", shop=shopping(nets[1], nets[0], GOODS))
    assert logs == old and (stage == before).all() and stage.max() > 6


def test_starting_from_a_recorded_step(nets):
    """从走过的局面接着打：先照着走到那一步，重抽没看到的牌，再走指定的一步。同样的种子结果一样，换种子会不一样。"""
    crew = Crew(GOODS, GOAL, 3)
    contest(*nets, crew, range(len(STARTS)), STARTS)
    logs = crew.logs()
    spots = []
    for start, log in zip(STARTS, (logs[i] for i in range(len(STARTS)))):
        env = Env(*start)
        for i, action in enumerate(log):
            if action == ("leave_shop",) and i > 10:
                spots.append((start, log[:i], env.observe()["ante"]))
                break
            env.step(action)
    assert len(spots) > 8
    first = begin((*spots[0][:2], 5, ("leave_shop",)))
    assert first.obs["phase"] != "shop" and first.obs["ante"] == spots[0][2]
    outcome = lambda seed: contest(*nets, crew, range(len(spots)), [(start, log, seed + i, ("leave_shop",)) for i, (start, log, _) in enumerate(spots)])
    a, b, c = outcome(100), outcome(100), outcome(900)
    assert (a["stage"] == b["stage"]).all() and (a["plays"] != c["plays"]).any()
    assert all(s >= 3 * (ante - 1) for s, (*_, ante) in zip(a["stage"], spots))


def test_halfway_counts_earlier_antes():
    env = Env(7_000, None, 0.001)
    game = Game(env, lambda obs, env: [("leave_shop",)])
    while game.obs and game.obs["ante"] < 3:
        game.play("ante8", 0, 0)
    squad = Squad([game], GOODS, GOAL)
    assert squad.results()[0]["stage"] == 3 * (game.obs["ante"] - 1) == 6


@pytest.mark.parametrize("heat, end", [(0.0001, "won"), (0.03, "lost")])
def test_a_first_move_that_ends_the_game_counts(heat, end):
    """指定的第一步就打完整局：一手打过最后一个 Boss 的算通关，输了的算到那个盲注，不能都记成 0。"""
    game = Game(Env(7_000, None, heat), lambda obs, env: [("leave_shop",)])
    while game.obs:
        before = game.obs
        game.play(f"ante{GOAL}", 0, PICKS.index(0b11111))
    assert game.env.observe()["phase"] == end
    last = begin(((7_000, None, heat), game.log[:-1], 5, game.log[-1]))
    assert last.obs is None
    stage = Squad([last], GOODS, GOAL).results()[0]["stage"]
    assert stage == place(before, end == "won") and (stage == 3 * GOAL if end == "won" else 0 < stage < 3 * GOAL)


def test_errors_reach_the_main_process():
    with pytest.raises(RuntimeError, match="子进程出错"):
        Crew(GOODS, GOAL, 2).start([(1, {"deck": "不是牌组"})]).look()


def test_unfinished_games_use_the_next_value():
    """没打完的局：最后一次决策的价值当作后续，它自己优势是 0；打完的局照旧。"""
    who = [np.array([0, 1]), np.array([1, 0]), np.array([0])]
    value, waiting = np.array([0.2, 0.3, 0.6, 0.5, 0.9]), np.array([True, False])
    adv = credit(who, value, np.array([0.0, 1.0]), 0.5, waiting)
    assert adv == pytest.approx([0.3 + 0.5 * 0.4, 0.3 + 0.5 * 0.4, 0.4, 0.4, 0.0], abs=1e-6)
    # 各底注分开时每一列单独算，和一列一列算一样
    both = credit(who, np.stack([value, value / 2], 1), np.array([[0.0, 0.0], [1.0, 0.0]]), 0.5, waiting)
    assert (both[:, 0] == adv).all() and (both[:, 1] == credit(who, value / 2, np.zeros(2), 0.5, waiting)).all()


def test_games_are_replaced_and_carried_over(nets):
    """一直补新局：每局的开局和一次开一批时一样；跨过两次更新的局，决策一次不多、一次不少。"""
    cfg = Config(seed=5, games=16, gift=8, tarot=1, standard=1, spectral=1, goal=GOAL)
    easy = lambda i: (*launcher(cfg)(i)[:2], 0.03)
    crew, seen, results = Crew(GOODS, GOAL, 3, easy).flow(20), [Counter(), Counter()], {}
    for u in range(2):
        torch.manual_seed(u)
        plays, visits = Track(100), Track(100)
        ids, passed, built = roll_on(*nets, crew, plays, visits, HEAT, 24)
        assert (passed >= 0).sum() == len(crew.over) >= 24 and (passed < 0).sum() <= 20 and len(crew.now.shops) + len(crew.now.hands) <= 20
        assert (built == np.where(passed < 0, -1, 0)).all()  # 没有指定改造打法
        for total, track in zip(seen, (plays, visits)):
            total.update(ids[np.concatenate(track.who)].tolist())
        results |= crew.over
        batch = plays.batch((passed[:, None] > np.arange(GOAL)).astype(np.float32), 0.9, nets[0].far.worth, passed < 0)
        assert (batch["free"] == 0).sum() == len({i for w in plays.who for i in w if passed[i] < 0}) and batch["adv"].isfinite().all()
    assert max(results) > 30  # 补过新局
    for i, r in results.items():
        used = r["count"]["used"]
        assert seen[0][i] == r["plays"] + r["discards"] + used and seen[1][i] == sum(r["count"].values()) - used


def test_flow_plays_the_same_games(nets):
    """两个网络都取最好的动作时，一直补新局打出来的每一局，和单独打那一局结果一样。"""
    cfg = Config(seed=6, games=16, gift=8, tarot=1, standard=1, spectral=1, goal=GOAL)
    easy = lambda i: (*launcher(cfg)(i)[:2], 0.03)
    best = lambda x, _: nets[1](x).logp.argmax(1), lambda x, _: decide(x, nets[0]).greedy()
    crew = Crew(GOODS, GOAL, 3, easy).flow(10)
    drive(*nets, crew, *best, enough=lambda: len(crew.over) >= 30)
    alone = Squad([Game(Env(*easy(i)), None) for i in range(max(crew.over) + 1)], GOODS, GOAL)
    drive(*nets, alone, *best)
    assert all(alone.results()[i] == r for i, r in crew.over.items())


def test_training_with_flow(tmp_path, nets, monkeypatch):
    """整条训练流程能跑通：没打完的局跨过更新，概率比始终是 1。"""
    start = {"net": nets[0].state_dict(), "shop": nets[1].state_dict(), "config": {}}
    monkeypatch.setattr(training.joint, "snapshot", lambda name: start)
    monkeypatch.setattr(training.joint.splits, "DEV_PILOT", range(7_200, 7_216))
    monkeypatch.setattr(training.joint, "openings", lambda *how, real=training.joint.openings: [(start, 0.03, plan) for start, _, plan in real(*how)])
    cfg = Config(start="x", tarot=1, standard=1, spectral=1, goal=GOAL, practice=0, games=16, gift=8, flow=24, crew=2, updates=3, check=2, warm=1, dev="pilot", minibatch=64, shop_minibatch=64)
    training.joint.train(cfg, tmp_path)
    rows = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and rows[0]["ratio error"] < 1e-3 and rows[-1]["launched"] > 48
