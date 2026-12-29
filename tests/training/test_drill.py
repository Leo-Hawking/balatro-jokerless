"""专项练习：从半路的局面接着打，Boss 换得对，打过这个底注就停，停下来时拿下一家店的估价当结果。"""

import json
import pickle
import zlib
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

import training.joint  # noqa: E402
import training.pool  # noqa: E402
from training.crew import Crew, begin, contest, drive  # noqa: E402
from training.encoding import BOSS_ANTE, DEVICE  # noqa: E402
from training.joint import Config, Track, launcher, roll_on, tails  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.pool import FINAL, SHORT, Pool, Spot, spots_of, weights  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.shopnet import ShopNet  # noqa: E402
from training.tarot import decide  # noqa: E402

GOODS, GOAL, EASY = 3, 8, 0.03
ROOTS = range(7_300, 7_340)


@pytest.fixture(scope="module")
def nets():
    torch.manual_seed(0)
    pair = PlayNet(goal=GOAL).to(DEVICE), ShopNet(goal=GOAL).to(DEVICE)
    with torch.no_grad():
        for net in pair:
            net.far.worth.copy_(torch.from_numpy(worths("exp1.5", GOAL)))
            for p in net.parameters():
                p.add_((torch.randn(p.shape) * 0.05).to(p))
    return pair


@pytest.fixture(scope="module")
def store(nets, tmp_path_factory):
    """一个小起点库：没练过的网络打目标分很低的局，多数能走到后面。"""
    crew = Crew(GOODS, GOAL, 3)
    contest(*nets, crew, ROOTS, [(r, None, EASY) for r in ROOTS])
    logs = crew.logs()
    crew.close()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training.pool, "Env", lambda root: Env(root, None, EASY))
        spots = [x for i, r in enumerate(ROOTS) for x in spots_of((i, r, logs[i]))]
    out = tmp_path_factory.mktemp("pool")
    (out / "7.pkl").write_bytes(pickle.dumps({"root": np.array(ROOTS), "logs": [zlib.compress(pickle.dumps(logs[i])) for i in range(len(ROOTS))], "spots": np.array(spots, float)}))
    return out, spots, logs


@pytest.fixture
def pool(store, monkeypatch):
    monkeypatch.setattr(training.pool, "OUT", store[0])
    kept = Pool.__init__

    def small(self, seed, goods):  # 库很小，一个底注凑不满 20 个
        kept(self, seed, goods)
        s = self.spots
        self.rows = {k: {a: np.flatnonzero((s[:, 3] == (k == "door")) & (s[:, 2] == a)) for a in range(2, 9)} for k in training.pool.KINDS}
        self.rows = {k: {a: r for a, r in v.items() if len(r)} for k, v in self.rows.items()}

    monkeypatch.setattr(Pool, "__init__", small)
    return Pool(7, GOODS)


def easier(start):
    """这批局面是目标分调低以后打出来的，重放时也要调低。"""
    return ((start[0][0], None, EASY, *start[0][3:]), *start[1:])


def test_spots_are_ante_openings_and_boss_doors(store):
    _, spots, logs = store
    assert len(spots) > 100 and max(x.ante for x in spots) >= 5
    for x in spots[::7]:
        env = Env(ROOTS[x.game], None, EASY)
        for a in logs[x.game][: x.step]:
            env.step(a)
        o = env.observe()
        assert o["ante"] == x.ante and o["next_blind"] == ("Boss" if x.door else "Small") and o["phase"] == ("blind_select" if x.door else "shop")
        assert (o["levels"]["Straight"], o["levels"]["Flush"]) == (x.straight, x.flush)


def test_starts(pool):
    """同样的随机数抽到同一个起点；Boss 换成了指定的，出现的底注合规矩；重抽种子不同，后面的牌就不同。"""
    seen = set()
    for i in range(60):
        kind = SHORT[i % 2]
        a, b = (easier(pool.start(kind, np.random.default_rng(i), 5)) for _ in range(2))
        assert a[1:] == b[1:]
        game = begin(a)
        assert game.until == a[5] and (game.obs is None or game.obs["ante"] == a[5] and game.obs["blinds"][2] == a[4])
        assert a[5] == 8 if a[4] in FINAL else BOSS_ANTE[a[4]] <= a[5] <= 7
        seen.add(a[4])
        if kind == "ante":
            assert game.obs["phase"] == "shop" and game.obs["next_blind"] == "Small"
            other = begin((*a[:2], 6, *a[3:]))
            assert game.obs == other.obs and game.env.legal_actions() == other.env.legal_actions()
    assert len(seen) > 8 and sum(weights().values()) == pytest.approx(1)
    assert pool.start("any", np.random.default_rng(0), 5)[4:] == ("", 0)


def test_stops_after_the_boss(nets, pool):
    """打过这个底注的 Boss 就停在下一家店；没过的照样算输。"""
    starts = [easier(pool.start(SHORT[i % 2], np.random.default_rng(i), i)) for i in range(60)]
    crew = Crew(GOODS, GOAL, 3).start(starts)
    drive(*nets, crew, lambda x, _: nets[1](x).logp.argmax(1), lambda x, _: decide(x, nets[0]).greedy())
    done = crew.results()
    crew.close()
    ends = {True: 0, False: 0}
    for i, x in enumerate(starts):
        r = done[i]
        ends[r["stopped"]] += 1
        assert r["boss"] == x[4]
        assert r["stage"] == 3 * x[5] if r["stopped"] else r["stage"] < 3 * x[5] or x[5] == 8
    assert min(ends.values()) > 5


def test_tails():
    track = Track(4)
    track.who = [np.array([0, 2]), np.array([2]), np.array([0])]
    values = torch.arange(8.0).reshape(4, 2)
    track.rows = [(None, None, values[:2], None), (None, None, values[2:3], None), (None, None, values[3:], None)]
    assert tails(track, 4).tolist() == [[6, 7], [0, 0], [4, 5], [0, 0]]


@pytest.fixture
def tiny(nets, pool, monkeypatch):
    """能很快练完的小训练：没练过的网络当起点，目标分调低，每批几十局。"""
    start = {"net": nets[0].state_dict(), "shop": nets[1].state_dict(), "config": {}}
    monkeypatch.setattr(training.joint, "snapshot", lambda name: start)
    monkeypatch.setattr(training.joint.splits, "DEV_PILOT", range(7_200, 7_208))
    monkeypatch.setattr(training.joint, "openings", lambda *how, real=training.joint.openings: [(start, EASY, plan) for start, _, plan in real(*how)])
    monkeypatch.setattr(Pool, "start", lambda self, *how, real=Pool.start: easier(real(self, *how)))
    return Config(start="x", tarot=1, standard=1, spectral=1, goal=GOAL, practice=0, games=8, gift=4, drill="door:20,ante:8,any:4", pool=7, flow=24, crew=2, updates=3, check=3, warm=1, dev="pilot", minibatch=64, shop_minibatch=64)


told = lambda out: [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]


def test_training_with_drills(tmp_path, tiny, monkeypatch):
    """整条训练流程能跑通：每批最后是专项练习，概率比始终是 1，停下来的局拿下一家店的估价当结果。"""
    cfg = tiny
    assert cfg.drills == ["door"] * 20 + ["ante"] * 8 + ["any"] * 4
    launch = launcher(cfg)
    assert launch(3)[0] == training.joint.splits.train_root(cfg.seed, 3) and launch(12)[5] > 0 and launch(43)[4:] == ("", 0) and launch(44)[0] == training.joint.splits.train_root(cfg.seed, 44)
    got = []
    monkeypatch.setattr(training.joint, "tails", lambda track, n, real=tails: got.append(real(track, n)) or got[-1])
    training.joint.train(cfg, tmp_path)
    rows = told(tmp_path)
    assert len(rows) == 3 and rows[0]["ratio error"] < 1e-3 and len(got) == 3
    assert sum(n for r in rows for _, n in r["drill"]["door"].values()) > 20 and all(len(r["drill"]["any"]) == 3 for r in rows)


def test_training_shows_the_last_shop(tmp_path, tiny, monkeypatch):
    """示范最后一家店：暖身时不示范，之后力度一次次减到 0。教材标得对不对见 test_lastshop.py。"""
    got = []
    monkeypatch.setattr(training.joint, "spending", lambda *how, real=training.joint.spending: got.append(real(*how)) or got[-1])
    training.joint.train(replace(tiny, last=2, updates=4, check=100, first=0), tmp_path)
    rows = told(tmp_path)
    assert [r["last"] for r in rows] == [0.0, 1.0, 0.5, 0.0] and rows[0]["ratio error"] < 1e-3 and len(got) == 4
    assert sum(int((t["calm"] > 0).sum()) for t in got) > 5 and all((r["stay"] is None) == (not (t["hint"] >= 0).any()) for r, t in zip(rows, got))


def test_training_goes_on_from_a_save(tmp_path, tiny):
    """断了从存档接着练：记录从断点接上，优化器的状态也接上，开过的局不再开。"""
    cfg = replace(tiny, updates=4, save=2, check=100, first=0)
    training.joint.train(cfg, tmp_path)
    whole, half = told(tmp_path), torch.load(tmp_path / "policy_2.pt")
    assert set(half["adam"]) == {"play", "shop"} and "adam" not in torch.load(tmp_path / "policy_4.pt")
    (tmp_path / "policy_4.pt").unlink()
    training.joint.train(replace(cfg, resume=2), tmp_path)
    rows, end = told(tmp_path), torch.load(tmp_path / "policy_4.pt")
    assert [r["update"] for r in rows] == [1, 2, 3, 4] and rows[:2] == whole[:2]
    assert rows[2]["launched"] > whole[-1]["launched"] and rows[2]["ratio error"] < 1e-3 and rows[2]["seconds"] > rows[1]["seconds"]
    assert any((end["net"][k] != v).any() for k, v in half["net"].items())
    assert launcher(cfg, 3)(5) == launcher(cfg)(5 + 3 * 44)


def test_returns_of_stopped_games(nets, pool):
    """出牌一方：停下来的局，优势的后续是下一家店的估价；商店一方：最后那次决策不进策略损失，前面的从它往回算。"""
    starts = [easier(pool.start("ante", np.random.default_rng(i), i)) for i in range(12)]
    crew = Crew(GOODS, GOAL, 2, lambda i: starts[i % 12]).flow(12)
    torch.manual_seed(0)
    plays, visits = Track(100), Track(100)
    ids, passed, _ = roll_on(*nets, crew, plays, visits, 0.01, 12)
    stopped = np.array([bool(crew.over.get(i, {}).get("stopped")) for i in ids.tolist()])
    crew.close()
    assert stopped.sum() >= 3
    last = tails(visits, len(ids))
    ends = np.where(stopped[:, None], last, (passed[:, None] > np.arange(GOAL)).astype(np.float32))
    batch = plays.batch(ends, 1.0, nets[0].far.worth, passed < 0)  # λ = 1：优势 = 最后的结果 − 当时的估价
    who = np.concatenate(plays.who)
    on = torch.from_numpy(stopped[who])
    want = (torch.from_numpy(ends[who]).to(DEVICE) - batch["value"]) @ nets[0].far.worth
    assert torch.allclose(batch["adv"][on], want[on], atol=1e-5) and (batch["free"][on] == 1).all()
    shop = visits.batch(ends, 1.0, nets[1].far.worth, (passed < 0) | stopped)
    row = np.concatenate(visits.who)
    for g in np.flatnonzero(stopped):
        mine = np.flatnonzero(row == g)
        assert shop["free"][mine[-1]] == 0 and shop["adv"][mine[-1]] == 0


def test_strong_starts(pool, monkeypatch):
    """照真的局面改出来的强牌开局：张数、钱不变，强牌有好几张一样的，等级只是换了地方。"""
    monkeypatch.setattr(training.pool, "Env", lambda root: Env(root, None, EASY))
    copies, moved = [], 0
    for i in range(40):
        start = pool.start("strong", np.random.default_rng(i), 1_000 + i)
        assert start[0] == 1_000 + i and start == pool.start("strong", np.random.default_rng(i), 1_000 + i)
        new = start[1]
        game = begin(start)  # 引擎收得下
        assert game.obs["ante"] == new["ante"] and len(new["consumables"]) <= game.obs["consumable_slots"] and game.obs["levels"] == new["levels"]
        best = max(set(c for c in new["deck"] if sum(x is not None for x in c[2:]) > 1), key=new["deck"].count)
        copies.append((new["ante"], new["deck"].count(best)))
        moved += new["levels"]["Straight"] == 1
    assert max(n for _, n in copies) >= 3 and moved > 15
    assert np.mean([n for a, n in copies if a >= 5]) > np.mean([n for a, n in copies if a <= 3])


def test_router_follows_the_highest_estimate(nets, pool):
    """合起来的策略：每个局面照估价最高的流派打；流派不碰的星球牌，它拿主意时也不碰；别的流派没有高出 lead 就照主力的来。"""
    from training.schools import SCHOOLS, Barred, Router
    from training.shopnet import KINDS

    torch.manual_seed(3)
    other = ShopNet(goal=GOAL).to(DEVICE)
    with torch.no_grad():
        other.far.worth.copy_(nets[1].far.worth)
        for p in other.parameters():
            p.add_((torch.randn(p.shape) * 0.05).to(p))
    seen, crew = [], Crew(GOODS, GOAL, 2).start([easier(pool.start("any", np.random.default_rng(i), i)) for i in range(40)])

    def buy(x, _):
        seen.append(x)
        return nets[1](x).logp.argmax(1)

    drive(*nets, crew, buy, lambda x, _: decide(x, nets[0]).greedy())
    crew.close()
    x = type(seen[0])(*(torch.cat(f) for f in zip(*seen)))
    barred = Barred(other, SCHOOLS["same"])
    plain, a, b = other(x), nets[1](x), barred(x)
    lead = (b.value - a.value).median().item()  # 没练过的两个网络，估价整体差一截，拿 lead 补平，两边才各有一半机会
    both, first = Router([nets[1], barred], lead)(x), a.value >= b.value - lead
    assert 0.3 < first.float().mean() < 0.7
    for one, two, got in zip((a.logp, a.value, a.view.chance), (b.logp, b.value, b.view.chance), (both.logp, both.value, both.view.chance)):
        on = first if one.dim() == 1 else first[:, None]
        assert torch.equal(got, torch.where(on, one, two))
    assert torch.equal(Router([nets[1], barred], lead=9.0)(x).logp, a.logp)
    # 土星、木星：买和拿的机会都是 0，除非包里只有它们
    planet = x.item[..., barred.cols].sum(-1) > 0
    take = planet & (x.item[..., [KINDS["buy_and_use"], KINDS["pick"]]].sum(-1) > 0) & x.valid
    rest = (x.valid & ~take).any(1)
    assert take[rest].any() and (b.logp[rest][take[rest]] < -1e8).all() and (plain.logp[rest][take[rest]] > -1e3).all()
    same = ~take.any(1)
    assert torch.equal(b.logp[same], plain.logp[same])


def test_blue_starts(pool, monkeypatch):
    """多出来的只有 1 到 4 张蓝封，和有时候的一张死神；别的照旧。"""
    monkeypatch.setattr(training.pool, "Env", lambda root: Env(root, None, EASY))
    kept, seen = [], set()
    monkeypatch.setitem(training.pool.MADE, "blue", lambda o, rng: kept.append(o) or training.pool.blue_start(o, rng))
    for i in range(40):
        start = pool.start("blue", np.random.default_rng(i), 1_000 + i)[1]
        o = kept[-1]
        old = sorted((c[:5] for zone in ("hand", "unseen", "discard") for c in o[zone] if c), key=str)
        count = lambda deck: sum(c[4] == "Blue" for c in deck)
        assert sorted((c[:4] for c in old), key=str) == sorted((c[:4] for c in start["deck"]), key=str)
        more = count(start["deck"]) - count(old)
        assert 1 <= more <= 4 and start["ante"] == o["ante"] < 6 and start["levels"] == dict(o["levels"])
        extra = len(start["consumables"]) - len(o["consumables"])
        assert extra in (0, 1) and len(start["consumables"]) <= max(o["consumable_slots"], len(o["consumables"]))
        seen.add((more, extra))
        env = Env(1_000 + i, start)
        assert env.observe()["ante"] == o["ante"] and env.observe()["next_blind"] == "Small"
    assert len(seen) >= 5


def test_one_boss_only(pool):
    """door@Boss 只练这一种，底注也在它会出现的里面；别的规矩和一起练的一样。"""
    assert training.pool.short("door@bl_eye") and training.pool.short("ante") and not training.pool.short("flush")
    for kind, boss in (("door", "bl_flint"), ("ante", "bl_eye"), ("door", "bl_final_vessel")):
        if boss in FINAL and 8 not in pool.rows[kind]:
            continue
        got = [pool.start(f"{kind}@{boss}", np.random.default_rng(i), 100 + i) for i in range(30)]
        assert {g[4] for g in got} == {boss}
        assert all(a == 8 if boss in FINAL else max(2, BOSS_ANTE[boss]) <= a <= 7 for *_, a in got)
    assert Config(drill="door@bl_eye:3,flush:2").drills == ["door@bl_eye"] * 3 + ["flush"] * 2


def test_held_is_what_it_carries_through_the_boss_door(nets):
    """结果里的 held：最近一次进 Boss 门时槽里有几张，和照着动作重走一遍数出来的一样。"""
    crew, roots = Crew(GOODS, GOAL, 2), range(7_400, 7_424)
    contest(*nets, crew, roots, [(r, None, EASY) for r in roots])
    done, logs, seen = crew.results(), crew.logs(), []
    crew.close()
    for i, r in enumerate(roots):
        env, held = Env(r, None, EASY), 0
        for action in logs[i]:
            if action == ("play_blind",) and (o := env.observe())["next_blind"] == "Boss":
                held = len(o["consumables"])
            env.step(action)
        assert done[i]["held"] == held, (r, done[i]["held"], held)
        seen.append(held)
    assert max(seen) > 0
