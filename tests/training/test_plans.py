"""打法条件和改造奖励：旧策略装进来不变样，改造到几成算得对，奖励只给指定了改造打法的局，整条训练能跑通。"""

import json
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import training.joint  # noqa: E402
from balatro_rl import HANDS, SUITS, Env  # noqa: E402

from training.studies import headstart  # noqa: E402
from training import splits  # noqa: E402
from training.crew import Crew, contest  # noqa: E402
from training.decks import PLAIN  # noqa: E402
from training.encoding import DEVICE, PLAN, encode, features, progress  # noqa: E402
from training.former import FORMER  # noqa: E402
from training.joint import Config, Track, launcher, openings, planned, rollout  # noqa: E402
from training.models import PLAN_COLS, Foresight, PlayNet, adopt, revive  # noqa: E402
from training.plans import PLANS, built, halfway, strength, whole  # noqa: E402
from training.ppo import plainly  # noqa: E402
from training.shopnet import GHOST_GLOB_F, GHOST_ITEM_F, ShopNet, encode_visits, visit  # noqa: E402
from training.shopnet import PLAN_COLS as SHOP_PLAN_COLS  # noqa: E402
from training.tarot import pack, worth  # noqa: E402

RICH = {"dollars": 40, "levels": {h: 12 for h in HANDS}}


def test_how_far_a_deck_is_built():
    """标准牌组是 0 成；改得越多越高，改到头是 1；照常打的永远是 0。"""
    red = lambda n: [("Hearts", *c[1:]) if c[0] != "Hearts" and i % 39 < n else c for i, c in enumerate(sorted(PLAIN, key=lambda c: c[0] == "Hearts"))]
    assert [built(PLAIN, k) for k in range(4)] == [0, 0, 0, 0]
    assert built(red(13), 1) == pytest.approx((26 / 52 - 0.25) / 0.5) and built(red(39), 1) == 1 and built(red(13), 0) == 0
    nines = [(s, 9, *c[2:]) if i % 13 < 1 else c for i, c in enumerate(PLAIN) for s in [c[0]]]
    assert built(nines, 2) == pytest.approx((8 / 52 - 1 / 13) / 0.25) and built(PLAIN[:42], 3) == 0.5 and built(PLAIN[:20], 3) == 1
    wild = [(*c[:2], "m_wild", *c[3:]) if c[0] == "Clubs" else c for c in PLAIN]
    assert built(wild, 1) == pytest.approx(0.5)  # 万能牌算哪种花色都行
    rng = np.random.default_rng(0)
    for k, name in enumerate(PLANS):
        got = [halfway(rng, k) for _ in range(200)]
        if name == "free":
            assert got == [None] * 200
            continue
        far = [built(g["deck"], k) for g in got]
        assert min(far) < 0.15 and max(far) > 0.6 and all(len(g["deck"]) == 52 for g in got if name != "thin")
    assert [strength(u, 100) for u in (1, 45, 70, 100)] == [1, 1, 0, 0] and 0.4 < strength(57, 100) < 0.6


def test_networks_see_how_far_it_is_built():
    """两个网络的输入里，指定的那种打法写 1 + 现在改到几成，和逐张数出来的一样，不管打到哪一步、手里有没有暗牌。"""
    rng, hands, shops = np.random.default_rng(1), [], []
    for r in range(40):
        plan = r % 4
        env = Env(r, {**RICH, **(halfway(rng, plan) or {}), "consumables": ["c_star", "c_hanged_man"]}, 0.2)
        for _ in range(60):
            o = {**env.observe(), "plan": plan}
            if len(o["hand"]) > 12 or not (legal := env.legal_actions()):  # 乱打时巨蟒能让手牌超过 12 张，训练里不会
                break
            (hands if o["phase"] == "hand" else shops).append(o)
            env.step(legal[rng.integers(len(legal))])
    want = lambda some: torch.tensor([(1 + built(whole(o), o["plan"])) * (o["plan"] > 0) for o in some], device=DEVICE)
    assert len(hands) > 300 and len(shops) > 300 and any(not c for o in hands for c in o["hand"])
    x, v = features(encode(hands)).glob[:, PLAN_COLS], encode_visits(shops, [[None] * 20 for _ in shops])
    for got, some in ((x, hands), (v.glob[:, SHOP_PLAN_COLS], shops)):
        assert torch.allclose(got.sum(1), want(some), atol=1e-5) and ((got > 0).sum(1) == torch.tensor([o["plan"] > 0 for o in some], device=DEVICE)).all()
    assert torch.allclose(progress(v.cards, torch.tensor([o["plan"] for o in shops], device=DEVICE)), (want(shops) - 1).clamp(min=0), atol=1e-5)


def test_the_value_head_starts_from_there():
    """没练过时，估的“最后改到几成”就是现在的几成多一点；改得越多越高；照常打的局是 0，也不学这一列。"""
    far = Foresight(4, 8, 8, True)
    far.bonus.fill_(1.0)
    now = torch.tensor([0, 0, 0.3, 1.0])
    value, view = far(torch.randn(1, 4).expand(4, -1), torch.eye(8)[[0] * 4], torch.eye(3)[[0, 1, 2, 0]] * (1 + now)[:, None] * torch.tensor([0, 1, 1, 1])[:, None])
    some = torch.sigmoid(torch.tensor(-2.5))
    assert torch.allclose(view.chance[:, 8], torch.tensor([0, some, 0.3 + 0.7 * some, 0.99 + 0.01 * some]), atol=1e-5)
    assert view.ahead[:, 8].tolist() == [0, 1, 1, 1] and view.logit.isfinite().all() and torch.allclose(value - value[0], view.chance[:, 8], atol=1e-5)
    view.logit.sum().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in far.parameters())


@pytest.fixture(scope="module")
def old():
    """加打法条件以前的一对策略。"""
    torch.manual_seed(0)
    pair = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    with torch.no_grad():
        for net in pair:
            net.far.worth.copy_(torch.arange(1, 9, device=DEVICE) / 36)
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.03)
            net.trunk[0].weight[:, -3 :] = 0
    return pair


def test_old_policies_do_not_change(old):
    """旧策略装进带条件的网络，或者再接上 Transformer：不管指定哪种打法，选动作的机会都和原来一样；指定的打法写进了输入。"""
    states = [{**Env(r, RICH).observe(), "plan": r % 4} for r in range(40)]
    envs = [Env(r, RICH) for r in range(40)]
    for e in envs:
        e.step(("play_blind",))
    hands = [{**e.observe(), "plan": i % 4} for i, e in enumerate(envs)]
    raw = encode(hands)
    assert raw.nums[:, PLAN].tolist() == [i % 4 for i in range(40)]
    plain = encode([{k: v for k, v in o.items() if k != "plan"} for o in hands])
    _, shop_x = visit(None, states, [Env(r, RICH) for r in range(40)], 5)
    with torch.no_grad():
        for cls, net, x, base in ((PlayNet, old[0], pack(raw), pack(plain)), (ShopNet, old[1], shop_x, shop_x)):
            state = {k: v for k, v in net.state_dict().items()}
            if cls is PlayNet:
                state["trunk.0.weight"] = state["trunk.0.weight"][:, :-3]
            else:
                state = {k: v for k, v in state.items() if not k.startswith(("novel.", "begin", "card."))}
                state["item.0.weight"], state["trunk.0.weight"] = state["item.0.weight"][:, :GHOST_ITEM_F], state["trunk.0.weight"][:, : GHOST_GLOB_F + 8 * net.d]
            new = adopt(cls(64, 8, 0, True).to(DEVICE), state)
            tall = FORMER[cls](32, 8, 1, base=new, plans=True).to(DEVICE)
            tall.far.worth.copy_(new.far.worth)  # 各底注给多少分由训练开头设定，见 joint.train
            first = plainly(base, adopt(cls(64, 8).to(DEVICE), state))
            for other in (new, tall, revive(cls, new.state_dict()), revive(cls, tall.state_dict())):
                got = plainly(x, other)
                assert torch.allclose(got.joint().exp(), first.joint().exp(), atol=1e-5) and got.view.chance.shape == (40, 9)
                assert torch.allclose(got.view.chance[:, :8], first.view.chance, atol=1e-5) and torch.allclose(got.value, first.value, atol=1e-5)
            x_glob = x.open().glob[:, PLAN_COLS] if cls is PlayNet else x.glob[:, SHOP_PLAN_COLS]
            assert x_glob.argmax(1).tolist() == [max(i % 4 - 1, 0) for i in range(40)] and x_glob.sum(1).tolist() == [float(i % 4 > 0) for i in range(40)]
            # 给了改造奖励以后，只有指定了改造打法的局面估价变高，高出“估计改到几成 × 奖励”
            new.far.bonus.fill_(0.4)
            more = plainly(x, new)
            assert torch.allclose(more.value - first.value, 0.4 * (torch.arange(40, device=DEVICE) % 4 > 0) * more.view.chance[:, 8], atol=1e-5)
    assert planned(pack(raw)).tolist() == planned(shop_x).tolist() == [float(i % 4 > 0) for i in range(40)]
    assert torch.allclose(worth(old[0], raw), worth(old[0], plain), atol=1e-6)


def test_bonus_goes_to_the_right_games():
    """每局结束时记的“改到几成”和从头重放得到的一样；优势等于各底注的分加上改造奖励，照常打的局没有奖励。"""
    torch.manual_seed(1)
    play, shop = PlayNet(goal=8, plans=True).to(DEVICE), ShopNet(goal=8, plans=True).to(DEVICE)
    rng = np.random.default_rng(3)
    starts = [(r, {**RICH, **(halfway(rng, i % 4) or {}), "consumables": ["c_sun", "c_death"]}, 1.0, i % 4) for i, r in enumerate(splits.DIAGNOSTICS[:60])]
    plays, visits, crew = Track(500), Track(300), Crew(5, 8, 3)
    passed = rollout(play, shop, crew.start(starts), plays, visits, 5, 0.01, 8)
    logs, made, seen = crew.logs(), crew.built, Counter()
    crew.close()
    for i, (r, start, _, k) in enumerate(starts):
        env = Env(r, start)
        for a in logs[i]:
            o = env.observe()
            env.step(a)
        assert made[i] == pytest.approx(built(whole(o), k))  # 最后一手之前的牌组
        seen[k] += made[i] > built(start.get("deck", PLAIN), k)
    assert min(seen[k] for k in (1, 2)) > 0 and seen[0] == 0 and (made[::4] == 0).all()
    ends = np.concatenate([(passed[:, None] > np.arange(8)).astype(np.float32), made[:, None].astype(np.float32)], 1)
    each = torch.arange(1, 9, device=DEVICE) / 36
    for track in (plays, visits):
        none, some = track.batch(ends, 0.9, each), track.batch(ends, 0.9, each, bonus=0.4)
        on = planned(some["x"])
        assert none["ret"].shape[1] == 9 and none["ret"].equal(some["ret"]) and 0 < on.mean() < 1
        gap = some["adv"] - none["adv"]
        assert torch.allclose(gap, 0.4 * on * (some["ret"] - some["value"])[:, 8], atol=1e-5) and (gap[on == 0] == 0).all() and gap.abs().max() > 1e-3


def test_openings_follow_the_plan():
    """各种打法的局数按比例；送牌组的局，指定了改造打法的从改到半路开始；第几局怎么开始是固定的。"""
    cfg = Config(goal=8, games=400, gift=200, recipe=3, plans="4,2,2,2", seed=5)
    some = [x for u in range(1, 6) for x in openings(cfg, 1.0, u)]
    share = Counter(k for *_, k in some)
    assert len(some) == 3000 and all(abs(share[k] / 3000 - w) < 0.04 for k, w in enumerate((0.4, 0.2, 0.2, 0.2)))
    for i, (start, scale, k) in enumerate(some):
        assert scale == 1.0 and (start is None) == (i % 600 < 400) and (start is None or k == 0 or built(start["deck"], k) > 0)
    start = launcher(cfg)
    assert [start(i)[1:] for i in (0, 599, 600, 2999)] == [some[i] for i in (0, 599, 600, 2999)]
    assert {x[2] for x in openings(Config(goal=8, games=10, gift=5), 1.0, 1)} == {0}  # 不指定时和以前一样


@pytest.mark.parametrize("former", [0, 1])
def test_training_with_plans(tmp_path, monkeypatch, former):
    """整条训练跑三次更新：奖励按时撤掉，每种打法各记各的成绩，存下来的策略能接着用。"""
    monkeypatch.setattr(training.joint, "DATA", tmp_path)
    monkeypatch.setattr(training.joint, "snapshot", lambda name: {"net": PlayNet(goal=8).state_dict(), "shop": ShopNet(goal=8).state_dict(), "config": {}})
    monkeypatch.setattr(splits, "DEV_PILOT", splits.DIAGNOSTICS[:12])
    cfg = Config(start="J-x-s1", goal=8, curve="line2", tarot=1, standard=1, spectral=1, voucher=1, skip=1, practice=0, games=24, gift=8, recipe=3, flow=32, crew=2,
                 updates=3, check=3, dev="pilot", lam=0.9, plans="4,2,2,2", bonus=0.4, former=former, token=32, minibatch=256, shop_minibatch=256)  # fmt: skip
    out = tmp_path / cfg.name
    out.mkdir()
    training.joint.train(cfg, out)
    training.joint.record(cfg, out)
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["bonus"] for r in rows] == [0.4, pytest.approx(0.4 * (0.7 - 2 / 3) / 0.25, abs=1e-4), 0.0] and all("free" in r["plans"] for r in rows)
    tested = [json.loads(x) for x in (out / "plans.jsonl").read_text().splitlines()]
    assert [x["plan"] for x in tested] == ["suit", "rank", "thin"] and (out / "roots_3_suit.npz").exists()
    end = torch.load(out / "policy_3.pt", map_location=DEVICE)
    play, shop = revive(PlayNet, end["net"]).eval(), revive(ShopNet, end["shop"]).eval()
    assert play.far.bonus == pytest.approx(0.4) and play.far.hope is not None  # 撤掉的只是得分，往后看一步时仍看得到改了多少
    crew = Crew(5, 8, 2)
    a, b = (contest(play, shop, crew, range(12), [(r, None, 1.0, k) for r in range(12)]) for k in (1, 1))
    crew.close()
    assert all((np.asarray(a[k]) == np.asarray(b[k])).all() for k in a) and SUITS


def test_headstart_gives_the_share_it_says():
    """开局送的牌组：说改到几成就是几成，只动该动的那一样。"""
    for way in headstart.ROOM:
        for share in headstart.SHARES:
            for r in range(20):
                deck = headstart.given(np.random.default_rng(r), way, share)
                assert abs(built(deck, way) - share) < 0.03
                assert len(deck) == (52 - round(20 * share) if way == 3 else 52)
                assert all(not any(c[2:]) for c in deck)
                if way == 1:
                    assert Counter(c[1] for c in deck) == Counter(c[1] for c in PLAIN)
                if way == 2:
                    assert Counter(c[0] for c in deck) == Counter(c[0] for c in PLAIN)
