"""Transformer 版的网络：接在旧网络上时行为不变，牌的先后不影响结果，分得清只在“哪张牌”上有差别的牌组，存档能原样读回来。"""

import random

import pytest

torch = pytest.importorskip("torch")

from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env  # noqa: E402

from training import joint, splits  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.decks import random_start  # noqa: E402
from training.encoding import DEVICE, N_DECK, N_HAND, PAD, encode, features  # noqa: E402
from training.former import PlayFormer, ShopFormer  # noqa: E402
from training.models import PlayNet, revive  # noqa: E402
from training.runner import Game, play_all  # noqa: E402
from training.shopnet import ShopNet, choices, visit  # noqa: E402
from training.tarot import look  # noqa: E402


def deck(rng):
    one = lambda xs, p: rng.choice(xs) if rng.random() < p else None
    return [(s, r, one(ENHANCEMENTS, 0.2), one(EDITIONS, 0.1), one(SEALS, 0.2)) for s in SUITS for r in range(2, 15)]


@pytest.fixture(scope="module")
def states():
    """改过的牌组打出来的出牌局面和商店局面。"""
    rng, hands, shops = random.Random(5), [], []

    def shop(obs, envs):
        shops.extend((e.clone(), o) for o, e in zip(obs, envs))
        return [rng.choice([a for a in choices(o, e, 2) if a and (a[0] != "use" or a[2] is not None)] or [("leave_shop",)]) for o, e in zip(obs, envs)]

    games = [Game(Env(r, {"deck": deck(rng), "dollars": 40, "consumables": ["c_justice"]}), None) for r in splits.DIAGNOSTICS[:60]]
    for _, before, *_ in play_all(games, chase, "ante2", shop):
        hands.append(before)
    rng.shuffle(hands), rng.shuffle(shops)
    return hands[:200], [v for v in shops if v[1]["phase"] != "tarot_pack"][:200]


def nets(cls, former, seed=0, **more):
    torch.manual_seed(seed)
    base = cls(goal=8).to(DEVICE)
    for last in (base.far.net[-1], base.sub if cls is PlayNet else base.score[-1]):
        torch.nn.init.normal_(last.weight, std=0.3)  # 让旧网络有明显的偏好
    for net in (base, net := former(d=32, layers=2, base=base, **more).to(DEVICE)):
        net.far.worth.fill_(1 / 8)
    return base, net


def inputs(states):
    hands, shops = states
    return look(encode(hands)), visit(PlayNet(goal=8).to(DEVICE), [o for _, o in shops], [e for e, _ in shops], 2)[1]  # 标准包里的牌要靠出牌网络估价


@pytest.mark.parametrize("full", [False, True])
def test_starts_as_the_old_network(states, full):
    """接在旧网络上：刚开始选动作的概率、估的价值都和旧网络一样，新加的部分收得到训练信号。"""
    for (cls, former), x in zip(((PlayNet, PlayFormer), (ShopNet, ShopFormer)), inputs(states)):
        base, net = nets(cls, former, full=full)
        a, b = base(x), net(x)
        assert torch.allclose(a.joint().exp(), b.joint().exp(), atol=1e-5) and torch.allclose(a.value, b.value, atol=1e-5)
        assert torch.allclose(b.joint().exp().sum(1), torch.ones(len(a.value), device=DEVICE), atol=1e-4)
        (b.view.logit.sum() + b.joint().amax(1).sum()).backward()
        assert all(net.get_submodule(name).weight.grad.abs().sum() > 0 for name in net.LAST if name != "use.2")


def test_order_of_cards_does_not_matter(states):
    x, y = inputs(states)
    mix = torch.randperm(N_DECK, device=DEVICE)
    _, play = nets(PlayNet, PlayFormer)
    _, shop = nets(ShopNet, ShopFormer)
    for net in (play, shop):
        for name in net.LAST:
            torch.nn.init.normal_(net.get_submodule(name).weight, std=0.1)
    # 没见过的和弃掉的各自打乱（先换位置，再把空位挪到最后）
    hand, *piles = x.cards.split([N_HAND, N_DECK, N_DECK], 1)
    tidy = lambda c: c.gather(1, (c == PAD).long().argsort(dim=1, stable=True))
    shuffled = x._replace(cards=torch.cat([hand, *(tidy(p[:, mix]) for p in piles)], 1))
    near = 1e-4 if DEVICE.type == "cpu" else 1e-2  # 显卡上用半精度，相加的顺序变了，舍入会差一点
    assert (shuffled.cards != x.cards).any() and torch.allclose(play(x).joint().exp(), play(shuffled).joint().exp(), atol=near)
    assert torch.allclose(shop(y).logp.exp(), shop(y._replace(cards=y.cards[:, mix])).logp.exp(), atol=near)


def test_tells_apart_what_sums_hide():
    """两副牌的花色、点数、强化、蜡封张数全都一样，只是玻璃和红封在不在同一张牌上（training-plan 01a 的反例）。
    商店的旧网络只看各项的张数，分不出来；Transformer 分得出来。"""
    def shop(together):
        cards = [(s, r, None, None, None) for s in SUITS for r in range(2, 15)]
        cards[11], cards[24] = (SUITS[0], 13, "m_glass", None, "Red" if together else None), (SUITS[1], 13, None, None, None if together else "Red")
        game = Game(Env(3, {"deck": cards, "levels": {"High Card": 60, "Pair": 60}}), None)
        while game.obs["phase"] == "hand":
            game.play("ante8", 0, features(encode([game.obs])).score.argmax(1).item())
        return visit(None, [game.obs], [game.env], 2)[1]

    a, b = shop(True), shop(False)
    assert a.glob.equal(b.glob) and a.item.equal(b.item) and not a.cards.sort(1).values.equal(b.cards.sort(1).values)
    torch.manual_seed(1)
    old, new = ShopNet(goal=8).to(DEVICE), ShopFormer(d=32, layers=1).to(DEVICE)
    torch.nn.init.normal_(new.far.net[-1].weight)
    assert old(a).view.logit.equal(old(b).view.logit) and (new(a).view.logit - new(b).view.logit).abs().max() > 1e-5


@pytest.mark.parametrize("with_base", [False, True])
def test_checkpoints_come_back(states, with_base):
    for (cls, former), x in zip(((PlayNet, PlayFormer), (ShopNet, ShopFormer)), inputs(states)):
        _, net = nets(cls, former)
        if not with_base:
            net = former(d=32, layers=2, full=True).to(DEVICE)
        for name in net.LAST:
            torch.nn.init.normal_(net.get_submodule(name).weight, std=0.1)
        again = revive(cls, net.state_dict())
        assert type(again) is former and net(x).joint().equal(again(x).joint()) and net(x).value.equal(again(x).value)


def test_training_with_former(states, tmp_path, monkeypatch):
    """接上 Transformer 练三次更新。第一次只校准估价：选动作的概率一点不变，估价已经变了；之后两部分都在动。从存档接着练也行。"""
    start = {"net": PlayNet().state_dict(), "shop": ShopNet().state_dict(), "config": {}}
    monkeypatch.setattr(joint, "DATA", tmp_path)
    monkeypatch.setattr(joint, "snapshot", lambda name: start)
    monkeypatch.setattr(splits, "DEV_PILOT", splits.DIAGNOSTICS[:8])
    rich = {"levels": {h: 40 for h in HANDS}, "dollars": 20}  # 没练过的策略也能走到商店
    monkeypatch.setattr(joint, "random_start", lambda rng, _: {**random_start(rng), **rich})
    common = dict(start="T-x-s1-main", check=1, games=4, gift=6, practice=0, minibatch=64, shop_minibatch=64, tarot=1, standard=1, goal=8, curve="line2", dev="pilot")
    cfg = joint.Config(seed=5, updates=3, warm=1, former=1, token=32, **common)
    out = tmp_path / cfg.name
    out.mkdir()
    joint.train(cfg, out)
    saved = [torch.load(out / f"policy_{u}.pt", map_location=DEVICE) for u in range(4)]
    for cls, key, x in zip((PlayNet, ShopNet), ("net", "shop"), inputs(states)):
        first, warm, _, last = (revive(cls, d[key]) for d in saved)
        assert torch.allclose(first(x).joint().exp(), warm(x).joint().exp(), atol=1e-6) and (first(x).value - warm(x).value).abs().max() > 1e-4
        assert (warm(x).joint().exp() - last(x).joint().exp()).abs().max() > 1e-4
        moved = {name.startswith("base.") for (name, a), b in zip(warm.named_parameters(), last.parameters()) if (a != b).any()}
        assert moved == {True, False}
    start.update(saved[3])
    again = joint.Config(seed=6, updates=1, **common)
    out = tmp_path / again.name
    out.mkdir()
    joint.train(again, out)
    torch.use_deterministic_algorithms(False)
    assert hasattr(revive(PlayNet, torch.load(out / "policy_1.pt", map_location=DEVICE)["net"]), "core")
