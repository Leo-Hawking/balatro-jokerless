"""单独估价的网络：存进去再取出来不走样，练它不动打牌的网络，整条训练能跑通；不给的东西确实选不到。"""

import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import training.joint  # noqa: E402
from balatro_rl import HANDS, Env  # noqa: E402

from training import splits  # noqa: E402
from training.critic import Critic, Shelf  # noqa: E402
from training.encoding import DEVICE  # noqa: E402
from training.joint import Config, Track, rollout  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.runner import Game, Stock  # noqa: E402
from training.shopnet import ShopNet, choices  # noqa: E402

RICH = {"dollars": 40, "levels": {h: 12 for h in HANDS}}


@pytest.fixture(scope="module")
def played():
    """没练过的网络抽样打的一批局：两个网络，两方的样本，每局打过第几底注。"""
    torch.manual_seed(0)
    play, shop = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    plays, visits = Track(500), Track(300)
    passed = rollout(play, shop, [Game(Env(r, RICH), None, goods=5) for r in splits.DIAGNOSTICS[:60]], plays, visits, 5, 0.01, 8)
    return play, shop, plays, visits, passed


def test_shelf_gives_back_what_it_took(played):
    """压缩着存，取出来和原来一样（商店的数字存成半精度）；放不下时留下最新的。"""
    *_, plays, visits, _ = played
    for side, track in (("play", plays), ("shop", visits)):
        x = track.states()
        y = torch.randint(0, 2, (track.n, 8), device=DEVICE).float()
        shelf = Shelf(side, track.n + 7)
        shelf.width = x.item.shape[-1] if side == "shop" else 0
        shelf.put(x, y)
        back, z = shelf.take(torch.arange(track.n, device=DEVICE))
        assert z.equal(y) and type(back) is type(x)
        for name, a, b in zip(x._fields, x, back):
            assert a.shape == b.shape and torch.allclose(a.float(), b.float(), rtol=2e-3, atol=1e-3), (side, name)
        small = Shelf(side, 50)
        small.width = shelf.width
        for part in torch.arange(track.n, device=DEVICE).split(37):
            small.put(type(x)(*(f[part] for f in x)), y[part])
        got = small.take(torch.arange(50, device=DEVICE))[0].cards
        assert small.n == 50 and sorted(map(tuple, got.tolist())) == sorted(map(tuple, x.cards[-50:].tolist()))


def test_critic_learns_apart(played):
    """一开始估得和打牌的网络一样；练了以后更准，打牌的网络一点没动。"""
    play, shop, plays, visits, passed = played
    outcome = (passed[:, None] > np.arange(8)).astype(np.float32)
    for name in ("64", "96", "former1x32"):
        critic = Critic(copy_of(play), copy_of(shop), name, room=5000, share=1000)
        for side, net, track in (("play", play, plays), ("shop", shop, visits)):
            before = {k: v.clone() for k, v in net.state_dict().items()}
            first = critic.value(side, track.states())
            assert torch.allclose(first, torch.cat([c for *_, c, _ in track.rows]), atol=2e-3)
            who = np.concatenate(track.who)
            critic.keep(side, track.states(), who, outcome, np.ones(len(outcome), bool))
            assert critic.shelves[side].n == min(5000, track.n)
            start = critic.learn(side, 3)
            for _ in range(8):
                end = critic.learn(side, 10, batch=256)
            assert end < start - 0.01
            assert all(before[k].equal(v) for k, v in net.state_dict().items())
        unknown = np.zeros(len(outcome), bool)
        n = critic.shelves["play"].n
        critic.keep("play", plays.states(), np.concatenate(plays.who), outcome, unknown)  # 没打完的局不留
        assert critic.shelves["play"].n == n


def copy_of(net):
    new = type(net)(goal=8).to(DEVICE)
    new.load_state_dict(net.state_dict())
    return new


def test_some_things_can_be_withheld():
    """--ban 里的东西不给买也不给拿；拆开的包里全是不给的，才照常给。"""
    rng, seen, banned = random.Random(0), 0, Stock(3, "c_saturn,c_mercury")
    assert banned == 3 and banned >= 3 and banned.ban == {"c_saturn", "c_mercury"} and Stock(4).ban == frozenset()
    name = lambda o, a: o["pack"][a[1]] if a[0] == "pick" else o["shop"][a[1]][0] if a[0] in ("buy_and_use", "buy_card") else None
    for r in range(200):
        env = Env(r, RICH)
        for _ in range(400):
            o, legal = env.observe(), env.legal_actions()
            if o["phase"] in ("won", "lost"):
                break
            if o["phase"] in ("shop", "planet_pack"):
                free, left = ([a for a in choices(o, env, g) if a] for g in (Stock(3), banned))
                bad = [a for a in free if name(o, a) in banned.ban]
                seen += len(bad)
                assert left == ([a for a in free if a not in bad] or free)
            env.step(rng.choice([a for a in legal if a[0] in ("play", "play_blind", "open_pack", "pick", "leave_shop", "skip_pack")] or legal))
    assert seen > 30


def test_training_with_critic(tmp_path, played, monkeypatch):
    """带优惠券、跳盲和单独估价的网络，整条训练能跑通；存下来的策略能接着用。"""
    play, shop, *_ = played
    start = {"net": play.state_dict(), "shop": shop.state_dict(), "config": {}}
    monkeypatch.setattr(training.joint, "snapshot", lambda name: start)
    monkeypatch.setattr(training.joint.splits, "DEV_PILOT", range(7_200, 7_216))
    monkeypatch.setattr(training.joint, "openings", lambda *how, real=training.joint.openings: [(RICH, 0.05) for _ in real(*how)])
    more = dict(tarot=1, standard=1, spectral=1, voucher=1, skip=1, critic="64", critic_steps=20, critic_room=3000)
    cfg = Config(start="x", goal=8, practice=0, games=16, gift=8, flow=24, crew=2, updates=3, check=2, warm=1, dev="pilot", minibatch=64, shop_minibatch=64, **more)
    training.joint.train(cfg, tmp_path)
    torch.use_deterministic_algorithms(False)
    rows = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and rows[0]["ratio error"] < 1e-3 and all(0 < r["judge"][k] < 6 for r in rows for k in ("play", "shop"))
    kept = torch.load(tmp_path / "critic_3.pt", map_location=DEVICE)
    assert set(kept) == {"play", "shop"} and (tmp_path / "policy_3.pt").exists()
