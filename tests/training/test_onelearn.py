"""模仿和强化训练里的换算：老师的动作换成学生的写法，随便改一处的局面和引擎编码出来的一样，两方的样本连成一条线。"""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training import onelearn  # noqa: E402
from training.encoding import CODE, DEVICE, HOLD, KEYS, N_HOLD, N_SUB, NUMS, SLOT_F, TAROTS, rows, upload, width  # noqa: E402
from training.joint import credit  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.onelearn import NEW, ONE, as_teacher_sees, chain, translated, tweaked  # noqa: E402
from training.onenet import OneNet, digits, refreshed  # noqa: E402
from training.runner import Game  # noqa: E402
from training.tarot import decide, options, pack  # noqa: E402


def given(key):
    """这张牌这个挑战里有没有。"""
    try:
        return bool(Env(1, {"consumables": [key]}))
    except ValueError:
        return False


@pytest.fixture(scope="module")
def obs():
    """带着各种消耗牌的盲注局面，每局打几手，弃牌堆里也有牌。"""
    rng, out, some = np.random.default_rng(1), [], [k for k in KEYS if given(k)]
    for i in range(60):
        held = [some[k] for k in rng.choice(len(some), rng.integers(4), replace=i % 3 == 0)]  # 三局里有一局可能两张一样
        game = Game(Env(8_100 + i, {"vouchers": ["v_crystal_ball"], "consumables": held}, 0.5), None, goods=ONE)
        game.shop(("play_blind",))
        for _ in range(3):
            if game.obs and game.obs["phase"] == "hand":
                out.append(game.obs)
                game.play("ante8", int(rng.random() < 0.5 and game.obs["discards_left"] > 0), int(rng.integers(200)))
    return out


def test_teacher_moves_are_translated(obs):
    """老师的每种做法落在学生对应的动作上；有星球牌就马上用掉；新动作一共占 NEW，做不了的一点都不给。"""
    torch.manual_seed(0)
    old, net = PlayNet(goal=8).to(DEVICE), OneNet(d=16, hidden=16, z=16, head=16).to(DEVICE)
    raw = upload(*digits(obs))
    x = pack(raw)
    told = decide(as_teacher_sees(x), old).joint().exp().float()
    want, legal = translated(x, told.log()), decide(x, net).joint() > -50
    assert torch.allclose(want.sum(1), torch.ones(len(obs), device=DEVICE), atol=1e-4) and not (want[~legal] > 0).any()
    kinds, seen = options(raw).tolist(), defaultdict(int)
    for i, o in enumerate(obs):
        held = [k for k, _ in o["consumables"]]
        use, sell = want[i, 2 * N_SUB : 2 * N_SUB + N_HOLD].tolist(), want[i, 2 * N_SUB + N_HOLD : 2 * N_SUB + 2 * N_HOLD].tolist()
        planets = [j for j, k in enumerate(held) if k not in TAROTS]
        if not held:
            assert torch.allclose(want[i, : 2 * N_SUB], told[i, : 2 * N_SUB], atol=1e-5)
        elif planets:
            seen["planet"] += 1
            assert use[planets[0]] > 1 - NEW - 1e-4 and want[i, : 2 * N_SUB].sum() < 1e-6
        else:
            assert min(sell[: len(held)]) > 0 and torch.allclose(want[i, : 2 * N_SUB], told[i, : 2 * N_SUB] * (1 - NEW), atol=1e-4)
            for k in range(2):
                if kinds[i][k] >= 0:
                    seen["aimed"] += 1
                    assert abs(use[held.index(TAROTS[kinds[i][k]])] - told[i, 2 * N_SUB + k].item() * (1 - NEW)) < NEW
    assert seen["planet"] > 10 and seen["aimed"] > 10


def test_tweaked_positions_look_right(obs):
    """随便加一张牌的局面，和引擎里真的多一张牌时编码出来的一样；随便用一张塔罗牌的，槽位里那张也没了。"""
    raw = upload(*digits([o for o in obs if len(o["hand"]) == 8]))
    some, dice, name = [o for o in obs if len(o["hand"]) == 8], torch.Generator(DEVICE).manual_seed(0), {v: k for k, v in CODE.items()}
    new, ok = tweaked(raw, dice)
    grown = (new.nums[:, NUMS.index("n_deck")] > raw.nums[:, NUMS.index("n_deck")]).nonzero()[:, 0].tolist()
    assert len(grown) > 10 and ok[grown].all()
    for i in grown:
        card = name[(new.cards[i] != raw.cards[i]).nonzero()[0, 0].item() and new.cards[i][new.cards[i] != raw.cards[i]].item()]
        real = upload(*digits([{**some[i], "unseen": [*some[i]["unseen"], card], "deck_count": some[i]["deck_count"] + 1}]))
        mine = rows(new, torch.tensor([i], device=DEVICE))
        assert all(torch.allclose(a.float(), b.float(), atol=1e-5) for a, b in zip(refreshed(real), refreshed(mine))) and torch.equal(real.cards.sort(1).values, mine.cards.sort(1).values)
        assert torch.allclose(real.nums[:, : HOLD.start], mine.nums[:, : HOLD.start], atol=1e-5)
    slots = lambda r: r.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F))[..., 0] > 0
    fewer = (slots(raw).sum(1) - slots(new).sum(1)).tolist()
    assert set(fewer) == {0, 1} and all(f == 0 for i, f in enumerate(fewer) if i in grown) and width(new.cards) == 8


def test_chain_is_one_line():
    """两方的样本按先后排成一条线：和每局单独排好、逐步倒着算的结果一样；没打完的局最后一个决定不进策略损失。"""
    rng, n, clock = np.random.default_rng(0), 12, iter(range(1000))
    tracks = {k: SimpleNamespace(who=[], when=[], rows=[], states=lambda: "x") for k in ("play", "shop")}
    lines, left = [[] for _ in range(n)], rng.integers(3, 15, n)
    while (live := np.flatnonzero(left > 0)).size:
        side = rng.random(len(live)) < 0.5
        for k, on in (("shop", side), ("play", ~side)):
            if on.any():
                t, who = tracks[k], live[on]
                value = torch.from_numpy(rng.random((len(who), 8)).astype(np.float32)).to(DEVICE)
                spot = sum(len(w) for w in t.who)
                t.who.append(who), t.when.append(next(clock))
                t.rows.append((torch.zeros(len(who)).to(DEVICE), torch.zeros(len(who)).to(DEVICE), value, torch.ones(len(who)).to(DEVICE)))
                for j, g in enumerate(who):
                    lines[g].append((k, spot + j, value[j].cpu().numpy()))
        left[live] -= 1
    outcome, waiting, worth = (rng.random((n, 8)) < 0.5).astype(np.float32), rng.random(n) < 0.4, torch.full((8,), 0.125, device=DEVICE)
    out = chain(tracks["play"], tracks["shop"], outcome, 0.95, worth, waiting)
    for g, line in enumerate(lines):
        after, acc = (line[-1][2] if waiting[g] else outcome[g]), 0.0
        for step, (side, row, value) in enumerate(reversed(line)):
            acc = after - value + 0.95 * acc
            after = value
            assert abs(out[side]["adv"][row].item() - acc.mean()) < 1e-5
            assert np.allclose(out[side]["ret"][row].cpu().numpy(), acc + value, atol=1e-5)
            assert out[side]["free"][row].item() == float(not (waiting[g] and step == 0))
    apart = credit(tracks["play"].who, torch.cat([r[2] for r in tracks["play"].rows]).cpu().numpy(), outcome, 0.95, waiting) @ worth.cpu().numpy()
    assert np.abs(apart - out["play"]["adv"].cpu().numpy()).max() > 0.05, "分开算应该不一样，不然这条测试没有意义"
    assert onelearn.CAP["play"] < onelearn.CAP["shop"]
