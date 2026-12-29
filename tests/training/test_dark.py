"""手里有暗牌时的网络输入：推断来自引擎（engine/tests/leak.rs 核对），这里查它怎么变成网络看到的数字。"""

import random

import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training.encoding import DARK, DEVICE, HIDDEN, N_DECK, N_GUESS, N_HAND, NUMS, PAD, T, encode, features, guesses, rows, sense, settled  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.tarot import decide, pack, search, worth  # noqa: E402

FLIPS = ["bl_house", "bl_wheel", "bl_fish", "bl_mark"]


@pytest.fixture(scope="module")
def dark():
    """随机打到有暗牌的局面。"""
    rng, out = random.Random(5), []
    for seed in range(400):
        env, deck = Env(seed, {"ante": rng.randint(1, 6), "consumables": rng.choice([[], ["c_strength"], ["c_empress", "c_death"]])}), None
        while env.observe()["next_blind"] != "Boss":
            env.step(("skip_blind",))
            while env.observe()["phase"].endswith("_pack"):
                env.step(("skip_pack",))
        if len(env.observe()["consumables"]) > 2 or any(k[2:] in ("pluto", "mercury", "uranus") for k, _ in env.observe()["consumables"]):
            continue
        env.set_boss(FLIPS[seed % 4])
        env.step(("play_blind",))
        for _ in range(5):
            o = env.observe()
            if o["phase"] != "hand" or len(o["hand"]) > N_HAND or deck:
                break
            if None in o["hand"]:
                out.append(o)
            pick = sum(1 << i for i in rng.sample(range(len(o["hand"])), min(3, len(o["hand"]))))
            env.step(("discard" if o["discards_left"] and rng.random() < 0.5 else "play", pick))
    return out


def opened(o, guess):
    """把猜的牌翻开以后的观察。"""
    left, guess = list(o["unseen"]), list(guess)
    for c in guess:
        left.remove(c)
    hand = [c if c else guess.pop(0) for c in o["hand"]]
    return {**o, "hand": hand, "unseen": left, "maybe": []}


def test_guess_rows(dark):
    raw = encode(dark)
    g, row, share = guesses(raw)
    total = torch.zeros(len(dark), device=DEVICE).index_add_(0, row, share)
    assert torch.allclose(total, torch.ones_like(total)) and (g.cards[:, :N_HAND] != HIDDEN).all()
    seen = {i: set() for i in range(len(dark))}
    for cards, n, i in zip(g.cards.tolist(), g.nums[:, NUMS.index("n_unseen")].tolist(), row.tolist()):
        seen[i].add((tuple(cards[:N_HAND]), tuple(sorted(cards[N_HAND : N_HAND + N_DECK]))))
        assert n == sum(c < PAD for c in cards[N_HAND : N_HAND + N_DECK])
    for i, o in enumerate(dark[:200]):
        want = encode([opened(o, v) for v in o["maybe"]]).cards.tolist()
        assert seen[i] == {(tuple(c[:N_HAND]), tuple(sorted(c[N_HAND : N_HAND + N_DECK]))) for c in want}
    assert 0.1 < sum(len(v) == 1 for v in seen.values()) / len(dark) < 0.9  # 有的局面能确定，有的不能


def test_inputs_are_averages(dark):
    """猜法只有一种时，和那张牌本来就看得见时一样；有几种时，等于各算一遍再平均。"""
    raw = encode(dark)
    x = sense(raw)
    assert x.hand[..., DARK].sum() == (raw.cards[:, :N_HAND] == HIDDEN).sum()
    checked = 0
    for i, o in enumerate(dark[:120]):
        y = features(encode([opened(o, v) for v in o["maybe"]]))
        # 选的牌里有几张暗牌（46）本来就不同；最可能的同花大约多少分（24）在几种花色一样好时，挑哪种看编号，而花色的编号是各种猜法共用的
        same = [k for k in range(y.cand.shape[-1]) if k not in (24, 46)]
        assert torch.allclose(x.cand[i][..., same].float(), y.cand.float().mean(0)[..., same], atol=4e-3)
        assert torch.allclose(x.score[i], y.score.mean(0), rtol=1e-4, atol=0.01) and (x.valid[i] == y.valid[0]).all()
        checked += len(set(map(tuple, o["maybe"]))) > 1
    assert checked > 30


def test_net_agrees_in_both_ways(dark):
    """采样时一次算完，训练时先展开再过网络，两边的概率相同；没有暗牌的局面不受影响。"""
    torch.manual_seed(0)
    net, light = PlayNet(goal=8).to(DEVICE).eval(), [{**o, "hand": [c for c in o["hand"] if c] or o["unseen"][:3], "maybe": []} for o in dark[:100]]
    with torch.no_grad():
        x = pack(encode(dark[:300] + light))
        a, b = decide(x, net), net(x.open())
        assert torch.allclose(a.joint().exp(), b.joint().exp(), atol=1e-3) and torch.allclose(a.value, b.value, atol=1e-3)
        alone = decide(pack(encode(light)), net)
        assert torch.allclose(alone.value, a.value[300:], atol=1e-5)
        # 挑目标时按居中的猜法翻开
        raw = encode(dark[:300])
        assert (settled(raw).cards[:, :N_HAND] != HIDDEN).all()
        assert torch.allclose(worth(net, raw)[:5], worth(net, encode([opened(o, o["maybe"][N_GUESS // 2]) for o in dark[:5]])), atol=1e-4)
        held = [i for i, o in enumerate(dark[:300]) if any(k == "c_strength" for k, _ in o["consumables"]) and o["hand"].count(None) < len(o["hand"])]
        some = rows(raw, torch.tensor(held, device=DEVICE))
        aim, _ = search(net, some, torch.full((len(held), 1), T["c_strength"], device=DEVICE))
        assert len(held) > 20 and (aim >= 0).any()
