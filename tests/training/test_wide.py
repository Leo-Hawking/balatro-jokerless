"""手牌超过 8 张（巨蟒、画笔、调色板、杂耍标签）：选法、得分、塔罗牌的用法和引擎一致；和普通局面混在一批里，各算各的，互不影响。"""

import random
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import HANDS, SUITS, Env  # noqa: E402

import training.crew  # noqa: E402
import training.ppo  # noqa: E402
import training.tarot  # noqa: E402
from training import splits  # noqa: E402
from training.crew import Crew  # noqa: E402
from training.encoding import DEVICE, GRID, N_HAND, N_SUB, NUMS, PICKS, WIDE, T, by_width, encode, features, preview, rows, rules, width  # noqa: E402
from training.joint import Config, Track, rollout  # noqa: E402
from training.models import USUAL, PlayNet, what  # noqa: E402
from training.ppo import pick, ratio_error, think, update  # noqa: E402
from training.runner import Game, doors, roomy  # noqa: E402
from training.shopnet import ShopNet, choices  # noqa: E402
from training.tarot import AIMED, AIMS, N_AIMS, aim_packs, allowed, apply, decide, options, pack, search  # noqa: E402

MARKED = [(s, r, m, e, None) for i, s in enumerate(SUITS) for r in range(2, 15) for m in [("m_steel", "m_glass", None, None)[(r + i) % 4]] for e in [("foil", "polychrome", None)[r % 3]]]
KINDS = {  # 每种来历的手牌：开局送什么，手牌上限
    "画笔": ({"vouchers": ["v_paint_brush"]}, 9),
    "调色板": ({"vouchers": ["v_paint_brush", "v_palette"]}, 10),
    "巨蟒": ({}, 8),
    "调色板打巨蟒": ({"vouchers": ["v_paint_brush", "v_palette"]}, 10),
    "普通": ({}, 8),
}


@pytest.fixture(scope="module")
def states():
    """各种来历的手牌，乱打乱弃，每一步都留下：(环境副本, 观察, 来历)。槽位里有两张要选目标的塔罗牌。"""
    rng, out = random.Random(3), []
    for i in range(110):
        name = list(KINDS)[i % len(KINDS)]
        start, limit = KINDS[name]
        env = Env(i, {**start, "levels": {h: 3 for h in HANDS}, "consumables": rng.sample(AIMED, 2), **({"deck": MARKED} if i % 3 else {})}, 30.0)
        if "巨蟒" in name:
            env.set_boss("bl_serpent")
            while env.observe()["next_blind"] != "Boss" or env.observe()["phase"] != "hand":  # 用大牌型快快打到 Boss
                o = env.observe()
                if o["phase"] == "blind_select" and o["next_blind"] != "Boss":
                    env.step(("skip_blind",))
                elif o["phase"].endswith("_pack"):
                    env.step(("skip_pack",))
                else:
                    env.step(("play_blind",))
        else:
            env.step(("play_blind",))
        if len(env.observe()["hand"]) != limit or "巨蟒" in name and env.observe()["blinds"][2] != "bl_serpent":
            continue  # 跳过盲注拿到的标签多给了手牌，或者把 Boss 换掉了
        for _ in range(7):
            o = env.observe()
            if o["phase"] != "hand" or len(o["hand"]) > WIDE or any(k not in T for k, _ in o["consumables"]):
                break
            out.append((env.clone(), o, name))
            size = len(o["hand"])
            many = min(3, rng.choice((1, 1, 2)) if size + 2 <= WIDE else 3) if "巨蟒" in name else rng.randint(1, 3 if size > 9 else 5)  # 巨蟒：选得少，手牌才会越来越多
            some = sum(1 << j for j in rng.sample(range(size), many))
            env.step(("discard" if o["discards_left"] and rng.random() < 0.5 else "play", some))
    sizes = Counter(len(o["hand"]) for _, o, _ in out)
    assert all(sizes[n] >= 10 for n in range(8, WIDE + 1)), sizes
    return out


def test_choices_and_scores_equal_the_engine(states):
    """能选的正好是引擎允许的（巨蟒只少会超过 WIDE 张的）；预告的牌型和得分与引擎一致。"""
    rng, checked = random.Random(1), Counter()
    for env, o, name in states:
        raw = encode([o])
        assert width(raw.cards) == (N_HAND if len(o["hand"]) <= N_HAND else WIDE)
        ((_, raw),) = by_width(raw)
        x, seen = features(raw), preview(raw.cards[:, : width(raw.cards)], raw.nums[:, NUMS.index("n_hand")], rules(raw))
        mine = {PICKS[i] for i in x.valid[0].nonzero()[:, 0].tolist()}
        fits = lambda m: "巨蟒" not in name or len(o["hand"]) - m.bit_count() + 3 <= WIDE
        assert mine == {a[1] for a in env.legal_actions() if a[0] == "play" and fits(a[1])}
        for i in rng.sample(x.valid[0].nonzero()[:, 0].tolist(), 12):
            real = next(e for e in env.clone().step(("play", PICKS[i]))[2] if e[0] == "hand_scored")
            assert HANDS[seen.kind[0, i]] == real[1] and abs(seen.mean[0, i].item() - real[4]) <= max(1, real[4] * 2e-6), (name, o["hand"], PICKS[i], real)
            checked[len(o["hand"])] += 1
    assert min(checked.values()) >= 100


def test_what_is_kept_and_drawn(states):
    """留下的牌里现成的最好一手，等于把留下的牌挨个组合都算一遍；补几张牌也和引擎一样。"""
    rng = random.Random(4)
    for env, o, name in rng.sample([s for s in states if len(s[1]["hand"]) > N_HAND], 25):
        ((_, raw),) = by_width(encode([o]))
        x = features(raw)
        i = rng.choice(x.valid[0].nonzero()[:, 0].tolist())
        left = [j for j in range(len(o["hand"])) if not PICKS[i] >> j & 1]
        best = max((x.score[0, k].item() for k in x.valid[0].nonzero()[:, 0].tolist() if not PICKS[k] & PICKS[i]), default=0.0) if left else 0.0
        gap = o["target"] - o["chips"]
        assert x.cand[0, 1, i, 45].item() == pytest.approx(min(best / gap, 1.5), rel=2e-3, abs=1e-3)  # 弃掉这几张以后，现成的最好一手占缺口的几成
        trial = env.clone()
        trial.step(("discard" if o["discards_left"] else "play", PICKS[i]))
        after = trial.observe()
        if after["phase"] == "hand":
            drawn = len(after["hand"]) - len(left)
            assert drawn == (3 if "巨蟒" in name else max(0, o["hand_size"] - len(left)))


def test_action_numbers():
    """动作编号：平时的 438 个不变，多出来的选法接在后面；(哪一类, 哪种选法) 换过去再换回来不变。"""
    torch.manual_seed(0)
    for w, grid in GRID.items():
        assert PICKS[: grid.n] == grid.masks.tolist() and (grid.size == torch.tensor([m.bit_count() for m in PICKS[: grid.n]], device=DEVICE)).all()
    act = torch.arange(USUAL + 2 * (len(PICKS) - N_SUB), device=DEVICE)
    kind, sub = what(act)
    assert kind[:N_SUB].eq(0).all() and kind[N_SUB : 2 * N_SUB].eq(1).all() and kind[2 * N_SUB : USUAL].tolist() == [2, 3]
    assert len({(k, s) for k, s in zip(kind.tolist(), sub.tolist())}) == len(act)
    assert N_AIMS == {8: 148, 10: 265, 12: 430, 14: 651, 16: 936} and all(max(a.bit_length() if isinstance(a, int) else max(a) + 1 for a in AIMS[:n]) == w for w, n in N_AIMS.items())


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    net = PlayNet(goal=8).to(DEVICE).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        net.far.worth.fill_(1 / 8)
    return net


def test_mixed_batches(states, net):
    """混在一批里算，和单独算一样；概率加起来是 1，按编号取出来的概率就是那种选法的概率。"""
    obs = [o for _, o, _ in states]
    raw = encode(obs)
    x = pack(raw)
    with torch.no_grad():
        whole, slow = decide(x, net), think(x, net)
        joint = whole.joint()
        assert torch.allclose(joint.exp(), slow.joint().exp(), atol=1e-5) and torch.allclose(whole.value, slow.value, atol=1e-5)
        assert torch.allclose(joint.exp().sum(1), torch.ones(len(obs), device=DEVICE), atol=1e-4) and joint.shape[1] == USUAL + 2 * (len(PICKS) - N_SUB)
        usual = [i for i, o in enumerate(obs) if len(o["hand"]) <= N_HAND]
        alone = decide(pack(encode([obs[i] for i in usual])), net)
        assert alone.sub.shape[2] == N_SUB and torch.allclose(alone.joint().exp(), joint[usual, :USUAL].exp(), atol=1e-6) and torch.allclose(alone.value, whole.value[usual], atol=1e-6)
        for i in random.Random(2).sample(range(len(obs)), 25):
            one = decide(pack(encode([obs[i]])), net)
            n = one.sub.shape[2]
            assert torch.allclose(one.sub[0].exp(), whole.sub[i, :, :n].exp(), atol=1e-5) and torch.allclose(one.use[0].exp(), whole.use[i].exp(), atol=1e-5)
        act = joint.argmax(1)
        kind, sub = what(act)
        at = torch.arange(len(obs), device=DEVICE)
        picked = torch.where(kind < 2, whole.kind[at, kind.clamp(max=1)] + whole.sub[at, kind.clamp(max=1), sub], whole.use[at, (kind - 2).clamp(min=0)])
        assert torch.allclose(picked, joint.gather(1, act[:, None])[:, 0], atol=1e-5)
        for i, (k, s) in enumerate(zip(kind.tolist(), sub.tolist())):
            assert k > 1 or (("play", "discard")[k], PICKS[s]) in states[i][0].legal_actions()


def test_tarots_on_wide_hands(states, net):
    """手牌多的时候，塔罗牌能用在哪几张上、用完什么样，都和引擎一致；混在一批里挑的目标和单独挑的一样。"""
    rng, some, used = random.Random(5), [s for s in states if len(s[1]["hand"]) > N_HAND and s[1]["consumables"]], 0
    for env, o, _ in rng.sample(some, 60):
        ((_, raw),) = by_width(encode([o]))
        tarot = options(raw)
        slot = [next((s for s, (k, _) in enumerate(o["consumables"]) if T[k] == t), None) for t in tarot[0].tolist()]
        ok, legal = allowed(raw.cards[:, : width(raw.cards)], tarot, raw.nums[:, NUMS.index("forced")])[0], set(env.legal_actions())
        for k, s in enumerate(slot):
            if s is None:
                assert not ok[k].any()
                continue
            aims = ok[k].nonzero()[:, 0].tolist()
            assert all(("use", s, AIMS[j]) in legal for j in aims)
            for j in rng.sample(aims, min(4, len(aims))):
                e = env.clone()
                e.step(("use", s, AIMS[j]))
                mine, real = apply(raw, tarot[:, k], torch.tensor([j], device=DEVICE)), encode([e.observe()])
                (_, mine), (_, real) = (by_width(x)[0] if width(x.cards) > N_HAND else (None, x) for x in (mine, real))
                assert mine.cards.equal(real.cards) and mine.nums.equal(real.nums), (o["consumables"][s], AIMS[j], o["hand"])
                used += 1
    assert used > 200
    some = rng.sample([o for _, o, _ in states if len(o["hand"]) <= 12], 50) + rng.sample([o for _, o, _ in states if len(o["hand"]) > 12], 10)  # 13 张以上的目标和选法都多，在处理器上很慢，少挑几个
    raw = encode(some)
    aim, gain = search(net, raw, options(raw))
    for i in [*rng.sample(range(50), 25), *range(50, 55)]:
        a, g = search(net, rows(raw, slice(i, i + 1)), options(rows(raw, slice(i, i + 1))))
        assert torch.allclose(g[0], gain[i], atol=1e-5) and (a[0].equal(aim[i]) or torch.allclose(g[0], gain[i], atol=1e-6))


def test_learning_with_wide_hands(monkeypatch):
    """画笔开局的局和普通局混着打：样本里存得下，重算的概率和采样时一样，更新能跑；分进程和不分进程抽到的完全一样。"""
    monkeypatch.setattr(training.crew, "HOLD", 1)  # 每轮都交，抽样的次序才和一个进程一样
    torch.manual_seed(0)
    play, shop, start = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE), {"dollars": 50, "levels": {h: 9 for h in HANDS}}
    starts = [(r, start | ({"vouchers": ["v_paint_brush"], "consumables": ["c_strength"]} if i % 2 else {})) for i, r in enumerate(splits.DIAGNOSTICS[:40])]
    got = []
    for go in ("一个进程", "三个进程"):
        torch.manual_seed(1)
        plays, visits = Track(300), Track(300)
        crew = Crew(5, 8, 3) if go == "三个进程" else None
        passed = rollout(play, shop, crew.start(starts) if crew else [Game(Env(*x), None, goods=5) for x in starts], plays, visits, 5, 0.01, 8)
        got.append((passed, plays.batch((passed[:, None] > np.arange(8)).astype(np.float32), 0.9, torch.ones(8, device=DEVICE) / 8), [len(w) for w in plays.who]))
        if crew:
            crew.close()
    (a, batch, sizes), (b, again, _) = got
    assert (a == b).all() and batch["act"].equal(again["act"]) and batch["x"].cards.equal(again["x"].cards) and batch["adv"].equal(again["adv"])
    n = batch["x"].nums[:, NUMS.index("n_hand")]
    assert width(batch["x"].cards) == WIDE and (n > N_HAND).sum() > 100 and (n <= N_HAND).sum() > 100 and (batch["act"] >= USUAL).sum() > 20
    assert ratio_error(play, batch, sizes) < 1e-3
    x = pick(batch, (n <= N_HAND).nonzero()[:20, 0])["x"]
    assert width(x.cards) == WIDE and think(x, play).sub.shape[2] == N_SUB  # 存的时候一样宽，算的时候普通局面还用小表
    row = update(play, torch.optim.Adam(play.parameters(), 1e-3), batch, Config(goal=8, minibatch=256, epochs=2, tarot=1))
    assert 0 < row["kl"] < 0.5


def test_small_pieces_change_nothing(states, net, monkeypatch):
    """手牌 13 张以上的分成小批、求导时重算，往后看一步也分小批：输出、梯度、估价都和一次算完一样。"""
    some = [o for _, o, _ in states if len(o["hand"]) > 12][:11] + [o for _, o, _ in states if len(o["hand"]) <= 8][:5]
    x = pack(encode(some))

    def learned(size):
        monkeypatch.setattr(training.ppo, "_few", lambda part, net, real=kept: real(part, net, size))
        net.zero_grad()
        out = think(x, net)
        (out.value.sum() + out.joint().exp().square().sum()).backward()
        return out.joint().detach(), {k: v.grad.clone() for k, v in net.named_parameters() if v.grad is not None}

    kept = training.ppo._few
    (a, ga), (b, gb) = learned(4), learned(64)
    assert torch.allclose(a, b, atol=1e-5) and ga.keys() == gb.keys() and all(torch.allclose(ga[k], gb[k], atol=1e-5, rtol=1e-4) for k in ga)
    raw = encode(some)
    assert torch.allclose(training.tarot.worth(net, raw, 3), training.tarot.worth(net, raw), atol=1e-6)


def test_packs_with_wide_hands(net):
    """手牌上限 10 张时拆塔罗包，也能给每张牌挑目标，挑的都合法。"""
    seen = 0
    for seed in range(200):
        env = Env(seed, {"vouchers": ["v_paint_brush", "v_palette"], "dollars": 60, "levels": {h: 20 for h in HANDS}})
        game = Game(env, None, goods=3)
        while game.obs["phase"] == "hand":
            game.play("ante8", 0, int(features(encode([game.obs])).score[0].argmax()))
        o = game.obs
        at = next((i for i, (k, _) in enumerate(o["shop_packs"]) if "arcana" in k), None)
        if at is None:
            continue
        env.step(("open_pack", at))
        o = env.observe()
        assert len(o["hand"]) == 10
        legal = set(env.legal_actions())
        for i, (key, (aim, _)) in enumerate(zip(o["pack"], *aim_packs(net, [o]))):
            assert key not in AIMED or ("pick", i, aim) in legal
            seen += key in AIMED
        if seen > 20:
            return
    raise AssertionError("塔罗包太少")


def test_only_what_fits():
    """拿了杂耍标签手牌会超过 WIDE 张时，网络看不下，不让跳；放得下就可以。画笔也一样，要给攒着的杂耍标签留位置。"""
    found = Counter()
    for seed in range(400):
        env = Env(seed)
        o = env.observe()
        if o["skip_tags"][0] != "tag_juggle":
            continue
        for limit in (8, 10, WIDE - 3, WIDE - 2):
            assert (("skip_blind",) in doors({**o, "hand_size": limit}, env, 5)) == (limit + 3 <= WIDE)
        env.step(("skip_blind",))
        o = env.observe()
        assert [k for k, _ in o["tags"]] == ["tag_juggle"] and roomy({**o, "hand_size": WIDE - 6}, 3) and not roomy({**o, "hand_size": WIDE - 5}, 3)
        env.step(("play_blind",))
        assert len(env.observe()["hand"]) == 11
        found["标签"] += 1
    assert found["标签"] > 5
    for seed in range(300):
        env = Env(seed, {"dollars": 60, "levels": {h: 20 for h in HANDS}})
        game = Game(env, None, goods=5)
        while game.obs["phase"] != "shop":
            game.shop(("play_blind",)) if game.obs["phase"] == "blind_select" else game.play("ante8", 0, int(features(encode([game.obs])).score[0].argmax()))
        o = game.obs
        at = next((i for i, (k, _) in enumerate(o["shop_vouchers"]) if k == "v_paint_brush"), None)
        if at is not None:
            offered = lambda o: ("buy_voucher", at) in choices(o, env, 5)
            assert offered(o) and not offered({**o, "hand_size": WIDE}) and not offered({**o, "hand_size": WIDE - 3, "tags": [("tag_juggle", None)]})
            found["画笔"] += 1
    assert found["画笔"] > 3
