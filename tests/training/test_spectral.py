"""幻灵包：每张牌用完会变成什么样要和引擎一致，商店能开能拿，旧策略装进来行为不变。"""

import random
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import EDITIONS, Env  # noqa: E402

from training.baselines import chase  # noqa: E402
from training import splits  # noqa: E402
from training.encoding import CODE, DEVICE, WIDE, digits, upload  # noqa: E402
from training.studies.journey import copies, ghosts, journey, ledger, supply, tale  # noqa: E402
from training.models import PlayNet, adopt  # noqa: E402
from training.replay import GHOST_NAME, play, show  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.runner import Game, play_all  # noqa: E402
from training.shopnet import (  # noqa: E402
    FULL_DECK, GAIN_COL, GHOST_COLS, GHOST_GLOB_F, LATE_ITEM_F, N_PICKS, PRICE_COL, ShopNet, choices, visit,
)  # fmt: skip
from training.spectral import AURA, CHOSEN, DEALS, GHOSTS, GROW, RANDOM, SEAL, SINGLE, SPECTRAL, aim_ghosts, changed, choose, trials  # noqa: E402
from training.tarot import AIMS, as_opening, worth  # noqa: E402

deck = lambda o: Counter(c[:5] for zone in ("hand", "unseen", "discard") for c in o[zone])


@pytest.fixture(scope="module")
def packs():
    """第一家店里摆着幻灵包的开局，买下拆开。返回 [(环境, 观察)]。"""
    found = []
    for seed in range(30_000, 34_000):
        env = Env(seed, {"dollars": 40}, 0.001)
        env.step(("play_blind",))
        env.step(("play", 1))
        o = env.observe()
        spot = next((i for i, (k, _) in enumerate(o["shop_packs"]) if k in SPECTRAL), None)
        if spot is not None:
            env.step(("open_pack", spot))
            found.append((env, env.observe()))
    assert len(found) > 200 and all(o["phase"] == "spectral_pack" and len(o["hand"]) == 8 for _, o in found)
    return found


@pytest.fixture(scope="module")
def play_net():
    torch.manual_seed(0)
    net = PlayNet(goal=8).to(DEVICE)
    net.far.worth.copy_(torch.from_numpy(worths("line2", 8)))
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return net


def test_every_card_is_known(packs):
    """包里只会出现 12 种有用的，和 3 种要靠小丑的。"""
    seen = Counter(k for _, o in packs for k in o["pack"])
    assert set(seen) == {*GHOSTS, "c_ectoplasm", "c_ankh", "c_hex"} and len(GHOSTS) == 12
    assert SEAL == {"c_talisman": "Gold", "c_deja_vu": "Red", "c_trance": "Blue", "c_medium": "Purple"}


def test_effects_match_the_engine(packs):
    """要选目标的：引擎用完之后的整副牌，正好是预测的几种之一。不用选的：牌数变化和 GROW 一致。"""
    checked, auras = Counter(), Counter()
    for n, (env, o) in enumerate(packs):
        now = as_opening(o)
        for i, key in enumerate(o["pack"]):
            for j in range(len(o["hand"])) if key in CHOSEN else [None] if key in RANDOM else ():
                after = env.clone()
                after.resample_hidden((1 << 52) + 64 * n + i)
                after.step(("pick", i, 1 << j if key in CHOSEN else None))
                got = deck(after.observe())
                if key in CHOSEN:
                    ways = [deck(new) for _, new in changed(now, key, j)] or [deck(o)]
                    assert got in ways and all(new["deck_count"] == len(new["unseen"]) for _, new in changed(now, key, j))
                    if key == "c_aura":
                        auras[(got - deck(o)).most_common(1)[0][0][3]] += 1
                assert sum(got.values()) - sum(deck(o).values()) == (-5 if key == "c_immolate" else GROW.get(key, 0))
                checked[key] += 1
    assert set(checked) == set(GHOSTS)
    assert all(abs(auras[e] / auras.total() - p) < 0.08 for e, p in AURA.items()) and set(auras) == set(EDITIONS)


def test_targets_are_the_best_by_value(packs, play_net):
    """成批挑的目标，和逐个局面问价值头再比较的结果一样。"""
    some = [o for _, o in packs[:60]]
    tried = [trials(o) for o in some]
    owner, spots = np.repeat(np.arange(len(some)), [len(s) for s, _ in tried]), np.array([s for x, _ in tried for s in x], float)
    aim, gain = choose(play_net, upload(*digits([a for _, x in tried for a in x])), owner, spots, len(some))
    value = lambda o: worth(play_net, upload(*digits([o]))).item()
    for k, o in enumerate(some):
        now = as_opening(o)
        for i, key in enumerate(o["pack"]):
            if key not in CHOSEN:
                assert aim[k, i] == -1 and gain[k, i] == 0
                continue
            each = [sum(p * value(new) for p, new in changed(now, key, j)) - value(now) for j in range(8)]
            assert gain[k, i] == pytest.approx(max(each), abs=1e-5) and each[list(SINGLE).index(aim[k, i])] == pytest.approx(max(each), abs=1e-5)


def test_standard_cards_are_priced(play_net):
    """标准包里的每张牌：试的局面只比原来多这一张，都用同样几手牌；成批估的价和逐个问的一样；和幻灵包混在一批里也不变。商店网络看到的就是这个价。"""
    seen, rng = [], random.Random(4)

    def shop(obs, envs):
        rows, x = visit(play_net, obs, envs, 3)
        seen.extend((o, x.item[k].cpu()) for k, o in enumerate(obs) if o["phase"] in ("standard_pack", "spectral_pack"))
        rows = [[a for a in row if a] for row in rows]
        opens = [[a for a in row if a[0] == "open_pack" and ("standard" in o["shop_packs"][a[1]][0] or "spectral" in o["shop_packs"][a[1]][0])] for o, row in zip(obs, rows)]
        return [rng.choice(p or row) for p, row in zip(opens, rows)]

    for _ in play_all([Game(Env(r, {"dollars": 60}, 0.05), None) for r in range(41_000, 41_060)], chase, "ante3", shop):
        pass
    boxes = [(o, item) for o, item in seen if o["phase"] == "standard_pack"]
    assert len(boxes) > 30 and len(seen) > len(boxes) + 10
    value = lambda some: worth(play_net, upload(*digits(some))).tolist()
    for o, item in boxes[:40]:
        spots, after = trials(o)
        size = 1 + len(o["pack"])
        assert (spots, after) == trials(o) and len(after) == DEALS * size
        price = np.zeros(len(o["pack"]))
        for k in range(0, len(after), size):
            now, more = after[k], after[k + 1 : k + size]
            assert deck(now) == deck(o) and len(now["hand"]) == min(8, o["hand_size"]) and now["deck_count"] == len(now["unseen"])
            for c, new in zip(o["pack"], more, strict=True):
                assert new["hand"] == now["hand"] and new["unseen"] == [*now["unseen"], c] and new["deck_count"] == now["deck_count"] + 1
            v = value([now, *more])
            price += (np.array(v[1:]) - v[0]) / DEALS
        assert item[: len(o["pack"]), PRICE_COL].numpy() == pytest.approx(price * 10, abs=1e-4) and not item[:, GAIN_COL].any()
    assert len({tuple(after["hand"]) for o, _ in boxes for after in trials(o)[1]}) > DEALS * len(boxes) / 2  # 各局发的牌不一样
    some = [o for o, _ in seen][:60]
    together = [aim_ghosts(play_net, some)[i] for i in range(len(some))]
    apart = [aim_ghosts(play_net, [o])[0] for o in some]
    for a, b in zip(together, apart, strict=True):
        assert [t for t, _ in a] == [t for t, _ in b] and [g for _, g in a] == pytest.approx([g for _, g in b], abs=1e-5)


@pytest.fixture(scope="module")
def visits(play_net):
    """有钱的局随机逛店，能开幻灵包就开。返回 [(环境副本, 观察, 各格子的动作)]。"""
    rng, seen = random.Random(3), []

    def shop(obs, envs):
        rows, _ = visit(play_net, obs, envs, 3)
        seen.extend((e.clone(), o, row) for o, e, row in zip(obs, envs, rows))
        rows = [[a for a in row if a] for row in rows]
        opens = [[a for a in row if a[0] == "open_pack" and o["shop_packs"][a[1]][0] in SPECTRAL] for o, row in zip(obs, rows)]
        return [rng.choice(p or row) for p, row in zip(opens, rows)]

    for _ in play_all([Game(Env(r, {"dollars": 60}, 0.05), None) for r in range(40_000, 40_150)], chase, "ante3", shop):
        pass
    assert sum(o["phase"] == "spectral_pack" for _, o, _ in seen) > 40
    return seen


def test_choices_are_legal(visits):
    kinds = Counter()
    for env, o, row in visits:
        legal = set(env.legal_actions())
        assert all(a in legal for a in row if a)
        if o["phase"] == "spectral_pack":
            for i, key in enumerate(o["pack"]):
                fits = any(a[0] == "pick" and a[1] == i for a in legal) and len(deck(o)) and sum(deck(o).values()) + GROW.get(key, 0) <= FULL_DECK
                kinds[key] += row[i] is not None
                assert (row[i] is not None) == (key in GHOSTS and bool(fits)) or key in CHOSEN  # 要选目标的，全都已经是那样时不给选
            assert row[N_PICKS] == ("skip_pack",)
    assert set(kinds) >= set(GHOSTS) - {"c_sigil"} and not any(kinds[k] for k in ("c_ectoplasm", "c_ankh", "c_hex"))


def test_old_policies_keep_their_odds(visits, play_net):
    """标准包阶段的策略装进来后：原有选项之间的比例不变，幻灵包和里面的牌都有机会被试到。"""
    torch.manual_seed(1)
    first = ShopNet().to(DEVICE)
    torch.nn.init.normal_(first.score[-1].weight, std=0.3)
    old = {k: v.clone() for k, v in first.state_dict().items()}
    old["item.0.weight"], old["trunk.0.weight"] = old["item.0.weight"][:, :LATE_ITEM_F], old["trunk.0.weight"][:, : GHOST_GLOB_F + 6 * first.d]
    net = adopt(ShopNet().to(DEVICE), old)
    offers = lambda o: o["phase"] == "shop" and any(k in SPECTRAL for k, _ in o["shop_packs"])
    some = [(o, e) for e, o, _ in visits if offers(o)][:200]
    (_, x), (_, y) = (visit(play_net, *map(list, zip(*some)), goods) for goods in (3, 2))
    extra, p = x.valid & ~y.valid, net(x).logp
    assert extra.sum() > 50 and p.exp()[extra].min() > 0.03
    assert torch.allclose(p.masked_fill(~y.valid, -1e9).log_softmax(1).exp(), net(y).logp.exp(), atol=1e-5)
    opened = [(o, e) for e, o, _ in visits if o["phase"] == "spectral_pack"]
    _, x = visit(play_net, *map(list, zip(*opened)), 3)
    assert net(x).logp.exp()[x.valid].min() > 0.05 and x.item[..., GHOST_COLS].any() and x.item[:, :N_PICKS, GAIN_COL].any()


def test_journey_counts_ghosts(play_net):
    """按底注的统计：幻灵包里见到和拿走的牌、火祭给的钱、死神和神秘生物抄的牌，都和动作记录对得上，钱的进出也对得上。"""
    torch.manual_seed(6)
    shop_net = ShopNet().to(DEVICE)

    def wander(obs, envs):
        slots, x = visit(play_net, obs, envs, 3)
        with torch.no_grad():
            picks = torch.distributions.Categorical(logits=shop_net(x).logp).sample().tolist()
        rare = lambda o, a: a[0] == "open_pack" and o["shop_packs"][a[1]][0] in SPECTRAL or a[0] == "pick" and o["pack"][a[1]] in ("c_cryptid", "c_immolate")
        first = [[a for a in row if a and rare(o, a)] for o, row in zip(obs, slots)]
        return [p[0] if p else row[i] for p, row, i in zip(first, slots, picks)]  # 幻灵包能开就开，神秘生物和火祭见到就拿，其余随机

    roots, begin = splits.DIAGNOSTICS[:200], [{"dollars": 30}] * 200  # 送 30 元开局，买得起更多包
    logs, stage = play(roots, chase, None, "ante3", shop=wander, begin=begin)
    n, again = journey(roots, logs, begin=begin)
    assert (stage == again).all()
    total = lambda *k: sum(v for key, v in n.items() if key[1:] == k)
    seen, got, copy, change, burnt = Counter(), Counter(), Counter(), 0, 0
    for root, log, start in zip(roots, logs, begin):
        env = Env(root, start)
        change -= env.observe()["dollars"]
        for a in log:
            o = env.observe()
            env.step(a)
            now = env.observe()
            if a[0] == "open_pack" and now["phase"] == "spectral_pack":
                seen.update(now["pack"])
            if a[0] == "pick" and o["phase"] == "spectral_pack":
                key = o["pack"][a[1]]
                got[key] += 1
                burnt += (now["dollars"] - o["dollars"]) * (key == "c_immolate")
                if key == "c_cryptid":  # 抄的那张在整副牌里多出两张
                    (card, more), = (deck(now) - deck(o)).items()
                    assert more == 2
                    copy.update(("c_cryptid", x) for x in card[2:5] if x)
        change += env.observe()["dollars"]
    assert sum(seen.values()) > 60 and all(total("ghost", "seen", k) == v for k, v in seen.items())
    assert len(got) > 6 and all(total("ghost", "got", k) == v for k, v in got.items()) and total("copy", "c_cryptid") == got["c_cryptid"] > 0
    assert all(total("copy", *k) == v for k, v in copy.items()) and total("copy", "c_death") > 0
    income, paid, lost = (sum(v for k, v in n.items() if k[1] == what) for what in ("income", "paid", "unsettled"))
    assert income + lost - paid == change and total("income", "burn") == burnt == 20 * got["c_immolate"] > 0
    text = "\n".join("\n".join(f(n)) for f in (ghosts, copies, supply, ledger))
    assert set(GHOST_NAME) == set(GHOSTS) and "火祭（摧毁 5 张" in text and "收入：火祭" in text and "花在幻灵包" in text and "幻灵包买了" in text and "神秘生物" in text
    logs, _ = play(roots, chase, None, "ante3", shop=wander)  # 逐步打印和流水只管普通开局
    used = [i for i, log in enumerate(logs) if "火祭" in str(tale(roots[i], log))]
    assert used and "包里选火祭" in show(roots[used[0]], logs[used[0]])


def test_cards_and_aims_agree():
    assert [AIMS[i] for i in SINGLE] == [1 << j for j in range(WIDE)]
    assert all(c in CODE for c in [("Spades", 2, None, e, s, False, False) for e in EDITIONS for s in SEAL.values()])
    assert not [k for k in choices({"phase": "spectral_pack", "pack": ["c_ankh"], "hand": [], "unseen": [], "discard": []}, type("E", (), {"legal_actions": lambda self: []})(), 3)[:N_PICKS] if k]
