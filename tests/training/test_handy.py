"""拆塔罗包、幻灵包时用手里的消耗牌（商店开放到 HANDY）：能选什么、贴在哪几张上、估的价，都要和引擎对得上；不开放时和以前一样。"""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training import replay  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.encoding import DEVICE, encode  # noqa: E402
from training.joint import Config  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.runner import HANDY, PLANET_HAND, SKIPS, Game, play_all  # noqa: E402
from training.shopnet import GAIN_COL, N_PICKS, USE_AT, visit  # noqa: E402
from training.spectral import dealt  # noqa: E402
from training.tarot import AIMED, CHAIN, USELESS, T, search, worth  # noqa: E402

PACKS = ("tarot_pack", "spectral_pack")
HELD = [["c_justice", "c_fool"], ["c_death", "c_star"], ["c_strength", "c_hermit"], ["c_hanged_man", "c_emperor"], ["c_wheel_of_fortune", "c_chariot"], ["c_mars", "c_empress"]]


@pytest.fixture(scope="module")
def net():
    """没练过，参数加了噪声：新网络的价值头处处一样，看不出目标挑得对不对。"""
    torch.manual_seed(0)
    x = PlayNet()
    with torch.no_grad():
        for p in x.parameters():
            p.add_(torch.randn(p.shape) * 0.05)
    return x.to(DEVICE)


@pytest.fixture(scope="module")
def everything(net):
    """开局手里就有两张牌的局：见到塔罗包、幻灵包就开，拆开以后随便选。返回 [(环境副本, 观察, 各格子的动作, 网络输入)]，都是拆着包的时候。"""
    rng, out = random.Random(0), []

    def shop(obs, envs):
        rows, x = visit(net, obs, envs, HANDY)
        item = x.item.cpu()
        out.extend((e.clone(), o, row, item[k]) for k, (o, e, row) in enumerate(zip(obs, envs, rows)) if o["phase"] in PACKS)
        opens = lambda o, a: a[0] == "open_pack" and o["shop_packs"][a[1]][0].split("_")[1] in ("arcana", "spectral")
        keep = [[a for a in row if a and (o["phase"] in PACKS or a[0] not in ("use", "sell", "skip_blind"))] for o, row in zip(obs, rows)]
        return [rng.choice([a for a in row if opens(o, a)] or row) for o, row in zip(obs, keep)]

    games = [Game(Env(r, {"dollars": 80, "consumables": HELD[r % len(HELD)]}, 0.03), None, goods=HANDY) for r in range(51_000, 51_060)]
    for _ in play_all(games, chase, "ante3", shop):
        pass
    assert sum(o["phase"] == "tarot_pack" for _, o, *_ in out) > 60 and sum(o["phase"] == "spectral_pack" for _, o, *_ in out) > 15
    return out


@pytest.fixture(scope="module")
def seen(everything):
    return random.Random(1).sample(everything, 150)


def deck(o):
    return sorted((c[:5] for zone in ("hand", "unseen", "discard") for c in o[zone]), key=str)


def test_held_cards_can_be_used_in_packs(seen, net):
    """手里的牌：引擎允许用的都给选，只少了不起作用的三张，和用在哪里都不会变的；不开放到这一档时，别的选项一样，一张都不给用。"""
    used = set()
    for env, o, row, item in seen:
        legal, held = set(env.legal_actions()), [k for k, _ in o["consumables"]]
        mine = {a[1]: a for a in row if a and a[0] == "use"}
        can = {a[1] for a in legal if a[0] == "use" and held[a[1]] not in USELESS}
        assert {a for a in row if a} <= legal and set(mine) <= can and all(held[i] in AIMED for i in can - set(mine))
        assert all((a[2] is None) == (held[i] not in AIMED) and row[USE_AT[i]] == a for i, a in mine.items())
        assert len(can - set(mine)) == 0 or len(can) > 1 or len(seen) > 100
        used |= {held[i] for i in mine}
        (before,), x = visit(net, [o], [env], SKIPS)
        aimless = lambda a, k: a and (a[:2] if o["pack_choices"] > 1 and "c_death" in o["pack"] and k < N_PICKS else a)  # 能拿两张、里面有死神的包，目标是连着看两步挑的，可以和以前不一样
        assert [aimless(a, k) for k, a in enumerate(before)] == [None if k in USE_AT else aimless(a, k) for k, a in enumerate(row)]
        same, cols = [k for k in range(len(row)) if k not in USE_AT], [c for c in range(item.shape[1]) if c != GAIN_COL]
        assert torch.allclose(x.item[0, same].cpu()[:, cols], item[same][:, cols], atol=1e-4)
        assert (item[same, GAIN_COL] >= x.item[0, same, GAIN_COL].cpu() - 1e-4).all()  # 价只会因为接得上死神而变高
    assert used >= {"c_justice", "c_fool", "c_death", "c_star", "c_strength", "c_hermit", "c_hanged_man", "c_emperor", "c_chariot", "c_empress"} and used & set(PLANET_HAND)


def test_targets_and_prices_match_the_engine(seen, net):
    """手里和包里每张要选目标的牌：挑中的目标，是把每种用法都在引擎里试一遍、价值头估得最高的那种，涨的价也一样。愚者按它会变成的那张牌算。
    接得上死神的要看两步：先在引擎里用掉第一张，再看同一个包里、手里还有什么能接着用。"""

    def value(some):
        return worth(net, encode([dealt(o) for o in some])).tolist()

    def best(env, i):
        """(用在哪里, 价值)，用了和没用一样的不算。"""
        before, ways = deck(env.observe()), []
        for a in env.legal_actions():
            if a[0] == "use" and a[1] == i:
                after = env.clone()
                after.step(a)
                if deck(after.observe()) != before:
                    ways.append((a[2], after.observe()))
        return dict(zip([w for w, _ in ways], value([o for _, o in ways]))) if ways else {}

    def chained(env, kind, i, key):
        """({用在哪里: 用了以后的价值}, {用在哪里: 再接着用一张，最多到多少})，后一样只算有死神的搭配。用了以后包就关上的返回空的。"""
        ways, some = [], []
        for a in env.legal_actions():
            if a[0] == kind and a[1] == i:
                after = env.clone()
                after.step(a)
                ways.append(a[2]), some.append(after.observe())
        if any(o["phase"] != env.observe()["phase"] for o in some):
            return {}, {}
        held = [[k for k, _ in o["consumables"]][: len(USE_AT)] for o in some]
        then = [[(T[k] if k in AIMED and k != "c_fool" and "c_death" in (k, key) else -1, T.get(k, -1) if j < len(h) else -1) for j, k in enumerate(h + o["pack"])] for h, o in zip(held, some)]
        now = value(some)
        aim, gain = search(net, encode([dealt(o) for o in some]), torch.tensor([[x[0] for x in row] for row in then], device=DEVICE), 0.0, torch.tensor([[x[1] for x in row] for row in then], device=DEVICE))
        more = torch.where(aim >= 0, gain, 0.0).amax(1).clamp(min=0).tolist()
        return dict(zip(ways, now)), dict(zip(ways, (v + m for v, m in zip(now, more)))) if max(x[0] for row in then for x in row) >= 0 else {}

    checked, fools, chains, mega, ghost = 0, 0, 0, 0, 0
    for env, o, row, item in seen:
        (now,), held = value([o]), [k for k, _ in o["consumables"]]
        if pair := "c_death" in [*held, *o["pack"]]:  # 拆幻灵包时，手里两张也能接着用
            for kind, i, key in [("use", i, k) for i, k in enumerate(held)] + [("pick", i, k) for i, k in enumerate(o["pack"]) if o["pack_choices"] > 1]:
                at = USE_AT[i] if kind == "use" else i
                if key not in AIMED or not row[at] or chains > 25 and (mega > 3 or kind == "use") and o["phase"] == "tarot_pack":
                    continue
                one, two = chained(env, kind, i, key)
                if not two:
                    continue
                price, most = item[at, GAIN_COL].item() / 10 + now, max(two.values())
                assert price == pytest.approx(two[row[at][2]], abs=1e-4)  # 价就是照挑中的目标走两步的
                assert price == pytest.approx(most, abs=1e-4) if len(one) <= CHAIN else max(one.values()) - 1e-4 <= price <= most + 1e-4
                chains, mega, ghost = chains + 1, mega + (kind == "pick"), ghost + (o["phase"] == "spectral_pack")
        for i, key in enumerate(held):
            if pair and key != "c_fool":  # 愚者始终只看一步
                continue
            if key == "c_fool" and o["last_used"] in AIMED:  # 先变成最近用过的那张，再用
                then = env.clone()
                then.step(("use", i, None))
                ways = best(then, len(then.observe()["consumables"]) - 1)
                assert row[USE_AT[i]] == ("use", i, None)
                fools += 1
            elif key in AIMED and row[USE_AT[i]]:
                ways = best(env, i)
                assert ways[row[USE_AT[i]][2]] == pytest.approx(max(ways.values()), abs=1e-5)
                checked += 1
            else:
                continue
            assert item[USE_AT[i], GAIN_COL] == pytest.approx(10 * (max(ways.values()) - now), abs=1e-3)
        if checked > 60 and fools > 3 and chains > 25 and mega > 3:
            break
    assert checked > 60 and fools > 3 and chains > 25 and mega > 3


def test_strengthen_then_copy(everything):
    """先贴玻璃，再用包里的死神照着抄：用掉手里的以后包还开着，能拿的张数不变，发出来的牌已经是新的；死神挑目标时看得到它。"""
    chain = 0
    for env, o, row, _ in everything:
        held = [k for k, _ in o["consumables"]]
        if o["phase"] != "tarot_pack" or "c_death" not in o["pack"] or "c_justice" not in held or any(c[2] == "m_glass" for c in o["hand"]):
            continue
        env = env.clone()
        env.step(row[USE_AT[held.index("c_justice")]])
        now = env.observe()
        glass = [c[:5] for c in now["hand"] if c[2] == "m_glass"]
        assert now["phase"] == "tarot_pack" and now["pack"] == o["pack"] and now["pack_choices"] == o["pack_choices"] and len(glass) == 1 and "c_justice" not in [k for k, _ in now["consumables"]]
        spot, at = [c[:5] for c in now["hand"]].index(glass[0]), o["pack"].index("c_death")
        env.step(("pick", at, ((spot + 1) % len(now["hand"]), spot)))
        assert sum(c == glass[0] for c in deck(env.observe())) == 2
        chain += 1
    assert chain > 0


def test_fool_brings_back_the_card_just_used(everything):
    """能拿两张的包：先拿一张要选目标的，手里的愚者变回同一张，当场再用一次。"""
    tried = 0
    for env, o, row, _ in everything:
        held = [k for k, _ in o["consumables"]]
        pick = next((a for k, a in enumerate(row[:N_PICKS]) if a and a[0] == "pick" and o["pack"][k] in AIMED), None) if o["phase"] == "tarot_pack" else None
        if pick is None or o["pack_choices"] < 2 or "c_fool" not in held:
            continue
        env, key = env.clone(), o["pack"][pick[1]]
        env.step(pick)
        assert env.observe()["last_used"] == key
        env.step(("use", held.index("c_fool"), None))
        now = env.observe()
        assert now["phase"] == "tarot_pack" and now["consumables"][-1][0] == key
        assert any(a[0] == "use" and a[1] == len(now["consumables"]) - 1 for a in env.legal_actions())
        tried += 1
    assert tried > 0


def test_hidden_cards_do_not_leak(seen, net):
    """重抽看不见的部分，选项、目标、估价都不变。"""
    some = seen[:80]
    others = []
    for env, *_ in some:
        others.append(env.clone())
        others[-1].resample_hidden(7)
    slots, x = visit(net, [o for _, o, *_ in some], [e for e, *_ in some], HANDY)
    again, y = visit(net, [e.observe() for e in others], others, HANDY)
    assert slots == again and all((a == b).all() for a, b in zip(x, y))


def test_switch(monkeypatch):
    on = dict(tarot=1, standard=1, spectral=1, voucher=1, skip=1)
    assert Config(**on).goods == SKIPS and Config(**on, handy=1).goods == HANDY
    with pytest.raises(AssertionError):
        Config(tarot=1, handy=1).goods
    for config, level in ((on, SKIPS), (on | {"handy": 1}, HANDY)):  # 以前的存档没有这一项
        monkeypatch.setattr(replay, "snapshot", lambda name, c=config: {"config": c})
        assert replay.goods("x") == level
