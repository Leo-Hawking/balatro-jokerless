"""优惠券、槽位里的星球牌、重抽 Boss、跳过盲注：能选什么，旧策略装进来变不变，抽样打出来的局和引擎对不对得上。"""

import random
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import HANDS, VOUCHERS, Env  # noqa: E402

from training import splits  # noqa: E402
from training.crew import Crew, contest  # noqa: E402
from training.encoding import DEVICE, SLOTS, TICKETS, encode, features  # noqa: E402
from training.joint import Track, rollout  # noqa: E402
from training.models import PlayNet, adopt  # noqa: E402
from training.runner import PLANET_HAND, Game, roomy  # noqa: E402
from training.shopnet import BIGGER, CLOSED, GHOST_GLOB_F, GHOST_ITEM_F, LAST, OFFER_COLS, TAGS, ShopNet, choices, visit  # noqa: E402

RICH = {"dollars": 60, "levels": {h: 12 for h in HANDS}}


@pytest.fixture(scope="module")
def visits():
    """乱买乱跳的 120 局里遇到的全部决定：(环境副本, 观察)。"""
    rng, play_net, seen = random.Random(2), PlayNet(goal=8).to(DEVICE).eval(), []
    games = [Game(Env(r, RICH), None, goods=5) for r in splits.DIAGNOSTICS[:120]]
    while live := [g for g in games if g.obs]:
        shops = [g for g in live if g.obs["phase"] != "hand"]
        if shops:
            slots, _ = visit(play_net, [g.obs for g in shops], [g.env for g in shops], 5)
            for g, row in zip(shops, slots):
                seen.append((g.env.clone(), g.obs))
                g.shop(rng.choice([a for a in row if a]))
        hands = [g for g in live if g.obs and g.obs["phase"] == "hand"]
        if hands:
            for g, best in zip(hands, features(encode([g.obs for g in hands])).score.argmax(1).tolist()):
                g.play("ante8", 0, best)
    return seen


def test_new_choices(visits):
    """能选的都合法；该有的都有：看得懂的优惠券、星球牌的用掉和卖掉、选盲注的三种走法。"""
    kinds, tickets = Counter(), set()
    for env, o in visits:
        row, legal = choices(o, env, 5, [("目标稍后再挑", 0.0)] * 5), set(env.legal_actions())
        mine = [a for a in row if a]
        assert len(set(mine)) == len(mine) and all(a in legal for a in mine if a[0] != "pick")
        kinds.update(a[0] for a in mine)
        if o["phase"] == "shop":
            open_ = [i for i, (k, _) in enumerate(o["shop_vouchers"]) if k not in CLOSED][:2]
            want = {a for a in legal if a[0] == "buy_voucher" and a[1] in open_ and (o["shop_vouchers"][a[1]][0] not in BIGGER or roomy(o, 1))}
            assert {a for a in mine if a[0] == "buy_voucher"} == want
            tickets |= {o["shop_vouchers"][a[1]][0] for a in want}
            for i, (k, _) in enumerate(o["consumables"]):
                assert ("sell", i) in mine and (("use", i, None) in mine or k not in PLANET_HAND)
        elif o["phase"] == "blind_select":
            assert mine[0] == ("play_blind",) and len(mine) > 1 and row[3:] == [None] * (len(row) - 3)
            juggle = o["next_blind"] != "Boss" and o["skip_tags"][SLOTS[o["next_blind"]]] == "tag_juggle"
            assert (("skip_blind",) in mine) == (o["next_blind"] != "Boss" and (not juggle or roomy(o, 3 + 3 * sum(k == "tag_double" for k, _ in o["tags"]))))
            kinds["juggle", ("skip_blind",) in mine] += juggle
    assert {"buy_voucher", "skip_blind", "play_blind", "reroll_boss", "use", "sell"} <= set(kinds) and kinds["reroll_boss"] > 3 and kinds["juggle", True] > 3
    assert tickets <= set(VOUCHERS) - set(CLOSED) and len(tickets) > 12


def test_inputs(visits):
    """选项里写着是哪张优惠券、哪个标签，局面里写着已经买了哪些。"""
    some = [(e, o) for e, o in visits if o["phase"] in ("shop", "blind_select")][:1500]
    slots, x = visit(None, [o for _, o in some], [e for e, _ in some], 5)
    new, own = x.item[..., LAST.stop :].tolist(), x.glob[:, GHOST_GLOB_F :].tolist()
    for (_, o), row, cells, g in zip(some, slots, new, own):
        assert g[: len(TICKETS)] == [float(v in o["vouchers"]) for v in TICKETS]
        for a, cell in zip(row, cells):
            what = a and {"buy_voucher": lambda: o["shop_vouchers"][a[1]][0], "skip_blind": lambda: o["skip_tags"][SLOTS[o["next_blind"]]]}.get(a[0], lambda: None)()
            assert [k for k, on in zip(TICKETS + TAGS, cell) if on] == ([what] if what else [])


def test_offered_tags_are_known_in_the_shop(visits):
    """每个底注的两张跳过标签，在店里就看得到；走过的盲注不再写。没有这几列的旧策略装进来，选择和估价一点不变。"""
    some = [(e, o) for e, o in visits if o["phase"] in ("shop", "blind_select")][:1500]
    _, x = visit(None, [o for _, o in some], [e for e, _ in some], 5)
    n, seen = len(TAGS), Counter()
    for (_, o), row in zip(some, x.glob[:, OFFER_COLS].tolist()):
        at = SLOTS[o["next_blind"]]
        for i in range(2):
            tags, hands = [k for k, on in zip(TAGS, row[i * n : (i + 1) * n]) if on], [h for h, on in zip(HANDS, row[2 * n + i * len(HANDS) :][: len(HANDS)]) if on]
            assert tags == ([o["skip_tags"][i]] if i >= at else [])
            assert hands == ([o["orbital"][i]] if i >= at and o["skip_tags"][i] == "tag_orbital" and o["orbital"][i] else [])
            seen[o["phase"], i, bool(tags), bool(hands)] += 1
    assert seen["shop", 0, True, False] > 50 and seen["shop", 1, True, False] > 50 and seen["shop", 1, True, True] > 3 and seen["shop", 0, False, False] > 50
    torch.manual_seed(3)
    new = ShopNet(goal=8, plans=True).to(DEVICE)
    state = dict(new.state_dict())
    state["trunk.0.weight"] = state["trunk.0.weight"][:, : OFFER_COLS.start - OFFER_COLS.stop]
    old = adopt(ShopNet(goal=8, plans=True).to(DEVICE), state)
    blank = x._replace(glob=torch.cat([x.glob[:, : OFFER_COLS.start], torch.zeros_like(x.glob[:, OFFER_COLS])], 1))
    with torch.no_grad():
        assert torch.equal(old(x).logp, new(blank).logp) and torch.equal(old(x).value, new(x).value)


def test_old_policies_keep_their_odds(visits):
    """幻灵包阶段的策略装进来：原有选项之间的比例不变，新选项都有机会，但不多。"""
    torch.manual_seed(1)
    first = ShopNet(goal=8).to(DEVICE)
    torch.nn.init.normal_(first.score[-1].weight, std=0.3)
    old = {k: v.clone() for k, v in first.state_dict().items() if not k.startswith(("novel.", "begin"))}
    old["item.0.weight"], old["trunk.0.weight"] = old["item.0.weight"][:, :GHOST_ITEM_F], old["trunk.0.weight"][:, : GHOST_GLOB_F + 8 * first.d]
    net = adopt(ShopNet(goal=8).to(DEVICE), old)
    some = [(o, e) for e, o in visits if o["phase"] == "shop" and not any(k in PLANET_HAND for k, _ in o["consumables"])][:600]
    (_, x), (_, y) = (visit(None, *map(list, zip(*some)), goods) for goods in (5, 3))
    extra, p = x.valid & ~y.valid, net(x).logp
    assert extra.sum() > 100 and 0.005 < p.exp()[extra].min() and p.exp()[extra].max() < 0.2
    assert torch.allclose(p.masked_fill(~y.valid, -1e9).log_softmax(1).exp(), net(y).logp.exp(), atol=1e-5)
    assert torch.allclose(net(x).value, net(y).value, atol=1e-5)
    doors = [(o, e) for e, o in visits if o["phase"] == "blind_select"][:300]
    _, x = visit(None, *map(list, zip(*doors)), 5)
    q = net(x).logp.exp()
    assert q[:, 0].min() > 0.6 and q[x.valid].min() > 0.02


def test_rollout_matches_the_engine():
    """抽样打完的局：从根种子重放，记下的成绩就是按现在的底注数的；分进程和不分进程一样。"""
    torch.manual_seed(3)
    play_net, shop_net, roots = PlayNet(goal=8).to(DEVICE).eval(), ShopNet(goal=8).to(DEVICE).eval(), splits.DIAGNOSTICS[:80]
    with torch.no_grad():
        shop_net.begin += torch.tensor([3.0, 0.0, 2.0, 2.0], device=DEVICE)  # 多买券、多跳，好碰到各种情况
    games = [Game(Env(r, RICH), None, goods=5) for r in roots]
    passed, backs, bought = rollout(play_net, shop_net, games, Track(800), Track(400), 5, 0.01, 8), 0, Counter()
    for r, g, n in zip(roots, games, passed):
        env, last = Env(r, RICH), None
        for a in g.log:
            o = env.observe()
            if o["phase"] == "hand":
                last = o
            bought.update([o["shop_vouchers"][a[1]][0]] if a[0] == "buy_voucher" else [])
            env.step(a)
            backs += env.observe()["ante"] < o["ante"]
        end = env.observe()
        assert end["phase"] in ("won", "lost")
        assert n == (8 if end["phase"] == "won" else max(0, last["ante"] - 1)), (last["ante"], n)
    assert backs >= 2 and sum(bought.values()) > 60 and not set(bought) & set(CLOSED)
    crew = Crew(5, 8, 3)
    a = contest(play_net, shop_net, crew, roots, [(r, RICH) for r in roots])
    crew.close()
    crew = Crew(5, 8, 1)
    b = contest(play_net, shop_net, crew, roots, [(r, RICH) for r in roots])
    crew.close()
    assert all((np.asarray(a[k]) == np.asarray(b[k])).all() for k in a)
