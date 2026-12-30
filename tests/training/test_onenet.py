"""出牌和商店合成一个的网络：两边看到的输入含义要一样，盲注里新加的动作要和引擎对得上，奖惩要能跨过盲注和商店。"""

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training import encoding  # noqa: E402
from training.crew import Crew, Squad, begin, drive  # noqa: E402
from training.encoding import DEVICE, HOLD, KEYS, LAST_USED, N_HOLD, N_SUB, OUTLOOK, PAD, SLOT_F, T, upload, width  # noqa: E402
from training.models import USUAL, PlayNet  # noqa: E402
from training.onenet import OneNet, Stop, digits, named, refreshed, scene, shop_facts, tokens, trimmed, what  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.runner import HANDY, SELL, USE, Game, Stock  # noqa: E402
from training.shopnet import GLOB_F, SELL_AT, USE_AT, ShopNet, Visit, tally  # noqa: E402
from training.tarot import AIMED, AIMS, USELESS, apply, decide, options, pack, worth  # noqa: E402

ONE = Stock(HANDY, one=True)
KIT = ["c_justice", "c_death", "c_fool", "c_hermit", "c_emperor", "c_high_priestess", "c_star", "c_saturn", "c_strength", "c_hanged_man", "c_wheel_of_fortune"]


def start(i):
    """第 i 局：目标分调低，乱打也走得远；开局就有消耗牌、有水晶球，槽位放得下三张。"""
    held = [KIT[(i + k * 3) % len(KIT)] for k in range(3)]
    return 7_300 + i, {"dollars": 60, "vouchers": ["v_crystal_ball"], "consumables": held}, 0.02, 0, ONE


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    net = OneNet(d=32, hidden=64, z=48, head=32).to(DEVICE)
    with torch.no_grad():
        net.far.worth.copy_(torch.from_numpy(worths("exp1.5", 8)))
        for p in net.parameters():
            p.add_((torch.randn(p.shape) * 0.05).to(p))
    return net


@pytest.fixture(scope="module")
def walks(net):
    """用合成的网络按概率乱打几局，记下每一步之前的观察、环境副本和动作。随机数都在处理器上抽，有没有显卡走的都是同样的局。"""
    out, pick, luck = [], np.random.default_rng(3), torch.Generator().manual_seed(3)

    class Spy(Game):
        def _do(self, action):
            if pick.random() < 0.2 or action[0] == "use":  # 用牌的每一步都要，别的抽两成
                out.append((self.env.observe(), self.env.clone(), action))
            return super()._do(action)

    squad = Squad([Spy(Env(*start(i)[:3]), None, goods=ONE) for i in range(24)], None, 8)
    draw = lambda logp: torch.multinomial(logp.exp().cpu(), 1, generator=luck)[:, 0].to(DEVICE)
    drive(net, net, squad, lambda x, _: draw(net(x).logp), lambda x, _: what(draw(decide(x, net).joint())), 0.05)
    return out, squad


def fights(walks, n=400):
    return [x for x in walks[0] if x[0]["phase"] == "hand"][:n]


def test_games_run_to_the_end(walks):
    """乱打也不会给出引擎不认的动作；新动作都用到了。"""
    moves = Counter((o["phase"], a[0], o["consumables"][a[1]][0] in AIMED) for o, _, a in walks[0] if a[0] in ("use", "sell"))
    assert all(moves[k] for k in [("hand", "use", True), ("hand", "use", False), ("hand", "sell", True), ("hand", "sell", False), ("shop", "sell", True), ("tarot_pack", "use", True)]), moves
    assert not any(g.obs for g in walks[1].games.values())
    assert sum(g.count["sold_in_blind"] for g in walks[1].games.values()) > 0


def test_both_sides_see_the_same_thing(walks):
    """盲注里在显卡上重算的全局输入，和处理器上照观察写的一样。"""
    obs = [o for o, *_ in fights(walks)]
    raw = upload(*digits(obs))
    now = refreshed(raw)[0]
    assert now.shape[1] == GLOB_F and torch.allclose(now, raw.nums[:, OUTLOOK], atol=1e-5)
    assert (trimmed(raw).nums.cpu().numpy() == encoding.digits(obs)[1]).all()


def test_slots_match_the_engine(walks):
    """哪些槽位能用、能卖，和引擎的合法动作一样；只有“全部牌都已经是那样”这类用了等于没用的除外。"""
    some = [x for x in fights(walks) if x[0]["consumables"]]
    raw = upload(*digits([o for o, *_ in some]))
    x = pack(raw)
    can, facts = scene(raw, encoding.features(trimmed(raw)), x.use, x.can_use).can.tolist(), raw.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F))[..., 0].long().tolist()
    seen = Counter()
    for (o, env, _), row, key in zip(some, can, facts):
        legal, held = env.legal_actions(), [k for k, _ in o["consumables"]]
        assert [KEYS[k - 1] for k in key if k] == held
        for i in range(N_HOLD):
            assert row[N_HOLD + i] == (("sell", i) in legal)
            may = any(a[0] == "use" and a[1] == i for a in legal)
            assert row[i] <= may
            if i < len(held) and held[i] not in AIMED and held[i] not in USELESS:  # 节制在这个挑战里没有效果，引擎让用，我们只让卖
                assert row[i] == may, (held[i], o["last_used"])
            seen[row[i], may] += 1
    assert seen[True, True] > 50 and seen[False, True] <= 0.1 * seen[True, True]


def test_using_a_card_updates_every_part(net, walks):
    """往后看一步算出来的局面，和引擎真的走一步以后重新编码的一样：牌、槽位、最近用过的、全局输入，估出来的价也一样。
    手牌从 9 张删到 7 张时，往后看的还是宽的版式，重新编码的是窄的，多出来的空格不算。"""
    held = lambda r: sorted(v for v in r.cards[0].tolist() if v != PAD)
    n = 0
    for o, env, a in fights(walks, 4000):
        if a[0] != "use" or a[2] is None or o["blinds"][2] == "bl_final_bell" or None in o["hand"]:
            continue
        key, after = o["consumables"][a[1]][0], env.clone()
        after.step(a)
        raw, true = upload(*digits([o])), upload(*digits([after.observe()]))
        got = apply(raw, torch.tensor([T[key]], device=DEVICE), torch.tensor([AIMS.index(a[2])], device=DEVICE))
        assert held(got) == held(true)
        with torch.no_grad():
            assert torch.allclose(worth(net, got), worth(net, true), atol=1e-4), key
        assert torch.allclose(refreshed(got)[0], refreshed(true)[0], atol=1e-5), key
        slots = lambda r: sorted([round(v, 4) for v in row] for row in refreshed(r)[2][0].tolist() if row[0])
        fool = [row for row in slots(true) if KEYS[int(row[0]) - 1] == "c_fool"]  # 愚者能不能用看刚用过什么，往后看时不管它
        assert (slots(got) == slots(true) or fool) and got.nums[0, LAST_USED] == true.nums[0, LAST_USED]
        n += 1
    assert n > 20


def test_a_wide_hand_that_shrinks(net):
    """油漆刷让手牌有 9 张，倒吊人删掉 2 张剩 7 张：往后看的局面多出几个空格，牌和估价都和重新编码的一样。"""
    env = Env(7_300, {"consumables": ["c_hanged_man"], "vouchers": ["v_paint_brush"]})
    while env.observe()["phase"] != "hand":
        env.step(env.legal_actions()[0])
    o, act = env.observe(), next(a for a in env.legal_actions() if a[0] == "use" and (a[2] or 0).bit_count() == 2)
    env.step(act)
    raw, true = upload(*digits([o])), upload(*digits([env.observe()]))
    got = apply(raw, torch.tensor([T["c_hanged_man"]], device=DEVICE), torch.tensor([AIMS.index(act[2])], device=DEVICE))
    assert len(o["hand"]) == 9 and width(got.cards) > width(true.cards) == 8
    assert sorted(v for v in got.cards[0].tolist() if v != PAD) == sorted(v for v in true.cards[0].tolist() if v != PAD)
    with torch.no_grad():
        assert torch.allclose(worth(net, got), worth(net, true), atol=1e-4)


def test_the_same_card_looks_the_same_in_a_blind_and_in_a_shop(walks):
    """同一套家底，盲注里和店里，槽位里的牌写出来的数一模一样。"""
    n = 0
    for o, _, _ in walks[0]:
        if o["phase"] != "shop" or not o["consumables"]:
            continue
        there = {**o, "phase": "hand", "hand": o["unseen"][:8], "unseen": o["unseen"][8:]}
        raw, visit = upload(*digits([there])), [torch.from_numpy(x).to(DEVICE) for x in (*tally([o], [[None] * 20]), shop_facts([o]))]
        a = tokens(raw.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F)), refreshed(raw)[0])
        b = tokens(visit[4][:, :-1].unflatten(1, (N_HOLD, SLOT_F)), visit[0])
        assert torch.allclose(a, b, atol=1e-5)
        n += 1
    assert n > 20


def test_action_numbers():
    act = torch.tensor([0, N_SUB, 2 * N_SUB, 2 * N_SUB + 2, 2 * N_SUB + 3, 2 * N_SUB + 5, 2 * N_SUB + 6], device=DEVICE)
    kind, sub = what(act)
    assert kind.tolist() == [0, 1, USE, USE + 2, SELL, SELL + 2, 0] and sub.tolist()[-1] == N_SUB
    assert named(torch.arange(8, device=DEVICE)).tolist() == [0, 1, USE, USE + 1, USE + 2, SELL, SELL + 1, SELL + 2]


def test_empty_slots_do_not_matter(net, walks):
    """槽位里的牌换个次序，价值不变；价值也不看“现在用了会怎样”那几列，往后看一步时那几列是空的。"""
    some = [o for o, *_ in fights(walks) if len(o["consumables"]) >= 2][:40]
    flip = [{**o, "consumables": o["consumables"][::-1]} for o in some]
    with torch.no_grad():
        a, b = (decide(pack(upload(*digits(x))), net).value for x in (some, flip))
        c = worth(net, upload(*digits(some)))
    assert torch.allclose(a, b, atol=1e-5)
    known = torch.tensor([None not in o["hand"] for o in some], device=DEVICE)
    assert torch.allclose(a[known], c[known], atol=1e-4)


def test_old_networks_ignore_the_new_parts(walks):
    """旧的一对网络看的局面不带后面三段，动作种数也不变。"""
    torch.manual_seed(1)
    old, obs = PlayNet(goal=8).to(DEVICE), [o for o, *_ in fights(walks) if all(k in T for k, _ in o["consumables"])][:30]
    x = pack(upload(*encoding.digits(obs)))
    assert options(x).shape[1] == 2
    with torch.no_grad():
        assert decide(x, old).joint().shape[1] >= USUAL


def test_crew_plays_the_same_games(net):
    """分给几个进程打，和一个进程逐局打，结果一样。"""
    pick = lambda x, _: net(x).logp.argmax(1)
    play = lambda x, _: decide(x, net).greedy()
    crew, alone = Crew(ONE, 8, 3), Squad([begin(start(i), ONE) for i in range(9)], None, 8)
    crew.start([start(i) for i in range(9)])
    for squad in (crew, alone):
        drive(net, net, squad, pick, play)
    a, b = crew.results(), alone.results()
    crew.close()
    assert a == b


def test_shop_network_ignores_the_slots(walks):
    """合成一个的网络看的商店局面多带一段，旧的商店网络（模仿时的老师）照常看得懂。"""
    torch.manual_seed(2)
    old, obs = ShopNet(goal=8).to(DEVICE), [o for o, *_ in walks[0] if o["phase"] == "shop"][:20]
    slots = [[("leave_shop",) if i == 7 else ("sell", 0) if i == SELL_AT[0] else None for i in range(20)] for _ in obs]
    slots = [[a if a != ("sell", 0) or o["consumables"] else None for a in row] for o, row in zip(obs, slots)]
    x = [torch.from_numpy(v).to(DEVICE) for v in tally(obs, slots)]
    with torch.no_grad():
        assert torch.equal(old(Visit(*x)).logp, old(Stop(*x, torch.from_numpy(shop_facts(obs)).to(DEVICE))).logp)
    assert USE_AT[0] != SELL_AT[0]
