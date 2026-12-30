"""全部动作放开以后（goods 到 FREE）：引擎允许的动作网络都选得到，只少写明的那几样；新选项估得出价；天文台算分和引擎一样；示范只改该改的地方。"""

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training import onelearn, onenet  # noqa: E402
from training.crew import Crew, Squad, begin, drive, priced  # noqa: E402
from training.encoding import DEVICE, N_HOLD, N_SUB, NUMS, OBSERVATORY, PICKS, TICKETS, preview, rules, upload, width  # noqa: E402
from training.onelearn import EYE, NOVEL, OPENED, fight_lesson, fresh, main_stars, offered, shop_lesson, unseen  # noqa: E402
from training.onenet import OneNet, digits, what  # noqa: E402
from training.pool import scope_start  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.runner import FREE, HANDY, PLANET_HAND, Game, Stock  # noqa: E402
from training.shopnet import (  # noqa: E402
    BIGGER, BUY_AT, FULL_DECK, GAIN_COL, PENDING, POINTLESS, PRICE_COL, SELL_AT, TICKET_AT, TICKET_COLS, USE_AT, choices, tally,
)
from training.spectral import CHOSEN, GROW  # noqa: E402
from training.studies import confirm_plans  # noqa: E402
from training.tarot import AIMED, USELESS, decide, pack  # noqa: E402

KIT = ["c_justice", "c_death", "c_fool", "c_hermit", "c_emperor", "c_high_priestess", "c_star", "c_saturn", "c_jupiter", "c_hanged_man", "c_temperance"]
SETS = (["v_crystal_ball", "v_omen_globe"], ["v_magic_trick", "v_illusion"], ["v_telescope", OBSERVATORY], ["v_directors_cut"], ["v_crystal_ball", "v_magic_trick", "v_telescope", OBSERVATORY], [])


def start(i):
    """第 i 局：目标分调低，乱打也走得远；开局就有不同的优惠券和消耗牌。"""
    vouchers = SETS[i % len(SETS)]
    held = [KIT[(i + k * 4) % len(KIT)] for k in range(2 + ("v_crystal_ball" in vouchers))]
    return 7_900 + i, {"dollars": 70, "vouchers": vouchers, "consumables": held}, 0.02, 0, OPENED


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    net = OneNet(d=32, hidden=64, z=48, head=32).to(DEVICE)
    with torch.no_grad():
        net.far.worth.copy_(torch.from_numpy(worths("last", 8)))
        for p in net.parameters():
            p.add_((torch.randn(p.shape) * 0.05).to(p))
    return net


@pytest.fixture(scope="module")
def walks(net):
    """按概率乱打几局，每个不在出牌的决定都记下观察、环境副本和给网络的选项。"""
    out, luck = [], torch.Generator().manual_seed(3)

    class Spy(Game):
        def _advance(self):
            super()._advance()
            if self.obs:
                out.append((self.obs, self.env.clone()))

    squad = Squad([Spy(Env(*start(i)[:3]), None, goods=OPENED) for i in range(36)], None, 8)
    draw = lambda logp: torch.multinomial(logp.exp().cpu(), 1, generator=luck)[:, 0].to(DEVICE)
    drive(net, net, squad, lambda x, _: draw(net(x).logp), lambda x, _: what(draw(decide(x, net).joint())), 0.05)
    assert not any(g.obs for g in squad.games.values())
    return out


def seen_by(obs, slots):
    """这些局面写成网络的输入。"""
    return onenet.Stop(*(torch.from_numpy(x).to(DEVICE) for x in (*tally(obs, slots), onenet.shop_facts(obs))))


def excused(a, o):
    """引擎允许、网络却没有的动作，是不是写明了的那几样。"""
    size, i = sum(len(o[zone]) for zone in ("hand", "unseen", "discard")), a[1] if len(a) > 1 else None
    if a[0] in ("buy_card", "buy_and_use", "pick", "use"):
        key = o["consumables"][i][0] if a[0] == "use" else o["pack"][i] if a[0] == "pick" else o["shop"][i][0]
        return key in POINTLESS or a[0] != "use" and size + (1 if isinstance(key, tuple) else GROW.get(key, 0)) > FULL_DECK
    if a[0] == "buy_voucher":
        return o["shop_vouchers"][i][0] in (*POINTLESS, *BIGGER) or len(o["shop_vouchers"]) > len(TICKET_AT)
    return a[0] == "open_pack" and size >= FULL_DECK or a[0] == "skip_blind" and "tag_juggle" in o["skip_tags"]


def test_every_legal_action_is_offered(walks):
    """盲注外面：引擎允许的每一种动作都占着一格，反过来每一格都是引擎允许的；两张优惠券、三张塔罗牌没有任何效果，不给。"""
    seen, left = Counter(), Counter()
    for o, env in walks:
        if o["phase"] == "hand":
            continue
        legal, row = env.legal_actions(), choices(o, env, OPENED, PENDING)
        mine, all_ = {a[:2] for a in row if a}, {a[:2] for a in legal}
        assert mine <= all_ and len(mine) == sum(a is not None for a in row)
        for a in all_ - mine:
            assert excused(a, o), (o["phase"], a, o["consumables"], o["pack"])
            left[a[0]] += 1
        for a in mine:
            what_ = o["consumables"][a[1]][0] if a[0] in ("use", "sell") else ""
            seen[o["phase"], a[0], "planet" if what_ in PLANET_HAND else "aimed" if what_ in AIMED else "free" if what_ else ""] += 1
            if a[0] in ("buy_card", "buy_voucher"):
                item = o["shop"][a[1]][0] if a[0] == "buy_card" else o["shop_vouchers"][a[1]][0]
                seen["card" if isinstance(item, tuple) else "planet" if item in PLANET_HAND else item] += 1
    must = [(p, "sell", "aimed") for p in ("shop", "blind_select", "planet_pack", "tarot_pack", "spectral_pack", "standard_pack")]
    must += [("blind_select", "use", "planet"), ("planet_pack", "skip_pack", ""), ("planet_pack", "use", "free"), ("tarot_pack", "use", "aimed"), ("blind_select", "reroll_boss", ""), "card", "planet"]
    assert all(seen[k] for k in must), {k: seen[k] for k in must}
    assert left["buy_card"] and left["use"] and set(left) <= {"buy_card", "buy_and_use", "pick", "use", "buy_voucher", "open_pack"}


def test_every_legal_action_in_a_blind(net, walks):
    """盲注里面：出牌、弃牌的每一种选法，槽位里每张牌的用掉、卖掉，都和引擎一样；没有效果的塔罗牌只能卖，要选目标的牌在“全部牌都已经是那样”时不给。"""
    some = [x for x in walks if x[0]["phase"] == "hand" and len(x[0]["hand"]) <= 8 and x[0]["blinds"][2] != "bl_serpent"][::7][:150]
    assert len(some) > 100
    joint = decide(pack(upload(*digits([o for o, _ in some]))), net).joint() > -50
    for (o, env), row in zip(some, joint.tolist()):
        legal, held = env.legal_actions(), [k for k, _ in o["consumables"]]
        for k, name in enumerate(("play", "discard")):
            assert {PICKS[i] for i in range(N_SUB) if row[k * N_SUB + i]} == {a[1] for a in legal if a[0] == name}
        for i in range(N_HOLD):
            assert row[2 * N_SUB + N_HOLD + i] == (("sell", i) in legal)
            may = any(a[0] == "use" and a[1] == i for a in legal)
            assert row[2 * N_SUB + i] == may or may and (held[i] in USELESS or held[i] in AIMED)


def test_what_was_opened_is_recognised(walks):
    """fresh 从输入里认出来的新选项，和放开前后各列一遍、相减得到的一样。"""
    before, n = Stock(HANDY, one=True), 0
    some = [x for x in walks if x[0]["phase"] != "hand"]
    now = [choices(o, env, OPENED, PENDING) for o, env in some]
    new = fresh(seen_by([o for o, _ in some], now)).tolist()
    for (o, env), row, mark in zip(some, now, new):
        old = [a for a in choices(o, env, before, PENDING) if a]  # 同时摆着两张优惠券时，格子的次序会错开，所以比动作，不比格子
        assert [a is not None and a not in old for a in row] == mark, (o["phase"], row, old)
        assert set(old) <= set(row)
        n += sum(mark)
    assert n > 300


def test_observatory_scores_like_the_engine():
    """天文台：槽位里留着几张同花、顺子的星球牌，每种出法预计的得分都和引擎真的打出来的一样。没有天文台时留着不算。"""
    more = 0
    for i in range(24):
        held, eye = [["c_saturn"] * 3, ["c_jupiter", "c_jupiter", "c_mercury"], ["c_pluto", "c_mercury", "c_death"]][i % 3], i % 4 != 3
        env = Env(8_300 + i, {"vouchers": ["v_crystal_ball", "v_telescope"] + [OBSERVATORY] * eye, "consumables": held, "levels": {"Straight": 5, "Flush": 4}, "ante": 3 + i % 5})
        while env.observe()["phase"] != "hand":
            env.step(("play_blind",))
        o = env.observe()
        if None in o["hand"] or o["blinds"][2] == "bl_hook":
            continue
        raw = upload(*digits([o]))
        seen = preview(raw.cards[:, : width(raw.cards)], raw.nums[:, NUMS.index("n_hand")], rules(raw))
        for k in range(0, 218, 5):
            if PICKS[k] >= 1 << len(o["hand"]):
                continue
            after = env.clone()
            got = next(e[4] for e in after.step(("play", PICKS[k]))[2] if e[0] == "hand_scored")
            assert seen.mean[0, k].item() == pytest.approx(got, rel=1e-5), (held, eye, PICKS[k])
            more += eye and rules(raw).times[0, seen.kind[0, k]].item() > 1
    assert more > 50


def test_mixed_packs_and_shelf_cards_are_priced(net):
    """买了预兆球，塔罗包里混着幻灵牌：两种牌都挑得出目标、估得出价。买了魔术，货架上的游戏牌也估得出价。"""
    found = Counter()
    squad = Squad([begin(start(i), OPENED) for i in (0, 1, 4, 6, 7, 10, 12, 13, 18, 19, 24, 25)], None, 8)
    for _ in range(400):
        now = squad.look()
        if now is None or found["mixed"] > 3 and found["shelf"] > 3:
            break
        x, aim = priced(net, now)
        for j, (_, g) in enumerate(squad.shops):
            o, row = g.obs, squad.slots[j]
            if o["phase"] == "tarot_pack" and any(k in CHOSEN for k in o["pack"]) and any(k in AIMED for k in o["pack"]):
                for i, k in enumerate(o["pack"]):
                    if k in CHOSEN or k in AIMED:
                        assert x.valid[j, i].item() == (aim[j, i].item() >= 0) or row[i] is None
                        found["mixed"] += x.valid[j, i].item() and abs(x.item[j, i, GAIN_COL].item()) > 0
            if o["phase"] == "shop":
                for i, (k, _) in enumerate(o["shop"]):
                    if isinstance(k, tuple) and row[BUY_AT[i]]:
                        assert x.item[j, BUY_AT[i], PRICE_COL] != 0 and x.item[j, BUY_AT[i], GAIN_COL] == 0 and aim[j, BUY_AT[i]] == -1
                        found["shelf"] += 1
        shops = []
        for j, (_, g) in enumerate(squad.shops):  # 有卡包先开塔罗包，再走人
            row, can = squad.slots[j], x.valid[j].tolist()
            packs = [k for k, a in enumerate(row) if a and a[0] == "open_pack" and "arcana" in g.obs["shop_packs"][a[1]][0]]
            k = packs[0] if packs else next(k for k, a in enumerate(row) if a and can[k] and a[0] in ("skip_pack", "leave_shop", "play_blind"))
            shops.append((k, aim[j, k].item()))
        hands = [(0, int(torch.nonzero(row)[-1])) for row in decide(pack(upload(*now.raw)), net).joint()[:, :N_SUB] > -50] if len(now.hands) else []
        squad.act(shops, hands)
    assert found["mixed"] > 3 and found["shelf"] > 3, found


def test_crew_plays_the_same_games(net):
    """放开以后，分给几个进程打和一个进程逐局打，结果一样。"""
    crew, alone = Crew(OPENED, 8, 3), Squad([begin(start(i), OPENED) for i in range(9)], None, 8)
    crew.start([start(i) for i in range(9)])
    for squad in (crew, alone):
        drive(net, net, squad, lambda x, _: net(x).logp.argmax(1), lambda x, _: decide(x, net).greedy())
    a, b = crew.results(), alone.results()
    crew.close()
    assert a == b


def test_columns_never_seen_start_at_zero():
    """以前不让买的几张优惠券，输入那一列的权重清成 0：有没有它们，网络的回答一样；别的列不动。"""
    torch.manual_seed(0)
    net = OneNet(d=16, hidden=16, z=16, head=16).to(DEVICE)
    old = {k: v.clone() for k, v in net.state_dict().items()}
    unseen(net)
    changed = {k: (old[k] != v).any(0).sum().item() for k, v in net.state_dict().items() if not torch.equal(old[k], v)}
    assert changed == {"trunk.0.weight": len(NOVEL), "item.0.weight": len(NOVEL)}
    with torch.no_grad():
        glob = torch.randn(4, net.trunk[0].in_features, device=DEVICE)
        more = glob.clone()
        more[:, 10 * 16 + EYE] += 1
        assert torch.equal(net.trunk[0](glob), net.trunk[0](more))


def test_opening_leaves_the_blinds_alone():
    """放开动作时照着学，只动货架、槽位的打分和从没出现过的几列：学几步以后，出哪几张、怎么估价的参数一个数都没变。"""
    torch.manual_seed(0)
    net = unseen(OneNet(d=16, hidden=16, z=16, head=16).to(DEVICE))
    old = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.Adam(onelearn.loosened(net), lr=0.01)
    for _ in range(3):
        opt.zero_grad()
        sum((p**2).sum() + p.sum() for p in net.parameters()).backward()
        opt.step()
    now = net.state_dict()
    assert {k.split(".")[0] for k in old if not torch.equal(old[k], now[k])} == {"trunk", "item", "pick", "keep"}
    moved = (old["trunk.0.weight"] != now["trunk.0.weight"]).any(0).nonzero()[:, 0].tolist()
    assert len(moved) == len(NOVEL) and 10 * 16 + EYE in moved
    assert all(torch.equal(old[k], now[k]) for k in old if k.startswith("trunk") and k != "trunk.0.weight")


def test_the_lesson_only_touches_what_it_should(net, walks):
    """示范：旧选项之间比例不变，新选项一共占 NEW；有天文台、主力牌型升到 4 级以后，主力星球买来留着占八成，槽位里的不用不卖。"""
    some = [x for x in walks if x[0]["phase"] != "hand"][::5][:400]
    for eye in (False, True):
        obs = [{**o, "vouchers": [*(v for v in o["vouchers"] if v != OBSERVATORY), *([OBSERVATORY] if eye else [])], "levels": {**dict.fromkeys(o["levels"], 2), "Straight": 6}} for o, _ in some]
        rows = [choices(o, env, OPENED, PENDING) for o, (_, env) in zip(obs, some)]
        x = seen_by(obs, rows)
        new = fresh(x)
        with torch.no_grad():
            logp = net(x._replace(valid=x.valid & ~new, item=x.item * ~new[..., None])).logp
        want = shop_lesson(x, logp, new)
        assert torch.allclose(want.sum(1), torch.ones(len(obs), device=DEVICE), atol=1e-4) and not (want[~x.valid] > 0).any()
        told, kept = Counter(), 0
        for i, (o, row) in enumerate(zip(obs, rows)):
            star = lambda a: a and (o["shop"][a[1]][0] if a[0] == "buy_card" else o["consumables"][a[1]][0] if a[0] in ("use", "sell") else "") == "c_saturn"
            ticket = any(a and a[0] == "buy_voucher" and o["shop_vouchers"][a[1]][0] == OBSERVATORY for a in row)
            hold, mine = [k for k, a in enumerate(row) if a and a[0] == "buy_card" and star(a)], [k for k in (*USE_AT, *SELL_AT) if star(row[k])]
            if eye and hold and not ticket:
                assert want[i, hold].sum().item() == pytest.approx(onelearn.KEEP, abs=0.01)
                kept += 1
            if eye and mine:
                assert want[i, mine].sum() <= onelearn.HELD_BACK + 1e-4
                told["mine"] += 1
            if not eye and new[i].any() and not ticket:
                assert want[i, new[i]].sum().item() == pytest.approx(onelearn.NEW, abs=1e-3)
                assert torch.allclose(want[i, ~new[i]] / (1 - onelearn.NEW), logp[i, ~new[i]].exp().float(), atol=1e-4)
                told["new"] += 1
        assert told["mine"] > 5 and kept > 5 if eye else told["new"] > 100


def test_planets_stay_in_the_slots_during_a_blind(net):
    """盲注里的示范：有天文台、主力是 5 级顺子时，槽位里的土星不用不卖，水星照旧；没有天文台时一点不改。"""
    for eye in (False, True):
        env = Env(8_400, {"vouchers": ["v_crystal_ball", "v_telescope"] + [OBSERVATORY] * eye, "consumables": ["c_saturn", "c_mercury", "c_saturn"], "levels": {"Straight": 5}})
        env.step(("play_blind",))
        x = pack(upload(*digits([env.observe()])))
        logp = decide(x, net).joint()
        want, was = fight_lesson(main_stars(x)[0], logp)[0], logp.exp()[0].float()
        stars = [2 * N_SUB + k for k in (0, 2, N_HOLD, N_HOLD + 2)]
        assert want.sum().item() == pytest.approx(1, abs=1e-4)
        if eye:
            assert want[stars].sum().item() == pytest.approx(onelearn.HELD_BACK, abs=1e-4) and want[2 * N_SUB + 1] > was[2 * N_SUB + 1]
        else:
            assert torch.allclose(want, was)


def test_practice_starts_with_an_observatory():
    """天文台练习局：两张优惠券都有，槽位里是 0 张到放满的主力星球，别的照旧；引擎认这样的开局。"""
    env, rng, seen = Env(8_500, {"levels": {"Flush": 5, "Straight": 5}, "consumables": ["c_death"], "dollars": 33, "ante": 4}), np.random.default_rng(0), Counter()
    env.step(("play_blind",))
    env.step(("play", 1))
    o = env.observe()
    for _ in range(60):
        s = scope_start(o, rng)
        new = Env(1, s).observe()
        held = [k for k, _ in new["consumables"]]
        n = held.count("c_saturn") + held.count("c_jupiter")
        assert {"v_telescope", OBSERVATORY} <= set(new["vouchers"]) and new["dollars"] == 33 and new["ante"] == 4
        assert n + held.count("c_death") == len(held) <= new["consumable_slots"]
        seen[n] += 1
    assert set(seen) == {0, 1, 2}


def test_offered_swaps_the_voucher_for_an_observatory(walks):
    """示范买天文台的教材：只抄有望远镜、店里摆着买得起的优惠券的局面，只把那张券换成天文台，别的一列不变。"""
    some = [(o, choices(o, e, OPENED)) for o, e in walks if o["phase"] == "shop"][::3][:200]
    slots, eye = [row for _, row in some], TICKET_COLS.start + TICKETS.index(OBSERVATORY)
    has = [k for k, row in enumerate(slots) if any(row[at] for at in TICKET_AT)]
    assert 20 < len(has) < len(slots)
    for owned in ([], ["v_telescope"], ["v_telescope", OBSERVATORY]):
        x = seen_by([{**o, "vouchers": owned} for o, _ in some], slots)
        y = offered(x)
        assert len(y.glob) == (len(has) if owned == ["v_telescope"] else 0)
        for j, k in enumerate(has if len(y.glob) else ()):
            at = next(at for at in TICKET_AT if slots[k][at])
            assert all(torch.equal(a[j], b[k]) for a, b in zip(y, x) if a is not y.item)
            assert y.item[j, at, TICKET_COLS].sum() == 1 and y.item[j, at, eye] == 1
            same = x.item[k].clone()
            same[at, TICKET_COLS] = y.item[j, at, TICKET_COLS]
            assert torch.equal(y.item[j], same)


def test_exams_keep_everything_open(net, monkeypatch):
    """考试时商店开放到哪一档，要和训练时一样。以前考试默认最多到上一档：新动作全被关掉，还把“出牌和商店是同一个网络”这件事丢了。"""
    seen = []

    class Spy(Crew):
        def start(self, starts):
            seen.extend(x[4] for x in starts)
            return super().start(starts)

    monkeypatch.setattr(confirm_plans, "goods", lambda run: OPENED)
    monkeypatch.setattr(confirm_plans, "Crew", Spy)
    logs, stage, _ = confirm_plans.play_out("", 0, [7_900, 7_901, 7_902], workers=1, nets=(net, net))
    assert len(logs) == len(stage) == 3 and all(logs)
    assert all(x == FREE and x.one for x in seen) and len(seen) == 3
