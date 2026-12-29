"""标准包和蜡封的数据约定：网络看到的蓝封、紫封、金封和引擎给的一致，标准包的选项完整合法，随机牌组能开局，统计对得上。"""

import json
import random
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env  # noqa: E402

from training import joint, splits  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.decks import PLAIN, altered, of_rank, random_start  # noqa: E402
from training.encoding import BOSS, CARDS, CODE, DEVICE, HIDDEN, MARKS, MASKS, N_DECK, N_SUB, PAD, SLOTS, TAROTS, TRIMS, encode, features  # noqa: E402
from training.tarot import AIMED, EFFECT  # noqa: E402
from training.studies.gifts import holding  # noqa: E402
from training.studies.forks import another  # noqa: E402
from training.studies.journey import GROUPS, RAISED, added, fate, fortunes, journey, ledger, onto, overview, raised, supply, tale  # noqa: E402
from training.models import PlayNet, adopt  # noqa: E402
from training.replay import TRIM, full_card, play, show  # noqa: E402
from training.runner import PLANET_HAND, Game, play_all  # noqa: E402
from training.shopnet import AIM_COLS, FRESH, FULL_DECK, GHOST_GLOB_F, GHOST_ITEM_F, LATE_GLOB_F, MID_GLOB_F, MID_ITEM_F, N_PICKS, PRICE_COL, STANDARD, ShopNet, choices, shopping, visit  # noqa: E402

BLUE, PURPLE, CASH = 52, 53, 54  # 候选特征里加标准包时加的三列


def sealed_deck(rng, without=()):
    """六成的牌有蜡封，三成有强化。"""
    pick = lambda xs, p: rng.choice([x for x in xs if x not in without]) if rng.random() < p else None
    return [(s, r, pick(ENHANCEMENTS, 0.3), pick(EDITIONS, 0.1), pick(SEALS, 0.6)) for s in SUITS for r in range(2, 15)]


def test_seals_pay_what_the_input_says():
    """过关时留住几张蓝封给几张星球牌、弃掉几张紫封给几张塔罗牌、金封和黄金牌给几元，都和引擎实际给的相同。槽位不够时按放得下的算。"""
    rng, made, tarots, cash = random.Random(0), Counter(), Counter(), Counter()
    for seed in range(120):
        env = Env(seed, {"deck": sealed_deck(rng, ("m_lucky",)), "levels": {"High Card": 30, "Pair": 30}, "consumables": rng.sample(AIMED, seed % 3)})
        env.step(("play_blind",))
        o = env.observe()
        x, room = features(encode([o])), o["consumable_slots"] - len(o["consumables"])
        for sub in rng.sample(range(N_SUB), 6):
            for kind, name in ((0, "play"), (1, "discard")):
                e = env.clone()
                events = e.step((name, MASKS[sub]))[2]
                planets = sum(ev[0] == "consumable_created" and ev[1] in PLANET_HAND for ev in events)
                given = sum(ev[0] == "consumable_created" and ev[1] in TAROTS for ev in events)
                won = [ev for ev in events if ev[0] == "blind_defeated"]
                row = x.cand[0, kind, sub]
                if won:
                    assert planets == round(row[BLUE].item() * 2) <= room
                    made[planets] += 1
                assert given == (round(row[PURPLE].item() * 2) if kind else 0) <= room
                tarots[given] += kind
                if not kind:
                    gained = e.observe()["dollars"] - o["dollars"] - (won[0][2] if won else 0)
                    assert gained == round(row[CASH].item() * 10)
                    cash[gained] += 1
    assert {0, 1, 2} <= set(made) and {0, 1, 2} <= set(tarots) and len(cash) > 4


def test_digging_for_blue_seals_shows_in_the_input():
    """没过关的动作按补牌的平均数估计手里会有几张蓝封：弃得越多，找到的机会越大；要弃掉的蓝封不算。"""
    env = Env(5, {"deck": altered(of_rank(2), seal="Blue")})
    env.step(("play_blind",))
    o = env.observe()
    x = features(encode([o]))
    left, here = (sum(c[4] == "Blue" for c in o[zone]) for zone in ("unseen", "hand"))
    for sub, mask in enumerate(MASKS):
        gone = sum(o["hand"][i][4] == "Blue" for i in range(8) if mask >> i & 1)
        want = min(here - gone + mask.bit_count() * left / 44, 2) / 2
        assert x.cand[0, 1, sub, BLUE].item() == pytest.approx(want, abs=1e-3)


@pytest.fixture(scope="module")
def visits():
    """有钱的局随机逛店，能开标准包就常开。返回 [(环境副本, 观察)]。"""
    rng, seen = random.Random(3), []

    def shop(obs, envs):
        seen.extend((e.clone(), o) for o, e in zip(obs, envs))
        rows = [[a for a in choices(o, e, 2) if a] for o, e in zip(obs, envs)]
        packs = [[a for a in row if a[0] == "open_pack" and o["shop_packs"][a[1]][0] in STANDARD] for o, row in zip(obs, rows)]
        return [rng.choice(p) if p and rng.random() < 0.7 else rng.choice([a for a in row if a[0] != "use" or a[2] is not None] or row) for p, row in zip(packs, rows)]

    for _ in play_all([Game(Env(r, {"dollars": 60}), None) for r in splits.DIAGNOSTICS[:120]], chase, "ante2", shop):
        pass
    assert sum(o["phase"] == "standard_pack" for _, o in seen) > 60
    return seen


def test_standard_packs_can_be_opened_and_picked(visits):
    """开放到标准包时，每个标准包都能开，包里每张都能拿、也能不要；没开放时一个都看不到。牌组太大时不再加牌。"""
    small = 0
    for env, o in visits:
        legal, mine, before = set(env.legal_actions()), [a for a in choices(o, env, 2) if a], [a for a in choices(o, env, 1) if a]
        if o["phase"] == "standard_pack":
            assert set(mine) == {a for a in legal if a[0] not in ("use", "sell")} == {("skip_pack",)} | {("pick", i, None) for i in range(len(o["pack"]))}
            small += 1
        elif o["phase"] == "shop":
            packs = {a for a in legal if a[0] == "open_pack" and o["shop_packs"][a[1]][0] in STANDARD}
            assert packs <= set(mine) and set(mine) - packs == set(before)
    assert small
    huge = Env(1, {"deck": [*PLAIN, *PLAIN[: FULL_DECK - 52]], "dollars": 50})
    assert FULL_DECK == len(huge.observe()["unseen"])
    o = {**next(o for _, o in visits if o["phase"] == "standard_pack"), "unseen": huge.observe()["unseen"], "hand": [], "discard": []}
    assert [a for a in choices(o, huge, 2) if a] == [("skip_pack",)]


def test_biggest_deck_fits():
    """牌组加到上限、The House 又把整手都盖住时，没见过的牌最多，也看得下。"""
    env = Env(1, {"deck": [*PLAIN, *PLAIN[: FULL_DECK - 52]], "levels": {h: 40 for h in HANDS}})
    game = Game(env)
    while game.obs["next_blind"] != "Boss":
        before = game.obs["next_blind"]
        while game.obs["next_blind"] == before:
            game.play("ante8", 0, features(encode([game.obs])).score.argmax(1).item())
            if game.obs["next_blind"] != before:
                break
        if before == "Small":
            env.set_boss("bl_house")
    o = game.obs
    assert o["hand"] == [None] * 8 and len(o["unseen"]) == FULL_DECK == N_DECK
    assert PlayNet().to(DEVICE)(features(encode([o]))).joint().exp().sum().item() == pytest.approx(1, abs=1e-4)


def test_cards_in_packs_are_described_fully(visits):
    """包里每张牌的点数、强化、版本、蜡封、花色在牌组里排第几、同花色和同点数各有几张，都写进了输入。"""
    packs = [(e, o) for e, o in visits if o["phase"] == "standard_pack"]
    _, x = visit(PlayNet().to(DEVICE), [o for _, o in packs], [e for e, _ in packs], 2)
    marks = Counter()
    assert x.item[:, :3, PRICE_COL].any(1).float().mean() > 0.5 and not x.item[:, 5:, PRICE_COL].any()  # 每张牌还有出牌网络的估价
    for (_, o), rows in zip(packs, x.item.cpu().numpy()):
        deck = [c for zone in ("hand", "unseen", "discard") for c in o[zone] if c]
        plain = [c for c in deck if c[2] != "m_stone"]
        suits = [sum(c[0] == s for c in plain) for s in SUITS]
        order = sorted(range(4), key=lambda i: (-suits[i], i))
        for card, row in zip(o["pack"], rows):
            new, stone = row[MID_ITEM_F:GHOST_ITEM_F], card[2] == "m_stone"
            assert row[FRESH] == 1 and new[:2].tolist() == [0, 1]
            rank, enh, ed, seal, place, counts, aim = np.split(new[2:-1], np.cumsum([13, len(ENHANCEMENTS), len(EDITIONS), len(SEALS), 4, 2]))
            assert not aim.any()
            names = lambda one_hot, keys: [k for k, on in zip(keys, one_hot) if on]
            assert names(rank, range(2, 15)) == ([] if stone else [card[1]])
            assert [names(v, keys) for v, keys in ((enh, ENHANCEMENTS), (ed, EDITIONS), (seal, SEALS))] == [[c] if c else [] for c in card[2:5]]
            if not stone:
                suit = SUITS.index(card[0])
                assert names(place, range(4)) == [order.index(suit)]
                assert counts.tolist() == pytest.approx([suits[suit] / 13 - 1, sum(c[1] == card[1] for c in plain) / 4 - 1], abs=1e-6)
            else:
                assert not place.any() and not counts.any()
            marks.update(card[2:5])
        assert not rows[N_PICKS][MID_ITEM_F:].any() and rows[N_PICKS][FRESH] == 1  # “不要了”没有牌的描述
    assert marks["Blue"] and marks["m_glass"]
    some = [o for _, o in packs][:20]
    trims = visit(PlayNet().to(DEVICE), some, [e for e, _ in packs][:20], 2)[1].glob[:, MID_GLOB_F + 1 : LATE_GLOB_F]
    want = [[sum(c[i] == k for zone in ("hand", "unseen", "discard") for c in o[zone] if c) / 4 for i, keys in ((3, EDITIONS), (4, SEALS)) for k in keys] for o in some]
    assert np.allclose(trims.cpu(), want)


def test_shop_sees_every_card(visits):
    """商店网络拿到的整副牌：花色按张数重新编号，其余不变；换花色的塔罗牌、Boss 点名的花色用同一套编号。"""
    some = [v for v in visits if v[1]["phase"] == "shop"][:200]
    slots, x = visit(None, [o for _, o in some], [e for e, _ in some], 2)
    named = aimed = 0
    for (_, o), row, cards, item, glob in zip(some, slots, x.cards.tolist(), x.item, x.glob[:, LATE_GLOB_F:GHOST_GLOB_F].tolist()):
        deck = o["unseen"]
        count = Counter(c[0] for c in deck if c[2] != "m_stone")
        order = sorted(SUITS, key=lambda s: (-count[s], SUITS.index(s)))
        assert sorted(cards) == sorted([CODE[(SUITS[order.index(c[0])], *c[1:])] for c in deck] + [PAD] * (N_DECK - len(deck)))
        suit = BOSS[o["blinds"][2]][1]
        assert glob == [float(suit >= 0 and order[k] == SUITS[suit]) for k in range(4)]
        named += suit >= 0
        for a, cell in zip(row, item.tolist()):
            key = o["shop"][a[1]][0] if a and a[0] == "buy_card" else None
            if key in EFFECT and EFFECT[key][0] == "suit":
                assert cell[AIM_COLS] == [float(order[k] == SUITS[EFFECT[key][1]]) for k in range(4)]
                aimed += 1
    assert named > 10 and aimed > 10


def test_old_policies_keep_their_odds(visits):
    """塔罗牌阶段的策略装进来后：原有选项之间的比例不变，开标准包、拿牌、不要都有机会被试到。"""
    torch.manual_seed(1)
    first = ShopNet().to(DEVICE)
    torch.nn.init.normal_(first.score[-1].weight, std=0.3)
    old = {k: v.clone() for k, v in first.state_dict().items()}
    cut = MID_GLOB_F + 1 + 4 * first.d
    old["item.0.weight"], old["trunk.0.weight"] = old["item.0.weight"][:, :MID_ITEM_F], old["trunk.0.weight"][:, :cut]
    net = adopt(ShopNet().to(DEVICE), old)
    for phase in ("shop", "standard_pack"):
        some = [v for v in visits if v[1]["phase"] == phase][:300]
        slots, x = visit(PlayNet().to(DEVICE), [o for _, o in some], [e for e, _ in some], 2)
        p = net(x).logp
        assert torch.allclose(p.exp().sum(1), torch.ones(len(p), device=DEVICE), atol=1e-5)
        if phase == "shop":
            _, y = visit(None, [o for _, o in some], [e for e, _ in some], 1)
            extra = x.valid & ~y.valid
            assert extra.any() and p.exp()[extra].min() > 0.03
            assert torch.allclose(p.masked_fill(~y.valid, -1e9).log_softmax(1).exp(), net(y).logp.exp(), atol=1e-5)
        else:
            assert p.exp()[x.valid].min() > 0.05


def test_old_play_policy_ignores_the_new_columns():
    """旧的出牌策略装进来后，新加的列权重是 0，输出不受它们影响。"""
    rng = random.Random(2)
    torch.manual_seed(0)
    first = PlayNet().to(DEVICE)
    old = {k: v.clone() for k, v in first.state_dict().items()}
    old["trunk.0.weight"], old["feat.weight"] = old["trunk.0.weight"][:, : -len(EDITIONS) - len(SEALS) - 1], old["feat.weight"][:, :BLUE]
    net, obs = adopt(PlayNet().to(DEVICE), old), []
    for i in range(40):
        env = Env(i, {"deck": sealed_deck(rng)})
        env.step(("play_blind",))
        obs.append(env.observe())
    x = features(encode(obs))
    blank = x._replace(cand=x.cand.clone(), glob=x.glob.clone())
    assert x.cand[..., BLUE:].any() and x.glob[:, -8:].any()
    blank.cand[..., BLUE:], blank.glob[:, -8:] = 0, 0
    assert net(x).joint().equal(net(blank).joint())


def test_cards_say_where_a_mark_sits():
    """强化、版本、蜡封 × 点数的两组输入：好凑顺子的点数是正的，2 是负的；没有强化的牌、石头牌、暗牌都是 0。"""
    n = len(ENHANCEMENTS) + len(EDITIONS) + len(SEALS)
    marks, runs, high = CARDS[:, MARKS.start : TRIMS.stop], CARDS[:, TRIMS.stop + 1 : TRIMS.stop + 1 + n], CARDS[:, TRIMS.stop + 1 + n :]
    row = lambda rank, enhancement=None, edition=None, seal=None: CODE[("Hearts", rank, enhancement, edition, seal, False, False)]
    assert runs.shape == high.shape == marks.shape and (runs[marks == 0] == 0).all() and (high[marks == 0] == 0).all()
    total = lambda table, *card: table[row(*card)].sum().item()
    assert total(runs, 8, "m_glass") > 0 > total(runs, 2, "m_glass") and total(runs, 13, "m_glass") == total(runs, 2, "m_glass")  # 2 和 K 都只能凑进两种顺子
    assert total(high, 14, "m_glass") > total(high, 8, "m_glass") > 0 > total(high, 2, "m_glass")
    assert abs(total(runs, 8, "m_glass", "foil", "Blue") - 3 * total(runs, 8, "m_glass")) < 1e-6  # 叠几种就有几份
    assert not runs[row(8, "m_stone", None, "Blue")].any() and not runs[HIDDEN].any() and CARDS[HIDDEN].nonzero()[:, 0].tolist() == [TRIMS.stop]


def test_random_decks():
    """随机牌组都能开局，张数不超过网络看得下的；同样的随机数得到同样的牌组；各种方向都会出现，也有几乎没改的。"""
    starts = [random_start(np.random.default_rng(i)) for i in range(400)]
    assert starts[:20] == [random_start(np.random.default_rng(i)) for i in range(20)]
    for i, s in enumerate(starts):
        assert 38 <= len(s["deck"]) <= 52 and s.get("dollars", 4) >= 4
        assert sorted(c[:5] for c in Env(i, s).observe()["unseen"]) == sorted(s["deck"]) if all(None not in c for c in s["deck"]) else len(Env(i, s).observe()["unseen"]) == len(s["deck"])
    has = lambda f: sum(any(f(c) for c in s["deck"]) for s in starts)
    most = lambda i: [max(Counter(c[i] for c in s["deck"]).values()) for s in starts]
    assert has(lambda c: c[4] == "Blue") > 80 and has(lambda c: c[2]) > 50 and has(lambda c: c[3]) > 50 and max(most(0)) > 30 and max(most(1)) > 8
    assert sum(sum(a != b for a, b in zip(s["deck"], PLAIN)) <= 3 for s in starts if len(s["deck"]) == 52) > 40


def test_holding_rule_keeps_blue_seals():
    """手写的“留蓝封”规则：动作都合法，过关时留住的蓝封比不用规则时多。"""
    start = {"deck": altered(of_rank(2, 3), seal="Blue")}

    def kept(choose):
        games, blue, won = [Game(Env(r, start)) for r in splits.DIAGNOSTICS[:80]], 0, 0
        for _, before, kind, sub, cleared in play_all(games, choose, "ante"):
            if cleared:
                blue += min(2, sum(c[4] == "Blue" and not c[6] for i, c in enumerate(before["hand"]) if c and not MASKS[sub] >> i & 1))
                won += 1
        return blue / won

    assert kept(holding(chase)) > kept(chase) + 0.3


def test_journey_counts_cards_and_seals():
    """按底注的统计：标准包加进来的牌、蓝封给的星球牌、每一次升级的来源，都和动作记录、引擎事件对得上。"""
    torch.manual_seed(4)
    play_net, shop_net = PlayNet().to(DEVICE), ShopNet().to(DEVICE)
    with torch.no_grad():
        shop_net.start[3] = -9.0  # 拆开的包总要拿一张
    roots = splits.DIAGNOSTICS[:80]
    logs, stage = play(roots, chase, None, "ante3", shop=shopping(shop_net, play_net, 2))
    n, again = journey(roots, logs)
    assert (stage == again).all()
    total = lambda *k: sum(v for key, v in n.items() if key[1:] == k)
    picked, blue, up = 0, 0, 0
    for root, log in zip(roots, logs):
        env = Env(root)
        for a in log:
            o, events = env.observe(), env.step(a)[2]
            picked += a[0] == "pick" and o["phase"] == "standard_pack"
            blue += sum(e[0] == "consumable_created" for e in events) * (a[0] == "play")
            up += sum(e[0] == "level_changed" for e in events) * (a[0] != "play")
    assert picked == total("added") > 0 and blue == sum(total(s, "blue made") for s in SLOTS)
    assert all(total(s, "blue there") >= total(s, "blue held") >= total(s, "blue made") for s in SLOTS)
    assert up == sum(total("raised", k) for k in RAISED) and total("buy", "standard") == sum(a[0] == "open_pack" for log in logs for a in log) - total("buy", "celestial") - total("buy", "arcana") > 0
    for some in (list(GROUPS)[:3], list(GROUPS)[3:]):  # 每局按开打时有几张蓝封、几张强牌分类，不漏也不重
        got = [fate(n, 1, g) for g in some]
        assert [g[0] for g in got] == [len(roots), 0, 0] and got[0][1] == (stage // 3).mean() and n[2, "start"] == sum(fate(n, 2, g)[0] for g in some) > 0
    assert sum(line.split("|")[1].strip() in GROUPS for line in fortunes(n, least=1) if line) == len(GROUPS)
    text = "\n".join("\n".join(f(n)) for f in (supply, added, raised, ledger)) + "\n".join(overview(n, len(roots)))
    assert "标准包买了" in text and "花在标准包" in text and "总共" in text
    i = next(i for i, log in enumerate(logs) if any(a[0] == "open_pack" for a in log) and len(tale(roots[i], log)) > 1)
    assert "第" in show(roots[i], logs[i]) or "小盲" in show(roots[i], logs[i])
    assert full_card(("Spades", 7, "m_glass", "holo", "Blue", False, False)).endswith("玻镭射蓝封") and full_card(None) == "暗牌" and set(TRIM) == {*EDITIONS, *SEALS}


def test_where_enhancements_go():
    """强化有没有贴到带版本或蜡封的牌上，随便选的机会按组合数算；没得比的不算。"""
    card = lambda r, enh=None, ed=None, seal=None: ("Spades", r, enh, ed, seal, False, False)
    hand = [card(2), card(3, seal="Red"), card(4, "m_glass", "foil"), card(5), None, card(6, ed="holo"), card(7), card(8)]
    obs = lambda item, hand=hand: {"phase": "tarot_pack", "pack": [item], "hand": hand}
    assert onto(obs("c_justice"), ("pick", 0, 0b10)) == ("c_justice", True, 1 - 4 / 6)  # 没强化过的 6 张里，2 张有记号
    assert onto(obs("c_empress"), ("pick", 0, 0b1001)) == ("c_empress", False, 1 - 6 / 15)
    assert onto(obs("c_empress"), ("pick", 0, 0b101000)) == ("c_empress", True, 1 - 6 / 15)
    assert onto(obs("c_star"), ("pick", 0, 0b1)) is None and onto(obs("c_hermit"), ("pick", 0)) is None and onto(obs("c_death"), ("pick", 0, (0, 1))) is None
    assert onto(obs("c_justice", [card(2), card(3)]), ("pick", 0, 0b1)) is None and onto(obs("c_justice", [card(2, seal="Red")]), ("pick", 0, 0b1)) is None


def test_the_other_way_out_of_a_shop():
    """岔路测试：离店时买得起的那样东西。买不起、没有、或者网络装不下的优惠券，都不分岔。"""
    obs = {"shop_vouchers": [("v_telescope", 10)], "shop_packs": [("p_arcana_normal_1", 4), ("p_standard_jumbo_1", 6)]}
    legal = {("leave_shop",), ("buy_voucher", 0), ("open_pack", 0), ("open_pack", 1)}
    assert another(obs, legal, "Voucher") == (("buy_voucher", 0), 10, "天体包必有最常打牌型的星球") and another(obs, legal, "Standard") == (("open_pack", 1), 6, "p_standard_jumbo_1")
    assert another(obs, {("leave_shop",)}, "Voucher") is None and another(obs, legal, "Spectral") is None
    assert another(obs | {"shop_vouchers": [("v_paint_brush", 10)]}, legal, "Voucher") is None and another(obs | {"shop_vouchers": []}, legal, "Voucher") is None
    env = Env(1, {"dollars": 60, "levels": {h: 40 for h in HANDS}})  # 真的买一张：钱少了，优惠券到手
    env.step(("play_blind",))
    while env.observe()["phase"] != "shop":
        env.step(("play", 0b11111)) if env.observe()["phase"] == "playing" else env.step(env.legal_actions()[0])
    before = env.observe()
    env.step(("buy_voucher", 0))
    after = env.observe()
    assert before["dollars"] - after["dollars"] == before["shop_vouchers"][0][1] and after["vouchers"] == [before["shop_vouchers"][0][0]]


def test_training_with_standard_packs_and_gifts(tmp_path, monkeypatch):
    """带标准包和随机牌组从头跑两次更新：两种局的结果分开记，存档能读回来接着打。"""
    monkeypatch.setattr(joint, "DATA", tmp_path)
    start = {"net": PlayNet().state_dict(), "shop": ShopNet().state_dict(), "config": {}}
    monkeypatch.setattr(joint, "snapshot", lambda name: start)
    monkeypatch.setattr(splits, "DEV_PILOT", splits.DIAGNOSTICS[:8])
    monkeypatch.setattr(joint, "random_start", lambda rng, _: {**random_start(rng), "levels": {h: 40 for h in HANDS}})  # 没练过的策略也能走到商店
    cfg = joint.Config(start="T-x-s1-main", seed=3, updates=2, check=1, games=6, gift=5, practice=0, minibatch=64, shop_minibatch=64, tarot=1, standard=1, goal=8, curve="line2", dev="pilot")
    out = tmp_path / cfg.name
    out.mkdir()
    joint.train(cfg, out)
    torch.use_deterministic_algorithms(False)
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(len(r["gift"]) == len(r["antes"]) == 8 and r["launched"] == 11 * r["update"] for r in rows)
    joint.record(cfg, out)
    assert "标准包" in (out / "run.md").read_text()
