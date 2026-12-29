"""塔罗牌的数据约定：显卡上算的效果等于引擎真的用掉之后的局面，能用在哪些牌上也和引擎一致。"""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env  # noqa: E402

from training import splits  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.studies.confirm_tarot import GAMES, buyer, no_packs, saver  # noqa: E402
from training.encoding import BOSS, DEVICE, HELD, MASKS, N_HAND, N_SUB, NUMS, SLOTS, T, TAROTS, encode, features, sense  # noqa: E402
from training.evaluate import greedy, run  # noqa: E402
from training.joint import Track, rollout  # noqa: E402
from training.models import PlayNet, adopt, what  # noqa: E402
from training.ppo import ratio_error  # noqa: E402
from training.replay import SLOT, describe, play, show, tally  # noqa: E402
from training.runner import PLANET_HAND, Game, play_all  # noqa: E402
from training.shopnet import ARCANA, FRESH, OLD_GLOB_F, OLD_ITEM_F, PACKS, SELL_AT, ShopNet, choices, shopping, visit  # noqa: E402
from training.studies.study import money, study  # noqa: E402
from training.tarot import AIMED, AIMS, FREE, USELESS, aim_packs, allowed, apply, as_opening, look, options, rows, search, worth  # noqa: E402
from training.studies.tarot_evidence import timing as check_timing, ways  # noqa: E402
from training.studies.tarot_study import buying, ledger, showdowns, targets, timing  # noqa: E402


def random_deck(rng, share):
    pick = lambda xs, p: rng.choice(xs) if rng.random() < p * share else None
    return [(s, r, pick(ENHANCEMENTS, 0.6), pick(EDITIONS, 0.3), pick(SEALS, 0.4)) for s in SUITS for r in range(2, 15)]


@pytest.fixture(scope="module")
def held_states():
    """每种 Boss 12 局，开局就带着两张要选牌的塔罗牌，随机打到第一底注结束。返回战斗中的 (环境副本, 观察)。"""
    rng, out, live = random.Random(0), [], []
    for i in range(12 * len(BOSS)):
        start = {"levels": {h: rng.randint(1, 5) for h in HANDS}, "consumables": rng.sample(AIMED, 2)}
        if i % 4:
            start["deck"] = random_deck(rng, rng.choice([0.3, 1.0]))
        env = Env(i, start)
        env.set_boss(sorted(BOSS)[i % len(BOSS)])
        live.append(env)
    while live := [e for e in live if to_hand(e)]:
        obs = [e.observe() for e in live]
        for env, o, top in zip(live, obs, features(encode(obs)).score.argmax(1).tolist()):
            boss = o["next_blind"] == "Boss"
            if boss or rng.random() < 0.3:
                out.append((env.clone(), o))
            plain = [a for a in env.legal_actions() if a[0] in ("play", "discard")]
            env.step(rng.choice(plain) if boss and rng.random() < 0.7 else ("play", MASKS[top]))
    assert {o["blinds"][2] for _, o in out if o["next_blind"] == "Boss"} == set(BOSS)
    return out


def to_hand(env):
    """推进到第一底注的下一次出牌决策；没有了就返回 False。"""
    while (o := env.observe())["phase"] in ("blind_select", "shop") and o["ante"] == 1:
        env.step(("play_blind",) if o["phase"] == "blind_select" else ("leave_shop",))
    return o["phase"] == "hand" and o["ante"] == 1 and len(o["hand"]) <= N_HAND


def test_aims_are_the_legal_targets(held_states):
    """能选的目标正好是引擎允许的，只少三类：选到暗牌的；把手牌摧毁光的；选了用完也不变的牌（少选那张效果一样）。"""
    raw, why = encode([o for _, o in held_states]), {"dark": 0, "same": 0}
    tarot = torch.tensor([[T[k] for k, _ in o["consumables"]] for _, o in held_states], device=DEVICE)
    ok = allowed(raw.cards[:, :N_HAND], tarot, raw.nums[:, NUMS.index("forced")]).cpu().numpy()
    for (env, o), table in zip(held_states, ok):
        legal, hand = {a for a in env.legal_actions() if a[0] == "use"}, o["hand"]
        mine = {("use", slot, AIMS[j]) for slot in range(2) for j in table[slot].nonzero()[0]}
        assert mine <= legal
        for action in legal - mine:
            _, slot, aim = action
            touched = [i for i in range(len(hand)) if (aim >> i & 1 if isinstance(aim, int) else i in aim)]
            if any(hand[i] is None for i in touched):
                why["dark"] += 1
            elif o["consumables"][slot][0] == "c_hanged_man":
                assert len(touched) == len(hand)
            else:
                e = env.clone()
                e.step(action)
                changed = sum(a[:6] != b[:6] for a, b in zip(hand, e.observe()["hand"]) if a and b)
                assert changed < len(touched) - (not isinstance(aim, int)), (o["consumables"][slot], aim, hand)  # 死神本来就只改一张
                why["same"] += 1
    assert why["dark"] and why["same"]


def test_never_destroys_the_whole_hand():
    env = Env(0, {"deck": [("Spades", 5), ("Hearts", 9)], "consumables": ["c_hanged_man"]})
    env.step(("play_blind",))
    raw = encode([env.observe()])
    ok = allowed(raw.cards[:, :N_HAND], torch.tensor([[T["c_hanged_man"]]], device=DEVICE), raw.nums[:, NUMS.index("forced")])[0, 0]
    assert {AIMS[j] for j in ok.nonzero()[:, 0].tolist()} == {1, 2} and ("use", 0, 3) in env.legal_actions()


def test_use_equals_engine(held_states):
    """随机挑合法的用法：显卡上算出来的局面，和引擎用掉这张牌之后的观察完全相同。"""
    rng = random.Random(1)
    raw = encode([o for _, o in held_states])
    tarot = torch.tensor([[T[k] for k, _ in o["consumables"]] for _, o in held_states], device=DEVICE)
    ok = allowed(raw.cards[:, :N_HAND], tarot, raw.nums[:, NUMS.index("forced")]).cpu().numpy()
    rows, kinds, aims, after = [], [], [], []
    for i, ((env, o), table) in enumerate(zip(held_states, ok)):
        for slot in range(2):
            for j in rng.sample(list(table[slot].nonzero()[0]), min(3, int(table[slot].sum()))):
                e = env.clone()
                e.step(("use", slot, AIMS[j]))
                rows.append(i), kinds.append(T[o["consumables"][slot][0]]), aims.append(int(j)), after.append(e.observe())
    assert {TAROTS[k] for k in kinds} == set(AIMED) and len(rows) > 3000
    pick = torch.tensor(rows, device=DEVICE)
    mine = apply(type(raw)(*(x[pick] for x in raw)), torch.tensor(kinds, device=DEVICE), torch.tensor(aims, device=DEVICE))
    real = encode(after)
    assert mine.nums.equal(real.nums)
    wrong = (mine.cards != real.cards).any(1).nonzero()[:, 0].tolist()
    assert not wrong, [(TAROTS[kinds[i]], AIMS[aims[i]], held_states[rows[i]][1]["hand"], after[i]["hand"]) for i in wrong[:3]]


def old_play(net):
    """把出牌网络裁成加塔罗牌之前的样子：没有 use 部分，全局输入少最后 22 列。"""
    old = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith("use.")}
    old["trunk.0.weight"] = old["trunk.0.weight"][:, : -len(TAROTS)]
    return old


def test_old_policy_keeps_its_habits(held_states):
    """旧策略装进来后：手里有塔罗牌时，出牌和弃牌各个动作之间的比例不变，只是让出一部分机会给“用掉”。"""
    torch.manual_seed(0)
    net = adopt(PlayNet().to(DEVICE), old_play(PlayNet().to(DEVICE)))
    raw = encode([o for _, o in held_states[:300]])
    plain, full = net(sense(raw)), net(look(raw))
    a, b = plain.joint(), full.joint()
    can = look(raw).can_use
    assert a.shape[1] == b.shape[1] == 2 * N_SUB + 2 and (a[:, 2 * N_SUB :].exp() == 0).all() and 0 < can.float().mean() < 1
    assert torch.allclose(b[:, : 2 * N_SUB].log_softmax(1).exp(), a[:, : 2 * N_SUB].exp(), atol=1e-6) and torch.allclose(plain.value, full.value)
    assert torch.allclose(b.exp().sum(1), torch.ones(len(b), device=DEVICE), atol=1e-5)
    assert (b[:, 2 * N_SUB :].exp()[~can] == 0).all() and (b[:, 2 * N_SUB :].exp()[can] > 0.02).all()  # 每种牌一开始都有机会被用掉


def test_prospects_equal_brute_force(held_states):
    """“用掉之后一次最多能打多少分”和逐个目标让引擎真的用掉、再算最高分的结果一致。"""
    sample = random.Random(3).sample(held_states, 40)
    raw = encode([o for _, o in sample])
    x, kinds = look(raw), options(raw).tolist()
    for i, (env, o) in enumerate(sample):
        for k in range(2):
            if not x.can_use[i, k]:
                continue
            slot = [key for key, _ in o["consumables"]].index(TAROTS[kinds[i][k]])
            after = []
            for j in allowed(raw.cards[i : i + 1, :N_HAND], torch.tensor([[kinds[i][k]]], device=DEVICE), raw.nums[i : i + 1, NUMS.index("forced")])[0, 0].nonzero()[:, 0].tolist():
                e = env.clone()
                e.step(("use", slot, AIMS[j]))
                after.append(e.observe())
            best = features(encode(after)).score.max().item()
            now = features(rows(raw, slice(i, i + 1))).score.max().item()
            assert x.use[i, k, -1].item() == pytest.approx(torch.log1p(torch.tensor(best)).item() - torch.log1p(torch.tensor(now)).item(), abs=1e-4)
            assert x.use[i, k, : len(TAROTS)].argmax().item() == kinds[i][k]


def test_search_picks_the_best_target(held_states):
    """往后看一步挑的目标，就是引擎真的用掉之后、价值头打分最高的那个。"""
    torch.manual_seed(0)
    net, sample = PlayNet().to(DEVICE), random.Random(4).sample(held_states, 25)
    raw = encode([o for _, o in sample])
    tarot = options(raw)
    aim, gain = search(net, raw, tarot)
    ok = allowed(raw.cards[:, :N_HAND], tarot, raw.nums[:, NUMS.index("forced")])
    for i, (env, o) in enumerate(sample):
        if not ok[i, 0].any():
            assert aim[i, 0] == -1 and gain[i, 0] == 0
            continue
        slot, after = [key for key, _ in o["consumables"]].index(TAROTS[tarot[i, 0]]), {}
        for j in ok[i, 0].nonzero()[:, 0].tolist():
            e = env.clone()
            e.step(("use", slot, AIMS[j]))
            after[j] = worth(net, encode([e.observe()])).item()
        now = worth(net, rows(raw, slice(i, i + 1))).item()
        assert after[int(aim[i, 0])] == pytest.approx(max(after.values()), abs=1e-5) and gain[i, 0].item() == pytest.approx(max(after.values()) - now, abs=1e-5)


@pytest.fixture(scope="module")
def visits():
    """乱买东西（含塔罗牌）的 200 局里遇到的全部商店和拆包局面。返回 (环境副本, 观察, 目标)。"""
    torch.manual_seed(0)
    rng, seen, net = random.Random(0), [], PlayNet().to(DEVICE)

    def shop(obs, envs):
        packs = [i for i, o in enumerate(obs) if o["phase"] == "tarot_pack"]
        aims = dict(zip(packs, aim_packs(net, [obs[i] for i in packs]))) if packs else {}
        seen.extend((e.clone(), o, aims.get(i, ())) for i, (o, e) in enumerate(zip(obs, envs)))
        return [rng.choice([a for a in choices(o, e, True, aims.get(i, ())) if a]) for i, (o, e) in enumerate(zip(obs, envs))]

    for _ in play_all([Game(Env(r, {"dollars": 20}), None) for r in splits.DIAGNOSTICS[:200]], chase, "ante2", shop):
        pass
    assert sum(o["phase"] == "tarot_pack" for _, o, _ in seen) > 80
    return seen


def test_choices_are_the_allowed_actions(visits):
    """能选的都是引擎允许的，只少了几类没有意义的：不起作用的三张、留着星球牌、标准包和幻灵包、优惠券、在拆包时用手里的牌。"""
    kinds = set()
    for env, o, aims in visits:
        mine, legal = [a for a in choices(o, env, True, aims) if a], env.legal_actions()
        assert len(set(mine)) == len(mine) and set(mine) <= set(legal)
        kinds |= {a[0] for a in mine}
        if o["phase"] == "shop":
            assert not any(k in PLANET_HAND for k, _ in o["consumables"])  # 星球牌到手就用掉
            useful = lambda a: o["shop"][a[1]][0] not in USELESS
            want = {a for a in legal if a[0] in ("reroll", "leave_shop", "sell")} | {a for a in legal if a[0] == "buy_and_use" and useful(a)}
            want |= {a for a in legal if a[0] == "buy_card" and o["shop"][a[1]][0] in TAROTS and useful(a)}
            want |= {a for a in legal if a[0] == "open_pack" and o["shop_packs"][a[1]][0] in {**PACKS, **ARCANA}}
            want |= {a for a in legal if a[0] == "use" and o["consumables"][a[1]][0] not in USELESS}
            assert set(mine) == want
        elif o["phase"] == "tarot_pack":
            want = {a[1] for a in legal if a[0] == "pick" and o["pack"][a[1]] not in USELESS}
            got = {a[1]: a[2] for a in mine if a[0] == "pick"}
            assert set(got) == want and ("skip_pack",) in mine
            assert all((aim is None) == (o["pack"][i] in FREE) for i, aim in got.items())
    assert kinds == {"buy_and_use", "buy_card", "open_pack", "reroll", "leave_shop", "pick", "use", "sell", "skip_pack"}


def test_new_options_keep_old_odds(visits):
    """旧商店策略装进来后：原有选项之间的比例不受塔罗牌选项影响，新选项都有机会被试到，卖掉的机会最小。"""
    torch.manual_seed(1)
    first, d = ShopNet().to(DEVICE), 64
    torch.nn.init.normal_(first.score[-1].weight, std=0.3)
    old = {k: v.clone() for k, v in first.state_dict().items() if not k.startswith(ShopNet.NEW)}
    old["item.0.weight"], old["trunk.0.weight"] = old["item.0.weight"][:, :OLD_ITEM_F], old["trunk.0.weight"][:, : OLD_GLOB_F + 2 * d]
    net = adopt(ShopNet().to(DEVICE), old)
    shops = [v for v in visits if v[1]["phase"] == "shop"][:600]
    _, x = visit(None, [o for _, o, _ in shops], [e for e, *_ in shops], True)
    _, y = visit(None, [o for _, o, _ in shops], [e for e, *_ in shops], False)
    new = x.valid & (x.item[..., FRESH] > 0)
    assert ((x.valid & ~new) == y.valid).all()
    p, q = net(x).logp, net(y).logp
    assert torch.allclose(p.masked_fill(new | ~x.valid, -1e9).log_softmax(1).exp(), q.exp(), atol=1e-6)
    assert torch.allclose(p.exp().sum(1), torch.ones(len(p), device=DEVICE), atol=1e-5)
    sell = torch.zeros_like(new)
    sell[:, SELL_AT] = new[:, SELL_AT]
    assert p.exp()[new & ~sell].min() > 0.05 and p.exp()[sell].max() < 0.1


def test_rollout_equals_replay():
    """带塔罗牌抽样打完的局：样本数、用掉的张数、结果都与从根种子逐步重放得到的一致；重算概率比为 1。"""
    torch.manual_seed(0)
    play_net, shop_net, roots = PlayNet().to(DEVICE), ShopNet().to(DEVICE), splits.DIAGNOSTICS[:100]
    start = {"levels": {h: 8 for h in HANDS}, "dollars": 15}  # 随机策略也能走远、买得起
    games = [Game(Env(r, start), None) for r in roots]
    plays, shops = Track(500), Track(100)
    won = (rollout(play_net, shop_net, games, plays, shops, True, 0.01) >= 2).astype(np.float32)
    count, fights, used = {"play": 0, "shop": 0}, [], 0
    for r, g in zip(roots, games):
        env, passed = Env(r, start), 0
        for a in g.log:
            before = env.observe()
            planet = a[0] == "use" and before["consumables"][a[1]][0] in PLANET_HAND
            if before["phase"] == "hand" and not planet:
                count["play"] += 1
                used += a[0] == "use"
            elif before["phase"] in ("shop", "planet_pack", "tarot_pack") and not planet:
                count["shop"] += 1
            passed += any(e[0] == "blind_defeated" for e in env.step(a)[2])
        fights.append(passed == 6)
    assert won.tolist() == fights and 5 < won.sum() < len(roots)
    a, b = plays.batch(won, 0.95), shops.batch(won, 0.95)
    assert (len(a["act"]), len(b["act"])) == (count["play"], count["shop"])
    assert int((what(a["act"])[0] >= 2).sum()) == used == sum(g.count["used"] for g in games) > 50
    assert ratio_error(play_net, a, [len(w) for w in plays.who]) < 1e-5 and ratio_error(shop_net, b, [len(w) for w in shops.who]) < 1e-5


def test_information_stays_hidden(held_states, visits):
    """重抽看不见的部分，出牌网络、商店网络的输入和挑的目标都不变。"""
    torch.manual_seed(0)
    net = PlayNet().to(DEVICE)

    def again(envs):
        out = []
        for env in envs:
            other = env.clone()
            other.resample_hidden(7)
            out.append(other)
        return out

    sample = random.Random(5).sample(held_states, 150)
    others = again([e for e, _ in sample])
    assert all((a == b).all() for a, b in zip(look(encode([o for _, o in sample])), look(encode([e.observe() for e in others]))))
    sample = [v for v in visits if v[1]["phase"] == "tarot_pack"][:60] + [v for v in visits if v[1]["phase"] == "shop"][:200]
    others = again([e for e, *_ in sample])
    slots, x = visit(net, [o for _, o, _ in sample], [e for e, *_ in sample], True)
    same, y = visit(net, [e.observe() for e in others], others, True)
    assert slots == same and all((a == b).all() for a, b in zip(x, y))


def test_pack_hand_is_valued_as_the_next_opening(visits):
    """估价用的局面只来自公开信息：手牌加未见的牌就是整副牌，目标分是下一个盲注的，出牌弃牌次数是满的。"""
    packs = [o for _, o, _ in visits if o["phase"] == "tarot_pack"]
    raw = encode([as_opening(o) for o in packs])
    at = lambda name: raw.nums[:, NUMS.index(name)].tolist()
    assert at("chips") == [0] * len(packs) and at("target") == [o["targets"][SLOTS[o["next_blind"]]] for o in packs]
    assert at("hands") == [o["round_hands"] for o in packs] and at("discards") == [o["round_discards"] for o in packs]
    assert ((raw.cards[:, : N_HAND + 60] < raw.cards.max()).sum(1).tolist()) == [len(o["hand"]) + len(o["unseen"]) for o in packs]
    assert raw.nums[:, HELD].sum(1).tolist() == [len(o["consumables"]) for o in packs]


def test_planets_are_used_on_arrival():
    """女祭司给的两张星球牌立刻用掉：升两级，槽位空出来。"""
    game = Game(Env(5, {"consumables": ["c_high_priestess"], "levels": {h: 20 for h in HANDS}}), None)
    before = sum(game.obs["levels"].values())
    while game.obs["phase"] == "hand":
        game.play("ante2", 0, 217)
    game.shop(("use", 0, None))
    assert game.obs["phase"] == "shop" and game.obs["consumables"] == [] and sum(game.obs["levels"].values()) == before + 2


def test_greedy_run_with_tarots():
    """贪心评估跑得通，次数对得上，同一批种子结果相同。"""
    torch.manual_seed(2)
    play_net, shop_net, roots = PlayNet().to(DEVICE), ShopNet().to(DEVICE), splits.DIAGNOSTICS[:64]
    a, b = (run(roots, greedy(play_net), None, "ante2", shopping(shop_net, play_net, True)) for _ in range(2))
    assert all((a[k] == b[k]).all() for k in a)
    plain = run(roots, chase, None, "ante2", shopping(shop_net))
    assert plain["shop"][:, 3:].sum() == 0


def test_ledgers_balance():
    """带塔罗牌的细账也对得上：进店的钱减花掉的、加翻倍和卖牌的等于离店的钱；拿到的塔罗牌等于用掉、卖掉、剩下的。"""
    torch.manual_seed(3)
    net, roots = PlayNet().to(DEVICE), splits.DIAGNOSTICS[:120]
    shop_net = ShopNet()
    torch.nn.init.normal_(shop_net.fresh[-1].weight, std=0.5)  # 在处理器上抽，有没有显卡都是同一个网络
    shop_net = shop_net.to(DEVICE)

    def choose(obs):  # 手写规则打牌，隔三差五用掉塔罗牌
        kinds, subs = chase(obs)
        kinds, subs, raw = list(kinds), list(subs), encode(obs)
        held, can = options(raw), look(raw).can_use
        aim = search(net, raw, held)[0]
        for i in range(0, len(obs), 2):
            for k in range(2):
                if can[i, k]:
                    kinds[i], subs[i] = 2 + k, int(aim[i, k])
        return kinds, subs

    logs, stage = play(roots, choose, None, "ante2", shop=shopping(shop_net, net, True))
    n, places = study(roots, logs), list(SLOT)[1:]
    for p in places:
        spent = sum(n[p, "spent", k] for k in ("planet", "celestial", "tarot", "arcana", "reroll"))
        assert n[p, "enter"] - spent + n[p, "extra"] == n[p, "leave"]
    c, uses = ledger(roots, logs)
    total = lambda *names: sum(v for k, v in c.items() if k[0] in names and isinstance(k, tuple))
    assert total("got") == sum(v for k, v in c.items() if k[0] == "used" and k[1] in AIMED) + sum(v for k, v in c.items() if k[0] == "used" and k[1] in FREE) + total("sold", "idle")
    assert len(uses) == sum(v for k, v in c.items() if k[0] == "used" and k[2] != "shop") > 30
    assert all(len(u["cards"]) == 2 for u in uses if u["key"] == "c_death")
    fights = showdowns(roots, logs)
    assert [f["root"] for f in fights] == [r for r, s in zip(roots, stage) if s >= 5] and [f["won"] for f in fights] == [s == 6 for s in stage if s >= 5]
    assert sum(len(f["used"]) for f in fights) == sum(u["place"] == "Boss2" for u in uses)
    assert all((sum(x for _, x in f["hands"]) >= f["target"]) == f["won"] for f in fights) and len(fights) > 5
    text = "\n".join([*buying(c), *timing(c, uses), *targets(uses), *money(n), *describe(tally(roots, logs, stage)), *(show(r, log) for r, log in zip(roots[:20], logs))])
    assert "战斗中：用掉" in text and "买下留着" in text and "塔罗包" in text


def test_second_copy_of_a_held_tarot_is_counted(monkeypatch):
    """用掉一张皇后，手里还有一张，再到商店里用愚者复制出一张：也算拿到一张，账才对得上。"""
    start = {"vouchers": ["v_crystal_ball"], "consumables": ["c_empress", "c_empress", "c_fool"], "levels": {h: 20 for h in HANDS}}  # 水晶球：3 个槽位
    monkeypatch.setattr("training.studies.tarot_study.Env", lambda root: Env(root, start))
    c, uses = ledger([0], [[("play_blind",), ("use", 0, 1), ("play", 31), ("use", 1, None)]])
    assert c["got", "c_empress"] == 1 and c["idle", "c_empress"] == 2 and c["used", "c_fool", "shop"] == len(uses) == 1


def test_controls_change_only_one_habit():
    """确认实验里的对照：到手就用、目标随便挑、不开塔罗包、手写规则，各自只改了该改的那一处。"""
    torch.manual_seed(4)
    net, shop_net, roots = PlayNet().to(DEVICE), ShopNet().to(DEVICE), splits.DIAGNOSTICS[:60]
    torch.nn.init.normal_(shop_net.fresh[-1].weight, std=0.5)
    start = {"levels": {h: 12 for h in HANDS}, "dollars": 15}
    shop = shopping(shop_net, net, True)

    def games(choose, shop):
        out, seen = [Game(Env(r, start), None) for r in roots], []
        for i, before, kind, sub, _ in play_all(out, choose, "ante2", shop):
            seen.append((before, kind, sub))
        return out, seen

    _, seen = games(greedy(net, soon=True), shop)
    can = look(encode([o for o, *_ in seen])).can_use.any(1).tolist()
    assert sum(can) > 30 and all((k >= 2) == c for c, (_, k, _) in zip(can, seen))
    aims = [s for _, k, s in games(greedy(net, soon=True, anywhere=True), shop)[1] if k >= 2]
    assert len(set(aims)) > 25  # 随便挑：目标很分散，而且都合法（不合法引擎会报错）
    out, _ = games(greedy(net), no_packs(shop_net, net))
    assert sum(g.count["arcana"] for g in out) == 0 < sum(g.count["tarot"] for g in out)
    out, seen = games(saver(net), buyer(shopping(shop_net)))
    used = [o for o, k, _ in seen if k >= 2]
    assert sum(g.count["tarot"] for g in out) > 30 and used and {(o["ante"], o["next_blind"]) for o in used} == {(2, "Boss")}


def test_rescue_only_changes_the_last_hopeless_hand():
    """“最后一手先用掉”：只剩一次出牌、最高分也不够时一定先用塔罗牌，其他时候和原来的策略完全一样。"""
    torch.manual_seed(4)
    net, seen = PlayNet().to(DEVICE), []
    games = [Game(Env(r, {"consumables": ["c_empress", "c_justice"]}), None) for r in splits.DIAGNOSTICS[:60]]
    for _, before, kind, sub, _ in play_all(games, greedy(net, rescue=True), "ante2", shopping(ShopNet().to(DEVICE))):
        seen.append((before, kind, sub))
    obs = [o for o, *_ in seen]
    x, usual = look(encode(obs)), list(zip(*greedy(net)(obs)))
    can, enough = x.can_use.any(1).tolist(), (x.use[..., len(TAROTS) + 2].amax(1) > 0).tolist()
    hopeless = [o["hands_left"] == 1 and c and not e and k == 0 for o, c, e, (k, _) in zip(obs, can, enough, usual)]
    assert sum(hopeless) > 30 and all(kind >= 2 for h, (_, kind, _) in zip(hopeless, seen) if h)
    assert all((kind, sub) == was for h, (_, kind, sub), was in zip(hopeless, seen, usual) if not h)


def test_timing_check_uses_the_same_futures(held_states):
    """核对时机时三种走法打同一批未来：选择留着的局面，“自己的选择”和“先不用”是同一个动作，结果必须一模一样。"""
    torch.manual_seed(5)
    net, shop_net = PlayNet().to(DEVICE), ShopNet().to(DEVICE)
    torch.nn.init.normal_(shop_net.fresh[-1].weight, std=0.5)
    start = {"levels": {h: 9 for h in HANDS}, "dollars": 15}
    r = check_timing(net, shopping(shop_net, net, True), [Game(Env(x, start), None) for x in splits.DIAGNOSTICS[:30]], 30, 4)
    kept = [w for w, use in zip(r["won"], r["use"]) if not use]
    assert len(r["won"]) == 30 and len(kept) > 5 and all(own == wait for own, wait, _ in kept)
    assert any(own != now for own, _, now in kept) and 0 < sum(own for own, *_ in kept) < len(kept)
    can = look(encode([o for _, o in held_states[:200]])).can_use.any(1).tolist()
    sample = [(env, o, None) for (env, o), c in zip(held_states, can) if c]
    for (env, o, _), (_, wait, now) in zip(sample, ways(net, sample)):  # 现在用掉的，是引擎允许的用法里价值头最看好的
        game = Game(env.clone(), None)
        assert wait[0] < 2 <= now[0]
        game.play("ante2", *now)
        assert len(game.log) == 1 and game.log[0][0] == "use"


def test_confirmation_games_never_repeat():
    """四个训练种子各打自己的开局。"""
    blocks = [set(splits.CONFIRM4[seed % 4 * GAMES :][:GAMES]) for seed in (41, 42, 43, 44)]
    assert all(len(b) == GAMES for b in blocks) and len(set.union(*blocks)) == 4 * GAMES == len(splits.CONFIRM4)
