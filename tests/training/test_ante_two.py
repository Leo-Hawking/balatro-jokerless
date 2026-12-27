"""第二底注训练的数据约定：升级、强化、暗牌、全部 Boss、按价值买星球、存档入口。"""

import random

import pytest

torch = pytest.importorskip("torch")

from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env  # noqa: E402

from training import splits  # noqa: E402
from training.ante_two import CYCLES  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.encoding import BOSS, DEVICE, HIDDEN, MASKS, N_HAND, NUMS, TAIL, C, H, encode, features, preview, rules  # noqa: E402
from training.evaluate import run, summary2  # noqa: E402
from training.models import CAND_F, CARD_F, GLOBAL_F, PlayNet, adopt  # noqa: E402
from training.replay import describe, play, show, tally  # noqa: E402
from training.rewards import settle  # noqa: E402
from training.runner import Game, Launcher, build_anchors, by_value, play_all  # noqa: E402


FLUSH = 23  # 候选特征里“补成同花的概率”那一列


def random_deck(rng, share):
    """每张牌以一定概率带强化、版本、蜡封。三成牌组的花色和点数很集中，好让五条、同花葫芦也出现。"""
    pick = lambda xs, p: rng.choice(xs) if rng.random() < p * share else None
    few = rng.random() < 0.3
    base = [(rng.choice(SUITS[:2]), rng.randrange(10, 14)) if few else (s, r) for s in SUITS for r in range(2, 15)]
    return [(*c, pick(ENHANCEMENTS, 0.6), pick(EDITIONS, 0.3), pick(SEALS, 0.4)) for c in base]


@pytest.fixture(scope="module")
def boss_states():
    """每种 Boss 10 局，随机等级和随机牌组。前两盲打最高分，Boss 战里七成动作随机。返回 Boss 战的 (环境副本, 观察)。"""
    rng, out, live = random.Random(0), [], []
    for i in range(10 * len(BOSS)):
        start = {"levels": {h: rng.randint(1, 5) for h in HANDS}}
        if i % 5:
            start["deck"] = random_deck(rng, rng.choice([0.3, 1.0]))
        env = Env(i, start)
        env.set_boss(sorted(BOSS)[i % len(BOSS)])
        live.append(env)
    while live := [e for e in live if to_hand(e)]:
        obs = [e.observe() for e in live]
        for env, o, top in zip(live, obs, features(encode(obs)).score.argmax(1).tolist()):
            boss = o["next_blind"] == "Boss"
            if boss:
                out.append((env.clone(), o))
            env.step(rng.choice(env.legal_actions()) if boss and rng.random() < 0.7 else ("play", MASKS[top]))
    assert {o["blinds"][2] for _, o in out} == set(BOSS)
    return out


def to_hand(env):
    """推进到第一底注的下一次出牌决策。没有了，或局面还不支持，返回 False。"""
    while (o := env.observe())["phase"] in ("blind_select", "shop") and o["ante"] == 1:
        env.step(("play_blind",) if o["phase"] == "blind_select" else ("leave_shop",))
    return o["phase"] == "hand" and o["ante"] == 1 and len(o["hand"]) <= N_HAND and not o["consumables"]


def best(obs):
    return int(features(encode([obs])).score[0].argmax())


def test_preview_equals_engine_everywhere(boss_states):
    """牌型、得分与引擎一致：全部 Boss，含强化、版本、蜡封、升级。随机的部分检查保底分不高于实得分。"""
    rng, raw = random.Random(1), encode([o for _, o in boss_states])
    f, p = features(raw), preview(raw.cards[:, :N_HAND], raw.nums[:, NUMS.index("n_hand")], rules(raw))
    count = {"exact": 0, "random": 0}
    for (env, o), valid, can, *rows in zip(boss_states, f.valid.tolist(), f.can_discard.tolist(), p.mean.tolist(), p.sure.tolist(), p.kind.tolist()):
        mine = {(k, m) for m, ok in zip(MASKS, valid) if ok for k in ("play", "discard")[: 1 + can]}
        fits = lambda m: o["blinds"][2] != "bl_serpent" or len(o["hand"]) - m.bit_count() + 3 <= N_HAND  # 打巨蟒时不许手牌超过 8 张，是我们自己少掉的打法
        assert mine == {a for a in env.legal_actions() if a[0] in ("play", "discard") and fits(a[1])}
        hand, hook = o["hand"], o["blinds"][2] == "bl_hook"
        if None in hand:  # 暗牌可能正好是会加倍率的牌，玩家看不到，没法核对
            continue
        for i in rng.sample([i for i, ok in enumerate(valid) if ok], min(40, sum(valid))):
            mean, sure, kind = (r[i] for r in rows)
            played, held = ([c for j, c in enumerate(hand) if MASKS[i] >> j & 1 == want] for want in (1, 0))
            real = next(e for e in env.clone().step(("play", MASKS[i]))[2] if e[0] == "hand_scored")
            slack = max(1, real[4] * 2e-6) if any(c[2] or c[3] for c in hand) else 0
            assert HANDS[kind] == real[1]
            if any(c[2] == "m_lucky" for c in played) or (hook and any(c[2] == "m_steel" for c in held)):
                assert sure <= real[4] + slack and sure <= mean
                count["random"] += 1
            else:
                assert abs(mean - real[4]) <= slack and mean == sure, (o["blinds"][2], played, held, real)
                count["exact"] += 1
    assert count["exact"] > 10_000 and count["random"] > 500


def test_expected_score_is_the_average():
    """幸运牌、The Hook 弃掉钢铁牌：预览的期望分等于大量重抽的平均。"""
    deck = [(s, r, ("m_lucky", "m_steel", "m_glass")[(r + i) % 3], ("polychrome", None)[r % 2], ("Red", None)[r % 2]) for i, s in enumerate(SUITS) for r in range(2, 15)]
    for boss in ("bl_hook", "bl_wall"):
        env = Env(5, {"deck": deck, "levels": {h: 30 for h in HANDS}})
        env.set_boss(boss)
        while (o := env.observe())["next_blind"] != "Boss" or o["phase"] != "hand":
            env.step({"blind_select": ("play_blind",), "shop": ("leave_shop",)}.get(o["phase"]) or ("play", MASKS[best(o)]))
        f = features(encode([o]))
        for i in f.score[0].topk(2).indices.tolist():
            total = 0
            for seed in range(4000):
                trial = env.clone()
                trial.resample_hidden(seed)
                total += next(e for e in trial.step(("play", MASKS[i]))[2] if e[0] == "hand_scored")[4]
            assert total / 4000 == pytest.approx(f.score[0, i].item(), rel=0.05)


def test_hidden_cards_are_only_counted(boss_states):
    """暗牌只以“有几张”出现；补牌概率把留下的暗牌也当成从没见过的牌里抽来的。"""
    dark = [o for _, o in boss_states if None in o["hand"]]
    assert {o["blinds"][2] for o in dark} >= {"bl_house", "bl_wheel", "bl_fish", "bl_mark"}
    raw = encode(dark)
    assert ((raw.cards[:, :N_HAND] == HIDDEN).sum(1) == torch.tensor([o["hand"].count(None) for o in dark], device=DEVICE)).all()
    for o in (o for o in dark if o["hand"].count(None) == N_HAND and o["discards_left"]):  # The House 的首手，全是暗牌
        suits = [sum(c[0] == s and c[2] != "m_stone" or c[2] == "m_wild" and not c[6] for c in o["unseen"]) for s in SUITS]
        chance = max(TAIL[len(o["unseen"]), k, N_HAND, 5].item() for k in suits)
        cand = features(encode([o])).cand[0, 1]
        flush = cand[:, FLUSH].max().item()
        assert flush == pytest.approx(chance, abs=2e-3) or flush < chance  # 换算成“概率 × 得分”最高的花色，概率可能略低
        break
    else:
        pytest.fail("没有遇到全暗的手牌")


def test_information_stays_hidden(boss_states):
    """重抽看不见的部分，网络输出不变。含暗牌局面。"""
    torch.manual_seed(0)
    net, sample = PlayNet().to(DEVICE), random.Random(2).sample(boss_states, 150)
    base = net(features(encode([o for _, o in sample])))
    others = []
    for env, _ in sample:
        other = env.clone()
        other.resample_hidden(11)
        others.append(other.observe())
    assert all((a == b).all() for a, b in zip(base[:4], net(features(encode(others)))))


def test_mouth_and_eye():
    """The Mouth 锁定牌型后，其他牌型和补牌路线都归零；没锁时，先出对子会断掉同花路线。"""
    for seed in range(20):
        env = Env(seed, {"levels": {h: 5 for h in HANDS}})
        env.set_boss("bl_mouth")
        while (o := env.observe())["next_blind"] != "Boss" or o["phase"] != "hand":
            env.step({"blind_select": ("play_blind",), "shop": ("leave_shop",)}.get(o["phase"]) or ("play", MASKS[best(o)]))
        f = features(encode([o]))
        pair = f.kind[0] == H["Pair"]
        if pair.any():
            break
    assert pair.any() and (f.cand[0, 0, pair & f.valid[0], FLUSH] == 0).all() and f.cand[0, 1, :, FLUSH].max() > 0
    env.step(("play", MASKS[int((pair & f.valid[0]).float().argmax())]))
    after = features(encode([env.observe()]))
    assert env.observe()["mouth_hand"] == "Pair" and set(after.kind[0][after.score[0] > 0].tolist()) <= {H["Pair"]}
    assert after.cand[0, :, :, FLUSH].max() == 0


def test_shapes_and_old_policies(boss_states):
    """列数与声明一致；列数少的旧策略补 0 后能装进来，对普通牌的输出不受新列影响。"""
    x = features(encode([boss_states[0][1]]))
    assert (x.cand.shape[-1], x.glob.shape[-1], C["look"].shape[1]) == (CAND_F, GLOBAL_F, CARD_F)
    net = PlayNet().to(DEVICE)
    old = {k: v.clone() for k, v in net.state_dict().items()}
    old["feat.weight"], old["card.0.weight"], old["trunk.0.weight"] = old["feat.weight"][:, :46], old["card.0.weight"][:, :20], old["trunk.0.weight"][:, : 6 * 64 + 77]
    again = adopt(PlayNet().to(DEVICE), old)
    assert all((a == b).all() for a, b in zip(net(x)[:4], again(x)))


def test_by_value_shopping():
    """每一步都合法；有明牌同花星球就先买它；天体包里挑价值最高的；从不带着买得起的好星球或天体包离店。"""
    seen = {"planet": 0, "pack": 0, "leave": 0}

    def build(obs, env):
        (a,), legal = by_value(obs, env), env.legal_actions()
        assert a in legal or a[0] == "pick"
        levels = obs["levels"]
        if a[0] == "leave_shop":
            seen["leave"] += 1
            assert not any("celestial" in p and ("open_pack", i) in legal for i, (p, _) in enumerate(obs["shop_packs"]))
            assert not any(item == "c_jupiter" and ("buy_and_use", i) in legal for i, (item, _) in enumerate(obs["shop"]))
        elif a[0] == "buy_and_use":
            seen["planet"] += 1
            if ("c_jupiter" in [item for item, _ in obs["shop"]]) and ("buy_and_use", [item for item, _ in obs["shop"]].index("c_jupiter")) in legal:
                assert obs["shop"][a[1]][0] in ("c_jupiter", "c_black_hole")
        elif a[0] == "pick":
            seen["pack"] += 1
            trial = env.clone()
            trial.step(a)
            after = trial.observe()["levels"]
            assert sum(after.values()) > sum(levels.values()) and ("c_jupiter" not in obs["pack"] or after["Flush"] == levels["Flush"] + 1)
        return [a]

    r = run(splits.DIAGNOSTICS[:256], chase, build, "ante2")
    assert min(seen.values()) > 100 and summary2(r)["P2"] > 0.2


def test_ante_two_goal_and_entries():
    """奖励只在打过第二底注的 Boss 时给；存档入口都在第二底注，恢复后从对应盲注开打；存档局占一半。"""
    at = lambda slot, ante: {"chips": 0.0, "target": 800.0, "next_blind": slot, "ante": ante}
    passed = [("hand_scored", "Flush", 1.0, 1.0, 900.0), ("blind_defeated", "x", 3)]
    assert settle("ante2", at("Boss", 1), passed) == (0, False, True)
    assert settle("ante2", at("Big", 2), passed) == (0, False, True)
    assert settle("ante2", at("Boss", 2), passed) == (1, True, True)
    assert settle("ante2", at("Small", 2), [("hand_scored", "Pair", 1.0, 1.0, 9.0), ("lost",)]) == (0, True, False)
    anchors = build_anchors(splits.ANCHOR_ROOTS2[:96], chase, None, by_value, "ante2")
    names = {a.slot for a in anchors}
    assert names == {"Big", "Boss", "Small2", "Big2", "Boss2"}
    launch = Launcher(1, anchors, by_value, CYCLES[True])
    for _ in range(300):
        entry, game = launch(True)
        assert game.obs["phase"] == "hand" and (entry == "new" or (game.obs["next_blind"] + "2", game.obs["ante"]) == (entry, 2))
    assert launch.count == {"new": 150, "Small2": 50, "Big2": 50, "Boss2": 50}


def test_stages_are_consistent():
    """打到第二底注的 stage：前三盲与只打第一底注时一致，最多 6。"""
    roots = splits.DIAGNOSTICS[:256]
    one, two = run(roots, chase), run(roots, chase, task="ante2")
    assert (one["stage"] == two["stage"].clip(max=3)).all() and two["stage"].max() <= 6
    games = [Game(Env(r), by_value) for r in roots[:32]]
    last = {}
    for i, before, *_ , cleared in play_all(games, chase, "ante2"):
        last[i] = (before["ante"], before["next_blind"], cleared)
    assert all(ante <= 2 and (not cleared or slot == "Boss") for ante, slot, cleared in last.values() if ante == 2)


def test_replay_covers_both_antes():
    """两个底注的回放：逐步重放的通过数、出牌弃牌数与直接评估一致，买到的星球数等于升级数。"""
    roots = splits.DIAGNOSTICS[:200]
    logs, stage = play(roots, chase, by_value, "ante2")
    n, direct = tally(roots, logs, stage), run(roots, chase, by_value, "ante2")
    places = ("Small", "Big", "Boss", "Small2", "Big2", "Boss2")
    assert (stage == direct["stage"]).all() and [n[p, "won"] for p in places] == [int((stage >= k).sum()) for k in range(1, 7)]
    for key in ("play", "discard"):
        assert sum(n[p, key] for p in places) == direct[key + "s"].sum()
    env, log = Env(roots[0]), logs[0]
    for action in log:
        env.step(action)
    gained = sum(env.observe()["levels"].values()) - len(HANDS)
    one = tally(roots[:1], logs[:1], stage[:1])
    assert gained == sum(one[f"shop-{p}", "buy"] for p in places) > 0
    assert "二底" in "\n".join(describe(n)) and "星球" in show(roots[0], log)
