"""第一底注训练的数据约定（training-plan 00 到 04b）。跑法：pytest tests/training"""

import itertools
import json
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from balatro_rl import HANDS, Env  # noqa: E402

from training import splits  # noqa: E402
from training.ante_one import Config  # noqa: E402
from training.baselines import rule  # noqa: E402
from training.encoding import BOSS, BOSS_ANTE, DEVICE, MASKS, N_DECK, N_HAND, NUMS, WINDOW, C, at_boss, encode, features, potentials, relabel_suits, rules  # noqa: E402
from training.evaluate import entries, paired, run  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.ppo import Games, collect, ratio_error, update  # noqa: E402
from training.replay import play, tally  # noqa: E402
from training.rewards import gae, settle  # noqa: E402
from training.runner import Game, Launcher, b1, build_anchors, play_all  # noqa: E402


FIRST = sorted(b for b in BOSS if BOSS_ANTE[b] == 1)


@pytest.fixture(scope="module")
def states():
    """八种 Boss 各 20 局，一半带随机牌型等级，三成动作随机。返回每次出牌决策前的 (环境副本, 观察)。"""
    rng, choose, out, live = random.Random(0), rule(True), [], []
    for i in range(160):
        env = Env(i, {"levels": {h: rng.randint(1, 4) for h in HANDS}} if i % 2 else None)
        env.set_boss(FIRST[i % 8])
        live.append(Game(env))
    while live:
        out += [(g.env.clone(), g.obs) for g in live]
        for g, k, s in zip(live, *choose([g.obs for g in live])):
            if rng.random() < 0.3:
                _, sub = rng.choice([a for a in g.env.legal_actions() if a[0] == ("discard" if k else "play")])
                s = MASKS.index(sub)
            g.play("ante", k, s)
        live = [g for g in live if g.obs]
    assert {o["blinds"][2] for _, o in out if o["next_blind"] == "Boss"} == set(FIRST)
    return out


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return PlayNet().to(DEVICE)


def parts(raw):
    """potentials 的输入，花色已换成相对编号。"""
    cards, _ = relabel_suits(raw.cards)
    col = lambda name: raw.nums[:, NUMS.index(name)]
    return cards[:, :N_HAND], cards[:, N_HAND : N_HAND + N_DECK], rules(raw), *map(col, ("size", "n_hand", "n_deck", "n_unseen")), at_boss(raw, "bl_serpent")


def test_splits_do_not_overlap():
    fixed = [splits.DIAGNOSTICS, splits.DEV_PILOT, splits.DEV, splits.CONFIRM, splits.PROBE, splits.CONFIRM2, splits.CONFIRM3, splits.CONFIRM4, splits.CONFIRM5, splits.CONFIRM6, splits.CONFIRM7, splits.CONFIRM8, splits.CONFIRM9, splits.TEST, splits.ANCHOR_ROOTS, splits.ANCHOR_ROOTS2]
    ends = sorted((r[0], r[-1]) for r in fixed)
    assert all(a[1] < b[0] for a, b in zip(ends, ends[1:]))
    assert ends[-1][1] < splits.train_root(0, 0) and splits.train_root(99, splits._BLOCK - 1) < splits.branch_seed(0, 0)
    assert splits.branch_seed(99, splits._BLOCK - 1) < splits.dev_branch(0)


def test_candidates_are_exactly_the_legal_actions(states):
    f = features(encode([o for _, o in states]))
    for (env, _), valid, discard in zip(states, f.valid.tolist(), f.can_discard.tolist()):
        mine = {(k, m) for m, ok in zip(MASKS, valid) if ok for k in ("play", "discard")[: 1 + discard]}
        assert mine == set(env.legal_actions())


def test_preview_equals_engine(states):
    """每种出法的牌型和得分都和引擎一致，含失效牌、The Psychic、牌型升级。"""
    f = features(encode([o for _, o in states]))
    count = 0
    for (env, _), valid, scores, kinds in zip(states, f.valid.tolist(), f.score.tolist(), f.kind.tolist()):
        trial = env.clone()
        trial.resample_hidden(7)
        for m, ok, s, k in zip(MASKS, valid, scores, kinds):
            if ok:
                scored = next(e for e in trial.clone().step(("play", m))[2] if e[0] == "hand_scored")
                assert (scored[1], scored[4]) == (HANDS[k], s)
                count += 1
    assert count > 200_000


def brute(kept, deck, k):
    """逐一列举补牌，返回各事件的概率。牌是 (花色, 点数下标)。"""
    window = WINDOW.tolist()
    ranks = [r for _, r in kept]
    pairs, trips = ([r for r in set(ranks) if ranks.count(r) in n] for n in ((2,), (3, 4)))
    singles = [r for r in set(ranks) if ranks.count(r) == 1]
    total, flush, straight, three, four, real = 0, [0] * 4, [0] * 10, [0] * 13, [0] * 13, 0
    house = dict.fromkeys(singles or [None], 0)  # 只有一个对子时，分别看补哪张单牌
    for drawn in itertools.combinations(deck, k):
        suits, now, new = [s for s, _ in kept + list(drawn)], [r for _, r in kept + list(drawn)], [r for _, r in drawn]
        total += 1
        for s in range(4):
            flush[s] += suits.count(s) >= 5
        for w in range(10):
            straight[w] += set(window[w]) <= set(now)
        for r in range(13):
            three[r] += now.count(r) >= 3
            four[r] += now.count(r) >= 4
        groups = sorted((now.count(r) for r in set(now)), reverse=True) + [0]
        real += groups[0] >= 3 and groups[1] >= 2
        for q in house:
            if trips:
                house[q] += bool(pairs) or len(trips) > 1 or any(r in new for r in singles)
            elif len(pairs) > 1:
                house[q] += any(r in new for r in pairs)
            else:
                house[q] += bool(pairs) and q is not None and pairs[0] in new and q in new
    return [[x / total for x in xs] for xs in (flush, straight, three, four, [max(house.values())], [real])]


def test_draw_probabilities_equal_enumeration(states):
    rng = random.Random(1)
    sample = rng.sample([o for _, o in states], 60)
    raw = encode(sample)
    hand, deck, *rest = parts(raw)
    pot = potentials(hand, deck, *rest)
    decode = lambda row: [(int(C["suit"][c]), int(C["rank"][c])) for c in row if C["ranks"][c].any()]
    for i in range(len(sample)):
        cards, pile = decode(hand[i]), decode(deck[i])
        for size in (1, 1, 1, 2):
            sub = rng.choice([j for j, m in enumerate(MASKS) if m.bit_count() == size and m < 1 << len(cards)])
            kept = [c for p, c in enumerate(cards) if not MASKS[sub] >> p & 1]
            k = int(pot["k"][i, sub])
            assert k == min(size, len(pile))
            *want, (real,) = brute(kept, pile, k)
            got = [pot[name][0][i, sub].tolist() for name in ("flush", "straight", "trips", "quads", "house")]
            for w, g in zip(want, got):
                assert g == pytest.approx(w, abs=2e-6)
            assert got[4][0] <= real + 2e-6  # 指定路线的概率不会高于真正凑成葫芦的概率


def test_known_discard_example():
    """training-plan 04a 的种子 423：两种弃法同花机会相同，葫芦机会不同。"""
    game = Game(Env(423))
    pot = potentials(*parts(encode([game.obs])))
    for position, house in ((7, 4 / 44), (1, 0.0)):
        sub = MASKS.index(1 << position)
        assert pot["flush"][0][0, sub].max().item() == pytest.approx(9 / 44)
        assert pot["house"][0][0, sub].item() == pytest.approx(house, abs=1e-6)


def test_rewards_match_the_table():
    hand = lambda points: ("hand_scored", "Flush", 1.0, 1.0, float(points))
    at = lambda chips, slot="Small", ante=1: {"chips": chips, "target": 300.0, "next_blind": slot, "ante": ante}
    passed, lost = ("blind_defeated", "x", 3), ("lost",)
    assert settle("small", at(0), [hand(240)]) == (pytest.approx(0.16), False, False)
    assert settle("small", at(240), [hand(112), passed]) == (pytest.approx(1.04), True, True)
    assert settle("small", at(240), [hand(0), lost]) == (0, True, False)
    assert settle("small", at(240), []) == (0, False, False)  # 弃牌
    assert settle("ante", at(0), [hand(400), passed]) == (0, False, True)
    assert settle("ante", at(0, "Big"), [hand(400), passed]) == (0, False, True)
    assert settle("ante", at(0, "Boss"), [hand(400), passed]) == (1, True, True)
    assert settle("ante", at(0, "Boss", 2), [hand(400), passed]) == (0, True, True)
    assert settle("ante", at(0, "Big"), [hand(1), lost]) == (0, True, False)


def test_gae_matches_the_table():
    run_gae = lambda r, v, end, last, lam: gae(*(torch.tensor(x)[:, None] for x in (r, v, end)), torch.tensor([last]), lam)[:, 0].tolist()
    assert run_gae([0.0, 0.0, 0.02], [0.0] * 3, [0.0, 0.0, 1.0], 9.0, 0.95) == pytest.approx([0.01805, 0.019, 0.02])
    assert run_gae([0.02], [0.1], [0.0], 0.4, 0.95) == pytest.approx([0.32])
    assert run_gae([0.02], [0.1], [1.0], 0.4, 0.95) == pytest.approx([-0.08])
    assert run_gae([0.0, 0.0, 0.0, 1.0], [0.0] * 4, [0.0, 0.0, 0.0, 1.0], 0.0, 1.0) == [1, 1, 1, 1]


def test_known_trajectories():
    """计划里核对过的 128 局：89 胜 39 负，250 个区间跨过了商店和选盲。"""
    games = [Game(Env(i)) for i in range(128)]
    crossed, wins = 0, 0
    for i, before, _, _, cleared in play_all(games, rule(True)):
        crossed += cleared and before["next_blind"] != "Boss"
        wins += cleared and before["next_blind"] == "Boss"
    assert (wins, crossed) == (89, 250)


def test_route_budgets():
    """04b 的路线表。"""
    assert Config(route="W").stages == [("small", False, 25_000), ("ante", True, 175_000), ("ante", False, 50_000)]
    assert Config(route="F").stages == [("ante", False, 250_000)]
    assert Config(route="M").stages == Config(route="W", warmup=0).stages == [("ante", True, 200_000), ("ante", False, 50_000)]


def test_planet_rule():
    """种子 4 首店 10 元，明牌有 3 元的地球；打过葫芦，B1 就买下即用。"""
    env = Env(4)
    env.step(("play_blind",))
    env.step(("play", 31))
    assert b1(env.observe(), env) == [("buy_and_use", 1), ("leave_shop",)]

    seen = []

    def build(obs, env):
        actions = b1(obs, env)
        if len(actions) == 2:  # 买的那张只给打得最多的牌型升一级
            env = env.clone()
            env.step(actions[0])
            main = max(HANDS, key=obs["times_played"].get)
            assert env.observe()["levels"] == {**obs["levels"], main: obs["levels"][main] + 1}
        seen.append(len(actions))
        return actions

    run(range(128), rule(True), build)
    assert set(seen) == {1, 2}  # 有买的店，也有没得买的店


def test_hidden_information_never_reaches_the_policy(states, net):
    sample = random.Random(2).sample(states, 200)
    base = net(features(encode([o for _, o in sample])))
    for seed in (11, 12):
        others = []
        for env, _ in sample:
            other = env.clone()
            other.resample_hidden(seed)
            others.append(other.observe())
        assert all((a == b).all() for a, b in zip(base[:4], net(features(encode(others)))))


def test_anchors_replay_and_launch_ratio(tmp_path):
    path = tmp_path / "anchors.jsonl"
    anchors = build_anchors(splits.ANCHOR_ROOTS[:64], rule(True), path)
    rows = {r["root"]: r for r in map(json.loads, path.read_text().splitlines())}
    assert len(rows) == 64 and sum(len(r["entries"]) for r in rows.values()) == len(anchors) > 100
    for a in anchors:
        env = Env(a.root)
        for action in rows[a.root]["prefix"][: a.offset]:
            env.step(tuple(action))
        assert env.observe()["next_blind"] == a.slot and env.observe() == a.env.observe() and env.legal_actions() == a.env.legal_actions()
        for e in (env, copy := a.env.clone()):
            e.resample_hidden(5)
            e.step(("play_blind",))
        assert env.observe() == copy.observe()
    launch = Launcher(1, anchors)
    for _ in range(400):
        entry, game = launch(True)
        assert entry == "new" or game.obs["next_blind"] == entry
    assert launch.count == {"new": 200, "Big": 100, "Boss": 100}


def test_fixed_entries_match_natural_arrival():
    """从 G2 自己走到的入口重抽未来再打，过关率应当和自然连打一致（Diagnostics 上 G2：大盲起 2891/4065，Boss 起 2891/3896）。"""
    anchors = build_anchors(splits.DIAGNOSTICS[:1024], rule(True))
    result = entries(anchors, rule(True))
    assert result == entries(anchors, rule(True))
    for slot, p in (("Big", 2891 / 4065), ("Boss", 2891 / 3896)):
        won, n = result[slot]
        assert n == sum(a.slot == slot for a in anchors) and abs(won / n - p) < 4 * (p * (1 - p) / n) ** 0.5


def test_replay_statistics():
    """G2 在 Diagnostics 上的回放统计：过关数与 04b 的阶段表一致，出牌弃牌总数与直接计数一致。"""
    roots, places = splits.DIAGNOSTICS, ("Small", "Big", "Boss")
    logs, stage = play(roots, rule(True))
    n, direct = tally(roots, logs, stage), run(roots, rule(True))
    assert [n[p, "games"] for p in places] == [4096, 4065, 3896] and [n[p, "won"] for p in places] == [4065, 3896, 2891]
    for key, total in (("play", direct["plays"].sum()), ("discard", direct["discards"].sum())):
        assert sum(n[p, key] for p in places) == total
    for p in places:
        assert sum(v for k, v in n.items() if k[:2] == (p, "hand")) == n[p, "play"] and sum(n[p, "used", k] for k in range(4)) == n[p, "games"]
    assert [n[f"shop-{p}", "visit"] for p in places[1:]] == [4065, 3896] and not n["shop-Big", "buy"]
    with pytest.raises(AssertionError):  # 记录和重放对不上要能发现
        tally(roots[:1], logs[:1], [stage[0] + 1])


def test_first_update(net):
    """更新前重算的概率和采样时一致；更新后各量有限；重置价值头不动策略。"""
    cfg = SimpleNamespace(epochs=1, minibatch=64, clip=0.2, value_coef=0.5, entropy_coef=0.01, max_grad=0.5)
    games = Games(16, Launcher(1), "ante", False)
    batch = collect(net, games, 16, 0.95)
    assert len(batch["act"]) == sum(games.ticks.values()) == 256
    assert ratio_error(net, batch, size=100) < 1e-5
    x = batch["x"]
    out = net(x)
    p = out.joint().exp()
    allowed = torch.cat([(x.valid[:, None] & torch.stack([torch.ones_like(x.can_discard), x.can_discard], 1)[..., None]).flatten(1), x.can_use], 1)
    assert (p.sum(1) - 1).abs().max() < 1e-5 and (p[~allowed] == 0).all() and allowed.gather(1, batch["act"][:, None]).all()
    before = [w.clone() for w in net.parameters()]
    update(net, torch.optim.Adam(net.parameters(), 1e-3), batch, cfg)
    assert any((a != b).any() for a, b in zip(before, net.parameters()))
    policy = net(x)
    net.reset_value()
    again = net(x)
    assert (policy.joint() == again.joint()).all() and (policy.value != again.value).any()


def test_paired_difference():
    r = run(splits.DIAGNOSTICS[:256], rule(True))
    same = paired(r, r)
    assert same["diff"] == 0 and same["only_a"] == same["only_b"] == 0
    g1 = run(splits.DIAGNOSTICS[:256], rule(False))
    d = paired(r, g1)
    assert d["diff"] == ((r["stage"] == 3).mean() - (g1["stage"] == 3).mean()) and d["ci"][0] < d["diff"] < d["ci"][1]
