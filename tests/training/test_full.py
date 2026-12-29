"""打完整对局（目标是第八底注）的数据约定：分底注给分和估价、巨蟒下手牌看得全、后面底注的样本从哪来、采样与重放一致。"""

import json
import math
import random
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env  # noqa: E402

from training.studies import full_evidence, study, whatif  # noqa: E402
from training import joint, splits  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.encoding import ANTE_COLS, BOSS, DEVICE, MASKS, N_HAND, N_SUB, NUMS, PICKS, SLOTS, TAROTS, WIDE, H, decks, encode, features, quick_features  # noqa: E402
from training.joint import Config, Deep, Track, credit, rollout, scales, train  # noqa: E402
from training.studies.journey import FORGED, INCOME, LEVELS, SORTS, bosses, equal_levels, fights, homes, journey, ledger, missed, overview, supply, tale, tarots, wealth  # noqa: E402
from training.models import Foresight, PlayNet, adopt, revive, shape, widen  # noqa: E402
from training.ppo import judge, ratio_error  # noqa: E402
from training.replay import play  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.runner import Game, by_value, play_all  # noqa: E402
from training.shopnet import MID_GLOB_F, ShopNet, visit  # noqa: E402
from training.tarot import _best, _peak, decide, look, pack, rows, search  # noqa: E402

BROKE, RISKY = 50, 51  # 候选特征里“会让钱清零”“有几张计分的玻璃牌”两列
SCALE = 119 + len(TAROTS) + len(ENHANCEMENTS) + 1  # 全局输入里“目标分调低了几倍”那一列
STRONG = {"levels": {h: 40 for h in HANDS}, "dollars": 30}  # 随机策略也能走到很后面


def steady(obs, rng=random, wild=0.0):
    """手写规则不认识“强制选中”和巨蟒，所以打 Boss 时改成打最高分，wild 的比例随便选，都从允许的选法里挑。"""
    (kinds, subs), x = chase(obs), features(encode(obs))
    for i, o in enumerate(obs):
        if o["next_blind"] == "Boss":
            kinds[i], subs[i] = 0, rng.choice(x.valid[i].nonzero()[:, 0].tolist()) if rng.random() < wild else int(x.score[i].argmax())
    return kinds, subs


@pytest.fixture(scope="module")
def games():
    """牌型等级很高的 60 局，一直打到底，每个底注都有局面。返回战斗中的观察。
    手牌超过 8 张的不要：只要混进一个，整批都得按 12 格展开，两千个局面要 7 GB 显存。那种局面另外测，见 test_wide.py。"""
    rng, seen = random.Random(0), []

    live = [Game(Env(r, {"levels": {h: 25 + r % 3 * 15 for h in HANDS}})) for r in range(60)]
    for _, o, *_ in play_all(live, lambda obs: steady(obs, rng, 0.3), "ante8"):
        if len(o["hand"]) <= N_HAND:
            seen.append(o)
    assert {o["ante"] for o in seen} == set(range(1, 9))
    return seen


def test_reward_curves():
    """各底注给多少分：形状对，合计是 1。"""
    assert worths("last", 8).tolist() == [0] * 7 + [1] and worths("flat", 4).tolist() == [0.25] * 4
    assert (worths("line2", 8) * 64).tolist() == pytest.approx([1, 3, 5, 7, 9, 11, 13, 15])
    w = worths("exp1.5", 8)
    assert (w[1:] / w[:-1]).tolist() == pytest.approx([1.5] * 7, abs=1e-5) and w.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        worths("cubic", 8)


def test_credit_of_many_antes():
    """各底注的优势互不影响：每一列等于单独算；先按底注算再加权，等于先加权再算。"""
    rng = np.random.default_rng(0)
    who = [np.sort(rng.choice(20, rng.integers(1, 20), replace=False)) for _ in range(30)]
    value, outcome, w = rng.random((sum(map(len, who)), 8)).astype(np.float32), rng.integers(0, 2, (20, 8)).astype(np.float32), worths("line2", 8)
    whole = credit(who, value, outcome, 0.95)
    for k in range(8):
        assert whole[:, k] == pytest.approx(credit(who, value[:, k], outcome[:, k], 0.95), abs=1e-6)
    assert whole @ w == pytest.approx(credit(who, value @ w, outcome @ w, 0.95), abs=1e-5)


def test_cleared_antes_count_as_won():
    """已经打过的底注，机会就是 1，算进总价值，也不再产生训练信号。"""
    torch.manual_seed(0)
    head = Foresight(5, 16, 8).to(DEVICE)
    w = torch.tensor(worths("exp1.5", 8), device=DEVICE)
    head.worth.copy_(w)
    ante = torch.tensor([1, 3, 8], device=DEVICE)
    value, view = head(torch.randn(3, 5, device=DEVICE), torch.eye(8, device=DEVICE)[ante - 1], torch.zeros(3, 3, device=DEVICE))
    for i, a in enumerate(ante.tolist()):
        assert (view.chance[i, : a - 1] == 1).all() and (view.chance[i, a - 1 :] < 1).all()
        assert w[: a - 1].sum() < value[i] < 1
    out = PlayNetOut(value, view)
    view.logit.retain_grad()
    judge(out, torch.rand(3, 8, device=DEVICE)).backward()
    assert ((view.logit.grad != 0) == (view.ahead > 0)).all()


class PlayNetOut:
    def __init__(self, value, view):
        self.value, self.view = value, view


def test_old_policy_keeps_its_play(games):
    """第二底注的策略装进分底注估价的网络：出什么、弃什么一模一样，塔罗牌目标也照旧。"""
    torch.manual_seed(3)
    old = PlayNet().to(DEVICE)
    torch.nn.init.normal_(old.value[-1].weight, std=0.1)
    new = adopt(PlayNet(goal=8).to(DEVICE), old.state_dict())
    new.far.worth.copy_(torch.tensor(worths("line2", 8)))
    raw = encode(games)
    x, ante = look(raw), raw.nums[:, NUMS.index("ante")]
    a, b = old(x), new(x)
    assert (a.joint() == b.joint()).all()
    early = rows(raw, (ante <= 2).nonzero()[:, 0])  # 旧策略只学过这两个底注
    n = len(early.cards)
    tarot = torch.randint(0, len(TAROTS), (n, 1), device=DEVICE)
    (aim, gain), (aim2, gain2) = search(old, early, tarot), search(new, early, tarot)
    assert n > 200 and (aim == aim2).float().mean() > 0.98 and ((gain > 1e-3) == (gain2 > 1e-3 / 50)).float().mean() > 0.8
    again = revive(PlayNet, new.state_dict())  # 存档能按原样建回来
    assert (again(x).value == b.value).all() and len(again.far.worth) == 8


def test_network_sees_the_ante(games):
    """第几底注是网络的输入，8 个底注各占一列。"""
    x = features(encode(games))
    assert (x.glob[:, ANTE_COLS].argmax(1) + 1).tolist() == [o["ante"] for o in games] and (x.glob[:, ANTE_COLS].sum(1) == 1).all()


def test_decks_match_plain_counting(games):
    """整副牌的构成：批量统计等于一张张数。暗牌也算在里面，因为自己的牌组是公开的。"""
    rng = random.Random(1)
    marked = [(s, r, *(rng.choice([None, *names]) for names in (ENHANCEMENTS, EDITIONS, SEALS))) for s in SUITS for r in range(2, 15)]
    obs = [Env(i, {"deck": rng.sample(marked, 45)} if i % 2 else None).observe() for i in range(20)] + rng.sample(games, 100)
    for o, *got in zip(obs, *(x.tolist() for x in decks(obs))):
        cards = [c for zone in ("hand", "unseen", "discard") for c in o[zone] if c]
        plain = [c for c in cards if c[2] != "m_stone"]
        count = lambda i, names: [sum(c[i] == n for c in plain if n is not None) for n in names]
        assert got == [count(0, SUITS), count(1, range(2, 15)), [sum(c[2] == e for c in cards) for e in ENHANCEMENTS],
                       [sum(c[i] == x for c in cards) for i, names in ((3, EDITIONS), (4, SEALS)) for x in names], len(cards)]  # fmt: skip


def at_boss_with(boss, start, n=20, **more):
    """把 n 局推进到第一底注的这个 Boss，停在第一次出牌前。"""
    out = []
    for i in range(n):
        env = Env(i, start, **more)
        env.set_boss(boss)
        game = Game(env)
        while game.obs and game.obs["next_blind"] != "Boss":
            kinds, subs = chase([game.obs])
            game.play("ante8", kinds[0], subs[0])
        if game.obs:
            out.append(game)
    assert len(out) > n // 2
    return out


def test_serpent_lets_the_hand_grow():
    """打巨蟒时每次固定补 3 张，选得少手牌就越来越多：只有会超过 WIDE 张的选法不让选，补牌数也和引擎一致。"""
    rng, moves, most = random.Random(2), 0, 0
    for game in at_boss_with("bl_serpent", {"levels": {h: 12 for h in HANDS}, "vouchers": ["v_grabber", "v_wasteful"]}, 50):
        while game.obs and game.obs["next_blind"] == "Boss" and game.obs["ante"] == 1:
            o = game.obs
            x = features(encode([o]))
            allowed = x.valid[0].nonzero()[:, 0].tolist()
            legal = {a[1] for a in game.env.legal_actions() if a[0] == "play"}
            assert {PICKS[s] for s in allowed} == {m for m in legal if len(o["hand"]) - m.bit_count() + 3 <= WIDE}
            weak = sorted(allowed, key=lambda s: (PICKS[s].bit_count(), x.score[0, s].item()))[:6]  # 选得少、得分低的，手牌才会多起来，也打得久一点
            sub = rng.choice(weak)
            game.play("ante8", int(o["discards_left"] > 0 and rng.random() < 0.8), sub)
            moves += 1
            if game.obs and game.obs["next_blind"] == "Boss":
                assert len(game.obs["hand"]) == len(o["hand"]) - PICKS[sub].bit_count() + 3 <= WIDE
                most = max(most, len(game.obs["hand"]))
    assert moves > 40 and most == WIDE


def test_ox_and_glass_columns_match_the_engine():
    """公牛：打出最常打的牌型，钱清零，候选特征事先标得出来。玻璃牌：标出的计分张数等于引擎多乘的倍数。"""
    rng, broke, glasses = random.Random(4), 0, set()
    for game in at_boss_with("bl_ox", {"levels": {h: 12 for h in HANDS}, "dollars": 30}, score_scale=20.0):  # 目标分调高，一手打不完
        x = features(encode([game.obs]))
        most = (x.kind[0] == H[game.obs["most_played"]]).nonzero()[:, 0].tolist()
        for sub in rng.sample(range(N_SUB), 8) + rng.sample(most, min(4, len(most))):
            env = game.env.clone()
            env.step(("play", MASKS[sub]))
            after = env.observe()
            if after["phase"] == "hand":  # 没打过，钱只会因为公牛变
                assert (after["dollars"] == 0) == bool(x.cand[0, 0, sub, BROKE])
                broke += after["dollars"] == 0
    assert broke > 5
    deck = [(s, r, "m_glass" if rng.random() < 0.5 else None, None, None) for s in SUITS for r in range(2, 15)]
    for i in range(30):
        env = Env(i, {"deck": deck})
        env.step(("play_blind",))
        o = env.observe()
        x, base = features(encode([o])), {h: m for h, m in zip(HANDS, [16, 14, 12, 8, 7, 4, 4, 4, 3, 2, 2, 1])}
        for sub in rng.sample(range(N_SUB), 10):
            hand = next(e for e in env.clone().step(("play", MASKS[sub]))[2] if e[0] == "hand_scored")
            n = round(x.cand[0, 0, sub, RISKY].item() * 5)
            assert hand[3] == base[hand[1]] * 2**n and x.cand[0, 1, sub, RISKY] == 0
            glasses.add(n)
    assert glasses >= {0, 1, 2, 3}


def test_packed_samples_unfold(games):
    """训练样本按紧凑写法存，展开后和当时看到的输入完全一样。"""
    start = {"consumables": ["c_justice", "c_sun"]}
    obs = random.Random(3).sample(games, 60) + [Game(Env(i, start)).obs for i in range(20)]
    raw = encode(obs)
    x = look(raw)
    y = pack(raw).open()
    assert x.can_use.any() and all((a == b).all() for a, b in zip(x, y))


@pytest.mark.skipif(DEVICE.type != "cuda", reason="只有显卡上才编译")
def test_compiled_code_agrees(games):
    """编译后的特征、得分预览、出牌决策：批量大小随便变，和逐步计算只差浮点误差。概率差一点点，PPO 的概率比就不准了。"""
    raw = encode((games * 3)[:2300])
    torch.manual_seed(0)
    net = PlayNet(goal=8).to(DEVICE)
    torch.nn.init.normal_(net.sub.weight, std=2.0)  # 让各个动作的概率拉开，误差才看得出来
    for n in (1, 1000, 1024, 1025, 2300):
        part = rows(raw, slice(n))
        for name, a, b in zip(features(part)._fields, features(part), quick_features(part)):
            assert a.shape == b.shape and torch.allclose(a.float(), b.float(), rtol=1e-5, atol=1e-6), name
        hand = part._replace(cards=part.cards[:, :N_HAND])
        assert torch.allclose(_best(hand), _peak(hand.cards, hand.nums))
        with torch.no_grad():
            quick, slow = decide(pack(part), net), net(look(part))
        likely = slow.joint() > -20
        assert (quick.joint() - slow.joint())[likely].abs().max() < 2e-4 and torch.allclose(quick.view.chance, slow.view.chance, atol=1e-5)


def test_rollout_to_the_end_equals_replay():
    """两个网络抽样打完整局（目标分调低，才有局能走到头）：每局过了第几底注、样本数都和从种子逐步重放得到的一致。"""
    torch.manual_seed(0)
    worth = torch.tensor(worths("line2", 8), device=DEVICE)
    play_net, shop_net = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    for net in (play_net, shop_net):
        net.far.worth.copy_(worth)
    roots, scale = splits.DIAGNOSTICS[:40], lambda i: (0.02, 0.2, 0.5)[i % 3]
    games = [Game(Env(r, STRONG, scale(i)), None) for i, r in enumerate(roots)]
    plays, shops = Track(100), Track(100)
    passed = rollout(play_net, shop_net, games, plays, shops, True, 0.01, 8)
    want, won = [], 0
    for i, (r, g) in enumerate(zip(roots, games)):
        env, last = Env(r, STRONG, scale(i)), 0
        for a in g.log:
            before = env.observe()
            events = env.step(a)[2]
            if before["phase"] == "hand" and before["next_blind"] == "Boss" and any(e[0] in ("blind_defeated", "won") for e in events):
                last = before["ante"]
        won += env.observe()["phase"] == "won"
        want.append(last)
    assert passed.tolist() == want and won == want.count(8) > 3 and len(set(want)) > 3
    outcome = (passed[:, None] > np.arange(8)).astype(np.float32)
    for track, net in ((plays, play_net), (shops, shop_net)):
        b = track.batch(outcome, 0.95, worth)
        assert len(b["act"]) == sum(map(len, track.who)) and ratio_error(net, b, [len(w) for w in track.who]) < 1e-4
        assert torch.allclose(b["adv"], (b["ret"] - b["value"]) @ worth, atol=1e-5)
        last = {i: row for row, i in enumerate(np.concatenate(track.who))}
        for i, row in last.items():  # 每局本方最后一次决策的目标就是整局结果
            assert b["ret"][row].tolist() == pytest.approx(outcome[i].tolist(), abs=1e-5)


def test_games_from_later_antes():
    """从后面的底注接着打：只存第 3 底注以后的开头；换了看不见的部分，看得见的不变；前面的底注算已经过了。"""
    deep = Deep(5)
    for _ in play_all([Game(Env(r, STRONG), None, deep.watch) for r in range(40)], steady, "ante8", lambda obs, envs: [by_value(o, e)[0] for o, e in zip(obs, envs)]):
        pass
    assert all(d and all((o := e.observe())["ante"] == a and o["next_blind"] == "Small" and o["phase"] == "blind_select" for e in d) for a, d in deep.doors.items() if a < 7)
    antes, games = deep.launch(60)
    ready = {a for a, d in deep.doors.items() if len(d) >= 20}
    assert set(antes) == ready and [g.obs["ante"] for g in games] == antes and len(ready) >= 4
    torch.manual_seed(1)
    passed = rollout(PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE), games, Track(100), Track(100), True, 0.01, 8)
    assert all(p >= a - 1 for p, a in zip(passed, antes)) and any(p >= a for p, a in zip(passed, antes))
    before = {a: r.copy() for a, r in deep.recent.items()}
    deep.learn(antes, passed)
    for a in ready:
        mine = [p >= a for p, b in zip(passed, antes) if a == b]
        assert deep.recent[a].tolist() == pytest.approx([before[a][0] * 0.8 + sum(mine), before[a][1] * 0.8 + len(mine)])
    assert Deep(5).launch(10) == ([], [])


def test_lowered_targets():
    """调低目标分的对局：只有后面那些局调低，倍数在范围内，两个网络都看得到倍数。"""
    cfg = Config(games=5, easy=200)
    x = scales(cfg, 0.05, 3)
    assert (x[:5] == 1).all() and len(x) == 205 and 0.05 <= x[5:].min() < 0.06 and 0.9 < x[5:].max() <= 1
    assert 0.4 < (x[5:] < 0.05**0.5).mean() < 0.6 and (x == scales(cfg, 0.05, 3)).all() and (x != scales(cfg, 0.05, 4)).any()
    game = Game(Env(1, None, 0.25), None)
    assert game.obs["target"] == 75 and features(encode([game.obs])).glob[0, SCALE] == -0.5
    while game.obs["phase"] == "hand":
        game.play("ante8", 0, features(encode([game.obs])).score.argmax(1).item())
    assert visit(None, [game.obs], [game.env])[1].glob[0, MID_GLOB_F] == -0.5


def test_training_runs_end_to_end(tmp_path, monkeypatch):
    """小规模走一遍完整流程：新局、接着打的局、调低目标分的局都有，记录和存档都写得出来、读得回去。"""
    first = tmp_path / "first"
    first.mkdir()
    torch.manual_seed(0)
    torch.save({"net": PlayNet().state_dict(), "shop": ShopNet().state_dict(), "config": {"width": 64}}, first / "policy_1.pt")
    monkeypatch.setattr(joint, "snapshot", lambda run: torch.load(first / "policy_1.pt", map_location=DEVICE))
    monkeypatch.setattr(splits, "DEV_PILOT", range(1_100_000, 1_100_012))
    cfg = Config(tag="x", dev="pilot", updates=2, games=6, practice=0, tarot=1, goal=8, curve="line2", warm=1, easy=6, ease=0.02, deep=4, minibatch=256, shop_minibatch=64)
    assert cfg.name.startswith("T8-")
    train(cfg, tmp_path)
    torch.use_deterministic_algorithms(False)
    rows, evals = ([json.loads(line) for line in (tmp_path / f"{f}.jsonl").read_text().splitlines()] for f in ("metrics", "evals"))
    assert [r["update"] for r in rows] == [1, 2] and [e["update"] for e in evals] == [0, 2] and all(len(e["antes"]) == 8 for e in evals)
    assert rows[0]["play"]["kl"] == pytest.approx(0, abs=1e-6)  # 第一次更新只校准价值头，策略不动
    a, b = (torch.load(tmp_path / f"policy_{u}.pt", map_location=DEVICE) for u in (0, 2))
    assert torch.allclose(a["net"]["far.worth"], torch.tensor(worths("line2", 8), device=DEVICE)) and (a["net"]["sub.weight"] != b["net"]["sub.weight"]).any()
    assert len(revive(PlayNet, b["net"]).far.worth) == 8 and len(revive(ShopNet, b["shop"]).far.worth) == 8


def test_bigger_networks_start_identical(games):
    """加宽、加注意力之后，刚开始的行为和原来一样；新加的部分收得到训练信号；存档能按原样建回来。"""
    torch.manual_seed(0)
    small = [PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)]
    for net in small:
        net.far.worth.copy_(torch.tensor(worths("line2", 8)))
    x = look(encode(random.Random(6).sample(games, 60)))
    shops = [g for r in range(40) if (g := Game(Env(r, STRONG), None)) for _ in range(4) if g.obs["phase"] == "hand" and g.play("ante8", *(v[0] for v in steady([g.obs])))]
    shops = [g for g in shops if g.obs and g.obs["phase"] == "shop"]
    _, v = visit(small[0], [g.obs for g in shops], [g.env for g in shops], True)
    assert len(shops) > 30
    for d, layers in ((96, 0), (64, 1), (96, 2)):
        for cls, old, y in ((PlayNet, small[0], x), (ShopNet, small[1], v)):
            net = widen(old, cls(d, 8, layers).to(DEVICE))
            a, b = old(y), net(y)
            assert torch.allclose(a.joint().exp(), b.joint().exp(), atol=1e-5) and torch.allclose(a.value, b.value, atol=1e-5)
            (b.joint()[:, 0].sum() + judge(b, torch.zeros_like(b.view.chance))).backward()
            heard = dict(net.named_parameters())
            if d > old.d:  # 新神经元到旧神经元的连接从 0 开始，但有梯度，练得动
                w = heard["mid.weight" if cls is PlayNet else "score.0.weight"]
                assert not w[: old.d, old.d : d].any() and w.grad[: old.d, old.d : d].any()
            assert all(heard[f"mix.{i}.{part}.weight"].grad.any() for i in range(layers) for part in ("out", "think.3"))
            again = revive(cls, net.state_dict())
            assert shape(net.state_dict()) == {"d": d, "goal": 8, "layers": layers, "plans": False} and torch.equal(again(y).value, b.value)


def test_journey_adds_up():
    """按底注分开的统计：次数和动作记录对得上，钱的进出对得上，表格里没有漏掉走到过的底注。"""
    torch.manual_seed(4)
    net, shop_net, roots = PlayNet().to(DEVICE), ShopNet().to(DEVICE), splits.DIAGNOSTICS[:60]

    def wander(obs, envs):  # 商店里按概率抽动作，刷新、拆包、用牌都会出现
        slots, x = visit(net, obs, envs, True)
        with torch.no_grad():
            return [row[i] for row, i in zip(slots, torch.distributions.Categorical(logits=shop_net(x).logp).sample().tolist())]

    logs, stage = play(roots, steady, None, "ante8", shop=wander)
    n, again = journey(roots, logs)
    assert (stage == again).all() and stage.max() >= 4
    total = lambda *k: sum(v for key, v in n.items() if key[1:] == k)
    acts = [a[0] for log in logs for a in log]
    for kind in ("play", "discard"):
        assert sum(total(slot, kind) for slot in SLOTS) == acts.count(kind)
    assert sum(total("hand", h) for h in HANDS) == acts.count("play") and all(total("hand", h) == sum(total(s, "hand", h) for s in SLOTS) for h in HANDS)
    assert 0 < total("high", "no discards") <= total("hand", "High Card") <= total("high", "cards") <= 5 * total("hand", "High Card")
    assert sum(total(slot, "real") for slot in SLOTS) == acts.count("play") - total("hand", "High Card") > 0
    assert total("start") == sum(1 + s // 3 for s in stage) and total("visits") == stage.sum() == acts.count("leave_shop")
    assert total("buy", "reroll") == acts.count("reroll") and total("buy", "celestial") + total("buy", "arcana") == acts.count("open_pack")
    assert sum(total("boss", b, "won") for b in BOSS) == total("Boss", "won") == sum(s // 3 for s in stage)
    # 货源：每次看到新货架数一遍，买到的不会比出现的多；每家店 2 个卡包，每次货架最多 2 张
    offer, take = (lambda k: total("offer", k)), (lambda k: total("take", k))
    assert take("main") + take("other") == total("buy", "planet") and take("tarot") == total("buy", "tarot")
    assert all(take(k) <= offer(k) for k in SORTS) and sum(offer(k) for k in ("celestial", "arcana", "standard", "spectral")) == 2 * stage.sum()
    assert sum(offer(k) for k in ("main", "other", "tarot")) == 2 * (total("visits") + total("buy", "reroll"))
    assert total("drawn", "main") + total("drawn", "other") >= total("buy", "celestial") * 0.9
    assert sum(total("got", t) for t in TAROTS) == total("buy", "tarot") + sum(total("used", t, "pack") for t in TAROTS)
    assert all(total("got", t) <= total("seen", t) for t in TAROTS) and sum(total("seen", t) for t in TAROTS) > offer("tarot") > 0
    # 账：开局的钱 + 各项收入 − 各项花费 = 结束时的钱
    income, paid = (sum(v for k, v in n.items() if k[1] == what) for what in ("income", "paid"))
    begin = end = rise = 0
    for root, log in zip(roots, logs):
        env = Env(root)
        begin += env.observe()["dollars"]
        tops = 1
        for action in log:
            tops = max(env.observe()["levels"].values()) if action[0] == "play_blind" else tops
            env.step(action)
        end += env.observe()["dollars"]
        rise += tops - 1
    lost = sum(v for k, v in n.items() if k[1] == "unsettled")  # 输掉的那场战斗里的得失，不归到任何一家店
    assert begin + income + lost - paid == end and income > 0 and paid == sum(v for k, v in n.items() if k[1:] == ("spent",))
    assert rise == total("grown") > 0 and sum(v for k, v in n.items() if k[1] == "fool") == sum(total("used", "c_fool", w) for w in ("hand", "shop", "pack"))
    assert {k[2] for k in n if k[1] == "income"} == set(INCOME) - {"burn"}  # 没有开放幻灵包，不会有火祭
    for group in (LEVELS, FORGED):  # 按家底分的几类不重不漏
        for a in (1, 2):
            won, begun = (sum(x) for x in zip(*homes(n, a, group).values()))
            assert (won, begun) == (n[a, "Boss", "won"], n[a, "start"])
    # 一局的流水：开打几个盲注就几行，出牌和弃牌的次数一次不漏；没过关的只可能是最后一行
    for root, log, passed in zip(roots, logs, stage):
        rows, acts = tale(root, log), [a[0] for a in log]
        assert len(rows) == acts.count("play_blind") == min(passed + 1, 24)
        assert sum(r[3] for r in rows) == acts.count("discard")
        assert sum(len([x for x in r[2].split("，") if not x.startswith("用")]) for r in rows) == acts.count("play")
        number = lambda x: int(x.replace(",", ""))
        assert [number(r[4]) >= number(r[1]) for r in rows] == [True] * passed + [False] * (len(rows) - passed)
    text = "\n".join([*overview(n, len(roots)), *fights(n), *ledger(n), *supply(n), *wealth(n, least=1), *tarots(n), *bosses(n, least=1)])
    assert "第 1 底注" in text and "打出同花的比例" in text and "收入：利息" in text and "花在刷新" in text


def same(obs, mask, kind):
    """这 5 张还是不是这种牌型。"""
    cards = [c for i, c in enumerate(obs["hand"]) if mask >> i & 1]
    if kind == "Flush":
        return len({c[0] for c in cards}) == 1
    ranks = sorted(c[1] for c in cards)
    return len(set(ranks)) == 5 and (ranks[4] - ranks[0] == 4 or ranks == [2, 3, 4, 5, 14])


def test_marks_in_real_hands(monkeypatch):
    """玻璃牌、钢铁牌在正经牌型里用上多少：手里几张、打出去几张，和逐手数出来的一样。"""
    start = {"deck": [(s, r, {14: "m_glass", 2: "m_steel"}.get(r), None, None) for s in SUITS for r in range(2, 15)]}
    live, mine = [Game(Env(r, start)) for r in range(20)], Counter()
    for _ in play_all(live, steady, "ante8"):
        pass
    for root, game in enumerate(live):
        env = Env(root, start)
        for action in game.log:
            obs, events = env.observe(), env.step(action)[2]
            if action[0] == "play" and "High Card" not in [e[1] for e in events if e[0] == "hand_scored"]:
                for i, card in enumerate(obs["hand"]):
                    if card and card[2] and not card[6]:
                        mine["real in", card[2]] += 1
                        mine["real out", card[2]] += action[1] >> i & 1
                        line = [e for e in events if e[0] == "hand_scored" and e[1] in ("Straight", "Flush")]
                        if line and card[2] == "m_glass":  # 换进去以后还是同样的牌型，才算漏用
                            swaps = [action[1] ^ 1 << i ^ 1 << j for j, c in enumerate(obs["hand"]) if c and action[1] >> j & 1 and c[2] != "m_glass"]
                            mine["line", "in"] += 1
                            mine["line", "out"] += action[1] >> i & 1
                            mine["line", "missed"] += not action[1] >> i & 1 and any(same(obs, swap, line[0][1]) for swap in swaps)
    monkeypatch.setattr("training.studies.journey.Env", lambda root, _, scale: Env(root, start, scale))
    n, _ = journey(range(20), [game.log for game in live])
    assert mine["real out", "m_glass"] > 20 and mine["real in", "m_steel"] > mine["real out", "m_steel"] > 0
    assert mine == Counter({(way, m): sum(v for k, v in n.items() if k[2:] == (way, m)) for way, m in mine})
    # 漏用的判断：顺子里点数相同、同花里花色相同的玻璃牌才换得进去；失效的、盖着的不算
    card = lambda suit, rank, mark=None, off=False: (suit, rank, mark, None, None, False, off)
    spare = [card("Clubs", 7, "m_glass"), card("Hearts", 2, "m_glass"), card("Hearts", 7), card("Clubs", 8, "m_glass", True), None]
    assert missed("Straight", [card("Spades", r) for r in (5, 6, 7, 8, 9)], spare) == 1 == missed("Flush", [card("Hearts", r) for r in (3, 5, 8, 9, 12)], spare)
    assert missed("Straight", [card("Spades", r, "m_glass" if r == 7 else None) for r in (5, 6, 7, 8, 9)], spare) == 0
    assert missed("Flush", [None] * 5, spare) == 0 and missed("Flush", [None, *(card("Hearts", r) for r in (5, 8, 9, 12))], spare) == 1


def test_equal_levels():
    """造一批局，过关的对数几率是 0.5×等级 + 0.25×玻璃 − 2，看能不能算回“1 张玻璃相当于 0.5 级，钢铁没用”。"""
    n = Counter()
    for top in range(1, 12):
        for glass in range(4):
            for steel in range(3):
                n[4, "home", (top, glass, steel), "games"] = 1000
                n[4, "home", (top, glass, steel), "won"] = 1000 / (1 + math.exp(-(0.5 * top + 0.25 * glass - 2)))
    (glass, wide), (steel, _) = equal_levels(n, 4)
    assert abs(glass - 0.5) < 1e-6 and abs(steel) < 1e-6 and 0.01 < wide < 0.1


def test_gifts_and_wrong_antes(monkeypatch):
    """白送和说错底注：送了东西牌局才变；说错底注只骗网络，引擎里的底注和目标分不变。"""
    heard, offers = [], []

    def choose(obs):
        heard.extend(o["ante"] for o in obs)
        return steady(obs)

    monkeypatch.setattr(full_evidence, "policy", lambda run: choose)
    def leave(obs, envs):
        offers.extend((o["ante"], o["targets"]) for o in obs)
        return [("leave_shop",)] * len(obs)

    monkeypatch.setattr(full_evidence, "store", lambda run: leave)
    roots = splits.DIAGNOSTICS[:40]
    base = full_evidence.climb("", roots)
    assert set(heard) == set(range(1, max(base) // 3 + 2)) and (base == full_evidence.climb("", roots)).all()
    heard.clear()
    lied = full_evidence.climb("", roots, play_told=7)
    assert set(heard) == {7} and (lied == base).all()  # 手写规则不看底注，所以结果一样
    offers.clear()
    lied = full_evidence.climb("", roots, shop_told=8)
    assert {(a, t[0]) for a, t in offers} == {(8, 50_000)} and (lied == base).all()  # 底注和目标分一起换
    strong = full_evidence.climb("", roots, start={"levels": {h: 12 for h in HANDS}})
    # 新旧拼接：每个局面只问该管这个底注的那个策略，顺序不乱
    first, then = (lambda obs: ([1] * len(obs), [o["i"] for o in obs])), (lambda obs: ([2] * len(obs), [o["i"] for o in obs]))
    states = [{"ante": a, "i": i} for i, a in enumerate((1, 3, 2, 8, 2))]
    assert full_evidence.relay(first, then)(states) == ((1, 2, 1, 2, 1), (0, 1, 2, 3, 4))
    buy = lambda who: lambda obs, envs: [(who, o["i"], e) for o, e in zip(obs, envs)]
    assert full_evidence.relay(buy("旧"), buy("新"))(states, "abcde") == [("旧", 0, "a"), ("新", 1, "b"), ("旧", 2, "c"), ("新", 3, "d"), ("旧", 4, "e")]
    assert full_evidence.gain(strong, base)[0] > 0.5
    for start in full_evidence.STARTS.values():
        Env(5, start)


def test_every_boss_has_a_description():
    """报告里每种会遇到的 Boss 都有一句话说明。"""
    assert set(study.BOSS) >= set(BOSS)


def test_moving_a_state_to_another_ante(games, monkeypatch):
    """“同一个局面换个底注”：只有底注和目标分变，比例不变；搬回原来的底注等于没动。"""
    base = whatif.amounts()
    assert base[1] == 300 and base[8] == 50_000 and list(base) == sorted(base)
    for o in random.Random(7).sample(games, 50):
        other = whatif.moved(o, 5, base)
        assert other["target"] / o["target"] == pytest.approx(base[5] / base[o["ante"]]) and other["chips"] / other["target"] == pytest.approx(o["chips"] / o["target"])
        assert {k for k in o if o[k] != other[k]} <= {"ante", "target", "targets", "chips"} and whatif.moved(o, o["ante"], base) == o
