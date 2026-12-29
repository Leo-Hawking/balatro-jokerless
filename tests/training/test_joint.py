"""出牌和商店一起训练的数据约定：两方各算各的优势、商店动作合法、看不到隐藏信息、Boss 练习、采样与重放一致。"""

import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import HANDS, Env  # noqa: E402

from training import splits  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.studies.bosses import beat, doors, fights, searched  # noqa: E402
from training.encoding import BOSS_ANTE, DEVICE  # noqa: E402
from training.evaluate import run  # noqa: E402
from training.joint import BOSSES, Config, Practice, Track, credit, rollout  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.ppo import ratio_error, update  # noqa: E402
from training.studies.probe import STRAIGHTS, ranked, reroll  # noqa: E402
from training.replay import SLOT, play, tally  # noqa: E402
from training.runner import PLANET_HAND, Game, by_value, play_all  # noqa: E402
from training.shopnet import N_CHOICES, PACKS, ShopNet, choices, encode_visits, shopping  # noqa: E402
from training.studies.study import full_name, habits, limits, money, study  # noqa: E402


def as_shop(rule):
    """把固定规则包成商店网络的样子。"""
    return lambda obs, envs: [rule(o, e)[0] for o, e in zip(obs, envs)]


@pytest.fixture(scope="module")
def visits():
    """乱买东西的 200 局里遇到的全部商店和拆包局面。返回 (环境副本, 观察)。"""
    rng, seen = random.Random(0), []

    def shop(obs, envs):
        seen.extend((e.clone(), o) for o, e in zip(obs, envs))
        return [rng.choice([a for a in choices(o, e) if a]) for o, e in zip(obs, envs)]

    for _ in play_all([Game(Env(r), None) for r in splits.DIAGNOSTICS[:200]], chase, "ante2", shop):
        pass
    assert len(seen) > 1500 and sum(o["phase"] == "planet_pack" for _, o in seen) > 50
    return seen


def test_run_names():
    """起点有训练种子的，名字里只留种子；起点是几份取平均的，写成哪一代、哪一份的平均，不同的父模型不会写进同一个文件夹。"""
    name = lambda start, tag="next": Config(start=start, seed=161, tag=tag, goal=8, tarot=1).name
    assert name("T8-T8112-s121-wide", "main") == "T8-T8121-s161-main"  # 和存下来的那些运行名一致
    assert name("T8-T8121-mean-main") == "T8-T8121meanmain-s161-next"
    assert name("T8-T8121meanmain-mean-next") == "T8-T8121meanmainmeannext-s161-next"
    assert len({name(f"T8-T8121-mean-{tag}") for tag in ("main", "flush", "same")} | {name("T8-T8112-s121-wide")}) == 4


def test_credit_by_hand():
    """计划 03 的手算例子：买、离店、开打后打过 Boss，价值都是 0，优势是 0.95²、0.95、1。中间另一方走多少步都不影响。"""
    who = [np.array([0]), np.array([0]), np.array([0])]
    assert credit(who, np.zeros(3), np.array([1.0]), 0.95) == pytest.approx([0.9025, 0.95, 1])
    # 有价值时：最后一步看结果，前一步看下一次本方决策的价值
    assert credit(who, np.array([0.2, 0.5, 0.6]), np.array([0.0]), 0.0) == pytest.approx([0.3, 0.1, -0.6])
    assert credit(who, np.array([0.2, 0.5, 0.6]), np.array([1.0]), 1.0) == pytest.approx([0.8, 0.5, 0.4])  # λ=1 就是结果减价值


def test_credit_matches_per_game_gae():
    """许多长短不一、交错进行的对局：整批算出来的优势等于每局单独按 GAE 定义算的。"""
    rng = np.random.default_rng(0)
    n, lam = 40, 0.95
    left, who, order = rng.integers(0, 12, n), [], {i: [] for i in range(n)}
    while left.any():
        games = rng.permutation(np.flatnonzero((left > 0) & (rng.random(n) < 0.7)))
        left[games] -= 1
        who.append(games)
    value, outcome = rng.random(sum(map(len, who))), rng.integers(0, 2, n).astype(float)
    for row, i in enumerate(np.concatenate(who)):
        order[i].append(row)
    adv = credit(who, value, outcome, lam)
    for i, rows in order.items():
        v = [*value[rows], outcome[i]]
        delta = np.diff(v)
        for k, row in enumerate(rows):
            assert adv[row] == pytest.approx(sum(lam**j * d for j, d in enumerate(delta[k:])), abs=1e-5)


def test_choices_are_exactly_the_allowed_actions(visits):
    """能选的正好是引擎允许的：买得起的明牌星球、天体包、刷新、离店；拆包时必须拿一张，拿了就升级。"""
    kinds = set()
    for env, o in visits:
        mine, legal = [a for a in choices(o, env) if a], env.legal_actions()
        kinds |= {a[0] for a in mine}
        if o["phase"] == "planet_pack":
            assert len(mine) == len(o["pack"]) > 0
            for a in mine:
                trial = env.clone()
                trial.step(a)
                assert sum(trial.observe()["levels"].values()) > sum(o["levels"].values())
            continue
        want = {a for a in legal if a[0] in ("reroll", "leave_shop")}
        want |= {a for a in legal if a[0] == "buy_and_use" and o["shop"][a[1]][0] in PLANET_HAND}
        want |= {a for a in legal if a[0] == "open_pack" and "celestial" in o["shop_packs"][a[1]][0]}
        assert set(mine) == want and ("leave_shop",) in mine
    assert kinds == {"buy_and_use", "open_pack", "reroll", "leave_shop", "pick"} and len(PACKS) == 8


def test_shop_network_input(visits):
    """重抽看不见的未来，输入不变；货架换个顺序，每样东西的概率跟着换，不受位置影响。"""
    torch.manual_seed(0)
    net, sample = ShopNet().to(DEVICE), random.Random(1).sample(visits, 300)
    torch.nn.init.normal_(net.score[-1].weight)
    slots = [choices(o, e) for e, o in sample]
    x = encode_visits([o for _, o in sample], slots)
    others = []
    for env, _ in sample:
        other = env.clone()
        other.resample_hidden(5)
        others.append(other)
    y = encode_visits([e.observe() for e in others], [choices(e.observe(), e) for e in others])
    assert all((a == b).all() for a, b in zip(x, y))
    order = torch.randperm(N_CHOICES, device=DEVICE)
    a, b = net(x), net(x._replace(item=x.item[:, order], valid=x.valid[:, order]))
    p, q = a.logp.exp()[:, order], b.logp.exp()
    assert torch.allclose(p, q, atol=1e-5) and torch.allclose(a.value, b.value, atol=1e-5)
    assert (a.logp.exp()[~x.valid] == 0).all() and not x.valid[:, 8:].any()  # 后面的格子只有加了塔罗牌、优惠券才用到


def test_new_shop_path_equals_old():
    """商店改成停下来问，同一条规则打出来的每局结果与原来在内部执行的一模一样。"""
    roots = splits.DIAGNOSTICS[:256]
    old, new = run(roots, chase, by_value, "ante2"), run(roots, chase, None, "ante2", as_shop(by_value))
    assert all((old[k] == new[k]).all() for k in old)


def test_ranked_rules_match_by_value():
    """参数化的手写规则用原来的排序时，每一步都和“按价值买”一样；加上刷新时，每一步都和 reroll 一样。换了排序才会不同。"""
    order, seen = ("Flush", "Pair", "Two Pair", "Straight", "Full House", "Three of a Kind", "High Card"), []

    def watch(obs, envs):
        seen.extend((e.clone(), o) for o, e in zip(obs, envs))
        return as_shop(reroll(5))(obs, envs)

    for _ in play_all([Game(Env(r), None) for r in splits.DIAGNOSTICS[:200]], chase, "ante2", watch):
        pass
    assert len(seen) > 1000
    for same, rule in ((ranked(order, 1), by_value), (ranked(order, 1, 5), reroll(5))):
        assert all(same(o, e) == rule(o, e) for e, o in seen)
    changed = STRAIGHTS["只把顺子提到第二"]
    assert 0 < sum(changed(o, e) != by_value(o, e) for e, o in seen) < len(seen) / 2


def test_rollout_equals_replay():
    """两个网络抽样打完的局：样本数、自由决策数、结果都与从根种子逐步重放得到的一致；重算概率比为 1。"""
    torch.manual_seed(0)
    play_net, shop_net, roots = PlayNet().to(DEVICE), ShopNet().to(DEVICE), splits.DIAGNOSTICS[:120]
    start = {"levels": {h: 12 for h in HANDS}}  # 随机策略也能走远
    games = [Game(Env(r, start), None) for r in roots]
    plays, shops = Track(500), Track(100)  # 故意留小，检查自动加大
    won = (rollout(play_net, shop_net, games, plays, shops) >= 2).astype(np.float32)
    assert 5 < won.sum() < len(roots) and all(g.obs is None for g in games)
    count, free, beat = {"play": 0, "shop": 0}, 0, []
    for r, g in zip(roots, games):
        env, passed = Env(r, start), 0
        for a in g.log:
            before = env.observe()
            if before["phase"] in ("shop", "planet_pack"):
                count["shop"] += 1
                free += sum(x is not None for x in choices(before, env)) > 1
            count["play"] += a[0] in ("play", "discard")
            passed += any(e[0] == "blind_defeated" for e in env.step(a)[2])
        beat.append(passed == 6)
    assert (won == np.array(beat, float)).all()
    a, b = plays.batch(won, 0.95), shops.batch(won, 0.95)
    assert (len(a["act"]), len(b["act"]), int(b["free"].sum())) == (count["play"], count["shop"], free)
    assert ratio_error(play_net, a, [len(w) for w in plays.who]) < 1e-5 and ratio_error(shop_net, b, [len(w) for w in shops.who]) < 1e-5
    last = {}
    for row, i in enumerate(np.concatenate(shops.who)):
        last[i] = row
    for i, row in last.items():  # 每局最后一次商店决策的目标就是整局结果
        assert b["ret"][row].item() == pytest.approx(won[i], abs=1e-5)


def test_forced_steps_do_not_move_the_policy(visits):
    """没得选的商店步：改它们的优势，不影响策略部分的更新。"""
    sample = [v for v in visits if v[1]["phase"] == "shop"]
    slots = [choices(o, e) for e, o in sample]
    x = encode_visits([o for _, o in sample], slots)
    free = (x.valid.sum(1) > 1).float()
    assert 0 < free.sum() < len(free)
    cfg = SimpleNamespace(epochs=1, minibatch=len(free), clip=0.2, value_coef=0.0, entropy_coef=0.0, max_grad=0.5)
    after = []
    for noise in (0.0, 100.0):
        torch.manual_seed(3)
        net = ShopNet().to(DEVICE)
        with torch.no_grad():
            logp = net(x).logp
        act = logp.argmax(1)
        adv = torch.randn(len(free), device=DEVICE)
        batch = {"x": x, "act": act, "logp": logp.gather(1, act[:, None])[:, 0], "adv": adv + noise * (1 - free), "ret": adv, "value": adv, "free": free}
        update(net, torch.optim.Adam(net.parameters(), lr=1e-3), batch, cfg)
        after.append([p.detach().clone() for p in net.parameters()])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*after))


def test_boss_practice():
    """练习场只收第二底注 Boss 门口的局面；换上的 Boss 对得上；胜负难料的 Boss 抽得多；第一底注的 Boss 不会混进来。"""
    gym = Practice(3)
    for _ in play_all([Game(Env(r), None, gym.watch) for r in splits.DIAGNOSTICS[:256]], chase, "ante2", as_shop(by_value)):
        pass
    assert len(gym.doors) > 100
    assert all((o := e.observe())["phase"] == "blind_select" and (o["ante"], o["next_blind"]) == (2, "Boss") for e in gym.doors)
    assert len(BOSSES) == 18 and all(BOSS_ANTE[b] <= 2 for b in BOSSES)
    bosses, fights = gym.launch(400)
    for boss, g in zip(bosses, fights):
        assert (g.obs["phase"], g.obs["ante"], g.obs["next_blind"], g.obs["blinds"][2]) == ("hand", 2, "Boss", boss)
    for _ in range(30):  # 一种必输、一种必胜、一种对半
        gym.learn(["bl_flint"] * 20 + ["bl_head"] * 20 + ["bl_fish"] * 20, [0] * 20 + [1] * 20 + [0, 1] * 10)
    bosses, _ = gym.launch(3000)
    sure = [bosses.count("bl_flint"), bosses.count("bl_head")]  # 按权重算，两种各约 14 场，对半的约 190 场
    assert min(sure) > 3 and bosses.count("bl_fish") > 5 * max(sure)


def test_replay_with_shop_network():
    """商店网络打的局也能从根种子逐步重放，星球数等于升级数。"""
    torch.manual_seed(1)
    shop, roots = shopping(ShopNet().to(DEVICE)), splits.DIAGNOSTICS[:64]
    logs, stage = play(roots, chase, None, "ante2", shop=shop)
    direct = run(roots, chase, None, "ante2", shop)
    assert (stage == direct["stage"]).all()
    n = tally(roots, logs, stage)
    assert sum(v for k, v in n.items() if k[1:] == ("buy",)) == sum(sum(a[0] in ("buy_and_use", "pick") for a in log) for log in logs) > 0


def test_ledger_balances():
    """细账对得上：进店的钱减花掉的等于离店的钱，上一家离店加收入等于下一家进店；买到的比例不超过 1；Boss 场数等于实际开打数。"""
    torch.manual_seed(2)
    roots, net = splits.DIAGNOSTICS[:150], ShopNet().to(DEVICE)
    torch.nn.init.normal_(net.score[-1].weight)  # 各种东西都会买一些
    for build, shop in ((by_value, None), (None, shopping(net))):
        logs, stage = play(roots, chase, build, "ante2", shop=shop)
        n = study(roots, logs)
        places = list(SLOT)[1:]
        for p in places:
            assert n[p, "enter"] - sum(n[p, "spent", k] for k in ("planet", "celestial", "reroll")) == n[p, "leave"]
            for h in HANDS:
                assert n[p, "buy", "planet", h] <= n[p, "offer", "planet", h] <= n[p, "seen", "planet", h]
            assert n[p, "buy", "celestial", None] <= n[p, "offer", "celestial", None]
        assert n["Big", "enter"] == 4 * n["Big", "visit"] + sum(n["Big", k] for k in ("base", "spare", "interest"))  # 开局 4 元
        for a, b in zip(places, places[1:]):  # 只有打过中间那盲的局才有下一家店，所以逐局核对收入，这里核对总数不超过
            assert n[b, "enter"] <= n[a, "leave"] + sum(n[b, k] for k in ("base", "spare", "interest"))
        assert sum(v for k, v in n.items() if k[1:] == ("fights",) and k[0][0] == 2) == (stage >= 5).sum()
        assert sum(v for k, v in n.items() if k[1:] == ("fights",) and k[0][0] == 2 and k[0][2]) == (stage == 6).sum()
        gained = 0
        for r, log in zip(roots, logs):
            env = Env(r)
            for a in log:
                env.step(a)
            gained += sum(env.observe()["levels"].values()) - len(HANDS)
        black_hole = sum(n[p, "pack pick", "c_black_hole"] for p in places)
        lost = sum(v for k, v in n.items() if k[1:] == ("arm",))  # The Arm 每次出牌把牌型降一级
        assert gained == sum(v for k, v in n.items() if k[1] == "pack pick" or k[1:3] == ("buy", "planet")) + 11 * black_hole - lost
        assert "对子星球" in "\n".join(habits(n)) and "离店时的钱" in "\n".join(money(n))
        fought = {k[0][1] for k, v in n.items() if v and k[1:] == ("fights",) and k[0][0] == 2}
        assert fought and all(full_name(b) in "\n".join(limits(n)) for b in fought)


def test_boss_comparison():
    """同一批门口局面换 Boss：只换掉 Boss，手牌以外的公开信息不变；没有限制的 The Tooth 不比真实限制难；推演能跑完。"""
    envs = doors(splits.DIAGNOSTICS[:300], chase, by_value)
    assert len(envs) > 100
    games = fights(envs[:18], BOSSES)
    for env, g, boss in zip(envs, games, BOSSES):
        a, b = env.observe(), g.obs
        assert b["blinds"][2] == boss and all(a[k] == b[k] for k in ("levels", "dollars", "times_played"))
    hard = beat(fights(envs[:100], ["bl_flint"] * 100), chase).mean()
    free = beat(fights(envs[:100], ["bl_tooth"] * 100), chase).mean()
    assert hard < 0.4 < free
    torch.manual_seed(0)
    won = searched(fights(envs[:4], ["bl_tooth"] * 4), PlayNet().to(DEVICE), top=3, futures=2)
    assert won.shape == (4,) and won.dtype == bool
