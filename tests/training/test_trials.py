"""不训练的小测试：白送的牌组和写的一致，只换该换的，评估的开局不重复。"""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from balatro_rl import Env

from training.studies import confirm_curve, confirm_teach, each, ends, known, levels
from training import vote
from training.decks import PLAIN
from training.encoding import DEVICE, encode
from training.studies.headstart import MIDDLE
from training.joint import Track, rollout
from training.studies.journey import whole_deck
from training.models import PlayNet
from training.ppo import update
from training.replay import goods, network, store
from training.rewards import worths
from training.runner import Game, Stock
from training.shopnet import ShopNet, visit
from training.splits import CONFIRM8, CONFIRM9
from training.tarot import decide, pack
from training.vote import Vote

RANK = lambda deck: Counter(c[1] for c in deck)


def test_cut_the_ends():
    """先删 2、K、A，再删 3、Q，最后 4、J，5 到 10 一张不动。"""
    for n, touched in ((6, {2, 13, 14}), (12, {2, 13, 14}), (20, {2, 13, 14, 3, 12})):
        deck = ends.cut(np.random.default_rng(n), n)
        gone = Counter(PLAIN) - Counter(deck)
        assert len(deck) == 52 - n and sum(gone.values()) == n and set(RANK(gone.elements())) <= touched
    assert set(RANK(ends.cut(np.random.default_rng(0), 28))) == set(range(5, 11))


@pytest.mark.parametrize("ante", each.STAGES)
def test_three_of_a_kind_given(ante):
    """每种送 3 张：改了几张、改成什么，和牌面写的一样；引擎按同样的设置开得了局。"""
    changes = {"倒吊人": 6, "死神": 3, "力量": 6, "改花色": 9, "正义": 3, "战车": 3, "皇后": 6, "教皇": 6, "魔术师": 6, "恋人": 3, "恶魔": 3, "星球牌": 0}
    assert set(changes) == set(each.KINDS)
    _, base = each.start(7, ante, "")
    for kind, n in changes.items():
        root, options = each.start(7, ante, kind)
        same = [a == b for a, b in zip(base["deck"], options["deck"])] if kind != "倒吊人" else [True] * 46 + [False] * 6
        assert same.count(False) == n and len(options["deck"]) == 52 - 6 * (kind == "倒吊人")
        assert options.get("levels", {}).get("Straight", 1) == base.get("levels", {}).get("Straight", 1) + 3 * (kind == "星球牌")
        fresh = Counter(options["deck"]) - Counter(base["deck"])
        if kind in each.MARK:
            mark, _, inside = each.MARK[kind]
            assert {c[2] for c in fresh} == {mark} and all((c[1] in MIDDLE) == inside for c in fresh)
        if kind == "力量":
            assert sum(c[1] for c in options["deck"]) == sum(c[1] for c in base["deck"]) + 6
        if kind == "死神" and ante == 5:
            assert {c[2] for c in fresh} == {"m_glass"}
        env = Env(root, options)
        assert Counter(tuple(c[:5]) for c in whole_deck(env.observe())) == Counter(options["deck"]) and env.observe()["ante"] == ante


def test_levels_differ_only_in_the_hand():
    """同一个开局，同花色的张数对得上，两格之间只差 3 级给谁。"""
    for ante, n in ((a, n) for a in levels.STAGES for n in levels.SHARES):
        (_, a), (_, b) = (levels.start(11, ante, n, hand) for hand in ("Straight", "Flush"))
        assert a["deck"] == b["deck"] and max(Counter(c[0] for c in a["deck"]).values()) == n and len(a["deck"]) == 52
        level = levels.STAGES[ante][0]
        assert a["levels"] == {"Straight": level + 3, "Flush": level} and b["levels"] == {"Straight": level, "Flush": level + 3}


@pytest.mark.parametrize("swap, own", [(known.bosses, {"blinds", "targets"}), (known.tags, {"skip_tags", "orbital"})])
def test_swap_only_one_thing(swap, own):
    """只换 Boss，或者只换跳盲奖励，别的字段一个不动，换出来的真的不一样。"""
    obs = Env(3, {"ante": 4}).observe()
    rows = swap(obs, np.random.default_rng(0))
    assert len(rows) >= 8
    for x in rows:
        assert {k for k in obs if x[k] != obs[k]} <= own
        assert x["blinds"][:2] == obs["blinds"][:2] and x["targets"][:2] == obs["targets"][:2] and x["targets"][2] == 2 * obs["targets"][0]
    assert len({str([x[k] for k in sorted(own)]) for x in rows}) >= 8


def test_fresh_openings_for_the_curves():
    """三次训练的开局互不重复，都在 CONFIRM8 里；两个版本只差奖励曲线，1.5 倍曲线加起来是 1。"""
    some = [confirm_curve.openings(s) for s in confirm_curve.RUNS]
    assert all(len(x) == confirm_curve.GAMES for x in some) and len({r for x in some for r in x}) == 3 * confirm_curve.GAMES and all(x[0] in CONFIRM8 and x[-1] in CONFIRM8 for x in some)
    assert len({run for s in confirm_curve.RUNS for run in confirm_curve.cases(s).values()}) == 9
    steep = worths("exp1.5", 8)
    assert np.isclose(steep.sum(), 1) and np.allclose(steep[1:] / steep[:-1], 1.5)


@torch.no_grad()
def noisy(net, much=0.1):
    """刚建好的网络几乎均匀地乱选，看不出差别，加一点噪声。"""
    for p in net.parameters():
        p.add_(much * torch.randn(p.shape).to(p))
    return net.to(DEVICE).eval()


@torch.no_grad()
def test_vote():
    """同一个网络投两票等于它自己；两个不同的网络投票，对数概率和价值都是平均。出牌、商店两边都查，拆开的塔罗包也算在内。"""
    torch.manual_seed(0)
    stock = Stock(5)
    a, b = ((noisy(PlayNet(goal=8)), noisy(ShopNet(goal=8))) for _ in range(2))
    env = Env(5, {"ante": 4, "dollars": 60})
    env.step(("play_blind",))
    hand = pack(encode([env.observe()]))
    shops = [(e.observe(), e) for e in (open_shop(5), open_shop(6))]
    ask = lambda play, shop: (decide(hand, play), shop(visit(play, *map(list, zip(*shops)), stock)[1]))
    one, two = ask(*a), ask(*b)
    same, both = ask(Vote([a[0], a[0]]), Vote([a[1], a[1]])), ask(Vote([a[0], b[0]]), Vote([a[1], b[1]]))
    for x, y, s, m in zip(one, two, same, both):
        assert torch.allclose(m.value, (x.value + y.value) / 2, atol=1e-5) and torch.allclose(s.value, x.value, atol=1e-5)
        assert torch.allclose(s.joint(), x.joint(), atol=1e-4) and not torch.allclose(m.joint(), x.joint(), atol=1e-2)
    assert torch.allclose(both[0].top(), (one[0].top() + two[0].top()) / 2, atol=1e-4)
    assert one[1].logp.shape == both[1].logp.shape and (one[1].logp.argmax(1) == same[1].logp.argmax(1)).all()


def test_learn_from_the_vote():
    """照老师学：两个策略投票当老师，二十轮以后，学生和老师的差距缩到一半以内，最想做的事一样的更多；没有老师时，更新和原来的一模一样。"""
    torch.manual_seed(1)
    stock, start = Stock(5), [(i, None, 0.05) for i in range(3)]
    mentor = [Vote([noisy(cls(goal=8), 0.2) for _ in range(2)]) for cls in (PlayNet, ShopNet)]
    student = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    plays, visits = Track(4000), Track(4000)
    passed = rollout(*student, [Game(Env(*x), None, goods=stock) for x in start], plays, visits, stock, 0.0, 8)
    ends, worth = (passed[:, None] > np.arange(8)).astype(np.float32), torch.from_numpy(worths("line2", 8)).to(DEVICE)
    cfg = SimpleNamespace(epochs=1, minibatch=256, clip=0.2, value_coef=0.5, entropy_coef=0.01, max_grad=0.5)
    for net, lead, track in zip(student, mentor, (plays, visits)):
        batch, opt = track.batch(ends, 0.9, worth), torch.optim.Adam(net.parameters(), 3e-3)
        old = deepcopy(net)
        torch.manual_seed(2)
        plain = update(net, opt, batch, cfg)
        torch.manual_seed(2)
        assert update(old, torch.optim.Adam(old.parameters(), 3e-3), batch, cfg, True, 0.0, lead, 0.0) == plain
        first = update(net, opt, batch, cfg, True, 0.0, lead, 1.0, False)
        for _ in range(20):
            last = update(net, opt, batch, cfg, True, 0.0, lead, 1.0, False)
        assert last["apart"] < first["apart"] / 2 and last["same"] > first["same"], (type(net).__name__, first, last)


def open_shop(root):
    """第 4 底注的一家店：打过一个盲注以后，目标分调低，乱出也能过。"""
    env = Env(root, {"ante": 4, "dollars": 60}, 0.001)
    env.step(("play_blind",))
    while env.observe()["phase"] != "shop":
        env.step(("play", 31) if env.observe()["phase"] == "hand" else env.legal_actions()[0])
    return env


def test_fresh_openings_for_the_students():
    """第一步的开局和三次训练的开局互不重复，正好用完 CONFIRM9。"""
    some = [CONFIRM9[: confirm_teach.N_FIRST], *(confirm_teach.openings(s) for s in confirm_teach.SEEDS)]
    assert [len(x) for x in some] == [6144, 4096, 4096, 4096] and sorted(r for x in some for r in x) == [*CONFIRM9]


def test_which_student_goes_on():
    """先看通关率，分不出再看平均过几个底注，都分不出就用小的。stage 是打过几个盲注，24 是通关。"""
    base = np.tile([24, 9, 12, 3], 500)
    more_wins, further = np.where(np.arange(2000) % 10 == 1, 24, base), np.where(np.arange(2000) % 10 == 3, 12, base)
    assert confirm_teach.better(more_wins, base) and not confirm_teach.better(base, more_wins)
    assert confirm_teach.better(further, base) and not confirm_teach.better(base, further)
    assert not confirm_teach.better(base, base)
    assert confirm_teach.better(np.where(more_wins == 24, 24, 0), base)  # 通关多了，平均却更近，听通关率的


def test_merge(tmp_path, monkeypatch):
    """合成一次运行：参数是两份的平均，配置照抄第一个，写运行名就能读回来。"""
    torch.manual_seed(0)
    config = {"tarot": 1, "standard": 1, "spectral": 1, "voucher": 1, "skip": 1, "ban": ""}
    nets = [{"net": PlayNet(goal=8).state_dict(), "shop": ShopNet(goal=8).state_dict(), "config": config | {"seed": i}} for i in range(2)]
    for name, x in zip("ab", nets):
        (tmp_path / f"T8-{name}").mkdir()
        torch.save(x, tmp_path / f"T8-{name}" / "policy_3.pt")
    monkeypatch.setattr("training.ante_two.DATA", tmp_path), monkeypatch.setattr(vote, "DATA", tmp_path)
    vote.merge("T8-ab", ["T8-a", "T8-b"])
    for net, part in ((network("T8-ab"), "net"), (store("T8-ab", raw=True), "shop")):
        for key, value in net.state_dict().items():
            assert torch.allclose(value.cpu(), (nets[0][part][key].cpu() + nets[1][part][key].cpu()) / 2, atol=1e-6), key
    assert goods("T8-ab") == 5
