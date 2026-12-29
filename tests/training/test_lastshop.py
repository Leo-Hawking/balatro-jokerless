"""最后一家店接着买、不卖：做法的筛选、教材标得对不对、跟着学学不学得会。"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from training.crew import Crew, drive  # noqa: E402
from training.encoding import DEVICE  # noqa: E402
from training.joint import Track, follow, spending  # noqa: E402
from training.studies.lastshop import choose  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.ppo import update  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.shopnet import ANTE_COLS, BOSS_COL, FRESH, KINDS, NEW_KINDS, ShopNet  # noqa: E402
from training.tarot import decide  # noqa: E402

SKIPS, EASY, ROOTS = 5, 0.002, range(7_400, 7_424)


@pytest.fixture(scope="module")
def played():
    """没练过的网络打目标分很低的局，多数能走到第 8 底注：(商店网络, 一批商店决策, 每局的动作)。"""
    torch.manual_seed(0)
    play, shop = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    with torch.no_grad():
        for net in (play, shop):
            net.far.worth.copy_(torch.from_numpy(worths("exp1.5", 8)))
            for p in net.parameters():
                p.add_((torch.randn(p.shape) * 0.03).to(p))
    visits, crew = Track(9000), Crew(SKIPS, 8, 4)
    crew.start([(r, {"dollars": 60}, EASY) for r in ROOTS])
    with torch.no_grad():
        drive(play, shop, crew, lambda x, who: visits.add(x, shop(x), who, (x.valid.sum(1) > 1).float()), lambda x, _: decide(x, play).greedy())
    logs = crew.logs()
    crew.close()
    batch = {"x": visits.states(), "act": torch.cat([r[0] for r in visits.rows])}
    leave = kinds(batch["x"])[0]
    text = {"hint": torch.where(leave.any(1), leave.long().argmax(1), -1), "calm": torch.zeros(len(leave), device=DEVICE), "old": torch.zeros(leave.shape, device=DEVICE)}
    learn(shop, batch | text, 6)  # 练过的策略多数时候想离店，没练过的不会，先教会它
    return shop, batch, logs


def learn(net, batch, epochs):
    """只照教材学，不看输赢。"""
    n = len(batch["act"])
    with torch.no_grad():
        out = net(batch["x"])
    cfg = SimpleNamespace(epochs=epochs, minibatch=1024, clip=0.2, value_coef=0.5, entropy_coef=0.0, max_grad=0.5)
    rest = {"logp": out.logp.gather(1, batch["act"][:, None])[:, 0], "adv": torch.zeros(n, device=DEVICE), "ret": out.view.chance, "value": out.view.chance, "free": torch.ones(n, device=DEVICE)}
    update(net, torch.optim.Adam(net.parameters(), 3e-3), batch | rest, cfg, teach=1.0)


def kinds(x):
    does = lambda at: x.valid & (x.item[..., at] > 0)
    last = (x.glob[:, ANTE_COLS][:, 7] > 0) & (x.glob[:, BOSS_COL] > 0)
    return does(KINDS["leave_shop"]), does(FRESH + 1 + NEW_KINDS["sell"]), last


def test_only_the_last_shop_is_taught(played):
    shop, batch, _ = played
    text, x = spending(shop, batch), batch["x"]
    leave, sell, last = kinds(x)
    told, wants = text["hint"] >= 0, leave.gather(1, shop(x).logp.argmax(1)[:, None])[:, 0]
    assert told.sum() > 5 and (last & leave.any(1))[told].all() and wants[told].all()  # 只在最后一家店、它想走的时候开口
    picked = text["hint"][told][:, None]
    assert x.valid[told].gather(1, picked).all() and not (leave | sell)[told].gather(1, picked).any()  # 示范的都做得了，不走也不卖
    n = len(told)
    same = choose(x, shop(x).logp, torch.full((n,), 2, device=DEVICE), torch.zeros(n, dtype=torch.bool, device=DEVICE))
    assert (same[told] == text["hint"][told]).all()  # 示范的就是量过有好处的那种做法：一直买、不卖
    calm = text["calm"] > 0
    assert calm.sum() > 20 and not (calm & (last | told)).any() and leave.any(1)[calm].all() and (x.glob[:, ANTE_COLS][:, 6:] > 0).any(1)[calm].all()
    assert torch.allclose(text["old"][calm].float().exp().sum(1), torch.ones(1, device=DEVICE), atol=1e-2)


def test_following_the_lesson_leaves_other_shops_alone(played):
    """跟着教材学几遍以后，最后一家店里照做的机会明显变大，前面几家店离店的机会变得不多。"""
    old, batch, _ = played
    net, batch = deepcopy(old), batch | spending(old, batch)
    leave, calm = kinds(batch["x"])[0], batch["calm"] > 0
    go = lambda m: ((m(batch["x"]).logp.exp() * leave).sum(1)[calm]).mean().item()
    with torch.no_grad():
        was, before = follow(net, batch), go(net)
        assert before > 0.5
    learn(net, batch, 50)
    with torch.no_grad():
        assert follow(net, batch) > was + 0.5 and abs(go(net) - before) < 0.15  # 有建议的局面加重过，又只轻轻按住，别处会跟着动一点


def test_arms_leave_or_stay(played):
    """choose：只在最后一家店拦着不让走；第二种只拦一次，第三种不许卖，第四种可以卖。"""
    shop, batch, _ = played
    x = batch["x"]
    logp = shop(x).logp
    leave, sell, last = kinds(x)
    other = (x.valid & ~leave & ~sell).any(1) & last & leave.any(1)
    pick = lambda arm, first: choose(x, logp, torch.full((len(logp),), arm, device=DEVICE), torch.full((len(logp),), first, device=DEVICE))[:, None]
    for arm, first, held in ((1, True, True), (1, False, False), (2, False, True), (3, False, True)):
        act = pick(arm, first)
        assert (act[:, 0] == logp.argmax(1))[~other].all() and leave.gather(1, act)[:, 0][other].any() != held
    assert not sell.gather(1, pick(2, False))[:, 0][other].any()
