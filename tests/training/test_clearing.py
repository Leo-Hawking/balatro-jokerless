"""腾槽的手写规则：只在一定过关、蓝封要白丢的时候开口；示范的动作做得了，而且真的多拿到星球牌；跟着学学得会，别的局面不受牵连。"""

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training import joint, splits  # noqa: E402
from training.decks import altered, of_rank  # noqa: E402
from training.dig import clearing, sight  # noqa: E402
from training.encoding import DEVICE, GRID, N_SUB, PICKS, TAROTS, by_width, encode  # noqa: E402
from training.models import Output, PlayNet  # noqa: E402
from training.ppo import pick, think, update  # noqa: E402
from training.runner import PLANET_HAND, Game  # noqa: E402
from training.shopnet import ShopNet  # noqa: E402
from training.tarot import AIMED, AIMS, options, search  # noqa: E402

BLUES = altered(of_rank(*range(2, 10)), seal="Blue")
alive = lambda cards: sum(c is not None and c[4] == "Blue" and not c[6] for c in cards)


@pytest.fixture(scope="module")
def spots():
    """各底注、各种盲注的第一手牌，槽位里有几张塔罗牌，目标分调低，多数出牌都能过关：[(环境副本, 观察)]。"""
    out = []
    for i, root in enumerate(splits.DIAGNOSTICS[:400]):
        held = [["c_justice", "c_chariot"], ["c_strength"], ["c_justice", "c_hermit"], []][i // 2 % 4]
        env = Env(root, {"consumables": held, "ante": 1 + i % 8, **({"deck": BLUES} if i % 3 else {}), **({"vouchers": ["v_paint_brush", "v_palette"]} if i % 5 == 0 else {})}, 0.02)
        for _ in range(3 * (i % 2)):  # 一半的局停在 Boss
            if env.observe()["next_blind"] == "Boss":
                break
            env.step(("skip_blind",))
            while env.observe()["phase"] != "blind_select":  # 标签给的卡包，不要
                env.step(("skip_pack",) if ("skip_pack",) in env.legal_actions() else env.legal_actions()[0])
        env.step(("play_blind",))
        if env.observe()["phase"] == "hand":
            out.append((env, env.observe()))
    assert len(out) > 300
    return out


def eager(raw):
    """假的策略：最想打保底分最高的那一手，塔罗牌用得了但不想用。"""
    n, most = len(raw.cards), max(GRID)
    sub = torch.full((n, 2, GRID[most].n), -20.0, device=DEVICE)
    for i, part in by_width(raw):
        ok, seen, _ = sight(part)
        i = torch.arange(n, device=DEVICE) if i is None else i
        sub[i, 0, torch.where(ok, seen.sure, -1.0).argmax(1)] = 0.0
    kind = torch.tensor([[0.0, -9.0]], device=DEVICE).expand(n, -1)
    return Output(kind, sub, torch.zeros(n, device=DEVICE), torch.where(options(raw) >= 0, -9.0, -1e9))


def test_speaks_only_when_planets_would_be_lost(spots):
    raw = encode([o for _, o in spots])
    torch.manual_seed(0)
    net = PlayNet(goal=8).to(DEVICE)
    wish = eager(raw)
    said, calm = (v.tolist() for v in clearing(raw, wish, net))
    slots, wide = options(raw).tolist(), 0
    aim = search(net, raw, options(raw))[0].tolist()
    count = Counter()
    for (env, o), new, close, want, slot, at in zip(spots, said, calm, wish.greedy()[1].tolist(), slots, aim):
        after = env.clone()
        events = after.step(("play", PICKS[want]))[2]
        won, boss = any(e[0] in ("blind_defeated", "won") for e in events), o["next_blind"] == "Boss" and o["blinds"][2]
        lost = alive(c for i, c in enumerate(o["hand"]) if not PICKS[want] >> i & 1) - (o["consumable_slots"] - len(o["consumables"]))
        usable = any(k in AIMED for k, _ in o["consumables"])
        silent = boss == "bl_hook" or boss and o["ante"] == 8 or None in o["hand"]
        count[new >= 0, lost > 0, bool(silent)] += 1
        if new < 0:
            assert close == (won and usable) and not (close and lost > 0 and not silent)  # 该说的都说了；不用腾槽的都按住
            continue
        assert won and usable and lost > 0 and not silent and not close
        wide += len(o["hand"]) > 8
        k = new - 2 * N_SUB
        key = TAROTS[slot[k]]
        use = ("use", [c for c, _ in o["consumables"]].index(key), AIMS[at[k]])
        assert use in set(env.legal_actions())
        planets = lambda e: sum(c in PLANET_HAND for c, _ in e.observe()["consumables"])
        if key in ("c_justice", "c_chariot"):  # 手牌的位置不变，照样打那一手，多拿到一张星球牌
            early = env.clone()
            early.step(use)
            early.step(("play", PICKS[want]))
            assert planets(early) == planets(after) + 1
    assert count[True, True, False] > 30 and count[False, False, False] > 30 and count[False, True, True] > 0 and wide > 3, (count, wide)


def test_following_the_lesson():
    """教材标的和 clearing 一样；跟着学，照做的机会变大，槽位放得下的局面里用塔罗牌的机会基本不变。"""
    torch.manual_seed(1)
    net, shop = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    with torch.no_grad():  # 没练过的网络每种出法的机会都一样小，先让它像练过的那样有主意，也不爱用塔罗牌
        net.sub.weight.mul_(2000)
        net.use[-1].bias.fill_(-6)
    plays, visits = joint.Track(3000), joint.Track(3000)
    how = lambda i: {"consumables": ["c_justice", "c_chariot"] if i % 2 else ["c_justice"], **({"deck": BLUES} if i % 4 < 2 else {})}
    joint.rollout(net, shop, [Game(Env(r, how(i), 0.02), None) for i, r in enumerate(splits.DIAGNOSTICS[:32])], plays, visits, 1, 0.01, 8)
    batch = plays.batch(np.zeros((32, 8), np.float32), 0.9, torch.ones(8, device=DEVICE) / 8)
    text, stray = joint.making_room(net, batch)
    told, calm = text["hint"] >= 0, text["calm"]
    assert told.sum() > 100 and calm.sum() > 100 and not (told & calm).any() and (text["hint"][told] >= 2 * N_SUB).all() and 0 <= stray < 1
    use = lambda n, on: think(pick(batch, on)["x"], n).joint()[:, 2 * N_SUB :].exp().sum(1).mean().item()

    def learn(text, rounds=8):
        other = PlayNet(goal=8).to(DEVICE)
        other.load_state_dict(net.state_dict())
        opt = torch.optim.Adam(other.parameters(), 3e-3)
        for _ in range(rounds):
            torch.manual_seed(2)
            update(other, opt, batch | text, joint.Config(goal=8, minibatch=128, epochs=1, tarot=1), True, 5.0)
        return other

    taught, loose = learn(text), learn(text | {"calm": torch.zeros_like(calm)})
    with torch.no_grad():
        before, quiet = joint.follow(net, batch | text), use(net, calm)
        assert before < 0.05 and joint.follow(taught, batch | text) > 0.3
        assert abs(use(taught, calm) - quiet) < 0.1 and use(loose, calm) - quiet > 2 * abs(use(taught, calm) - quiet), (quiet, use(taught, calm), use(loose, calm))
