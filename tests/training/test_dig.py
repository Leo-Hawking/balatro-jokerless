"""找蓝封的手写规则：建议的动作合法，不会丢掉能过关的牌；没准备好主力牌型的最后一击时没有意见；拿多余的出牌换牌确实多留住蓝封；
跟着学的那一项只在给了力度时起作用。"""

import json
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training import joint, splits  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.decks import altered, of_rank, random_start  # noqa: E402
from training.dig import COSTLY, DEATH, LUCK, advise, copying, sight  # noqa: E402
from training.encoding import DEVICE, MASKS, N_HAND, N_SUB, Raw, encode, reshaped  # noqa: E402
from training.studies.gifts import holding  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.ppo import pick, think, update  # noqa: E402
from training.runner import Game, by_value, play_all  # noqa: E402
from training.shopnet import ShopNet  # noqa: E402
from training.tarot import options  # noqa: E402

BLUES = {"deck": altered(of_rank(2, 9), seal="Blue"), "levels": {"Flush": 6}}
alive = lambda cards: [c is not None and c[4] == "Blue" and not c[6] for c in cards]


@pytest.fixture(scope="module")
def spots():
    """手写规则打出来的局面，一半开局有 8 张蓝封。返回 [(环境副本, 观察, 规则自己选的动作)]。"""
    games, seen = [], []
    for i, root in enumerate(splits.DIAGNOSTICS[:120]):
        games.append(Game(Env(root, BLUES if i % 2 else random_start(np.random.default_rng(i)) | {"levels": {"Flush": 6}}), by_value))

    def act(obs):
        kinds, subs = chase(obs)
        by = {id(g.obs): g.env for g in games}
        seen.extend((by[id(o)].clone(), o, k * N_SUB + s) for o, k, s in zip(obs, kinds, subs))
        return kinds, subs

    for _ in play_all(games, act, "ante8"):
        pass
    assert len(seen) > 2000
    return seen


def advice(spots, **ways):
    raw = encode([o for _, o, _ in spots])
    act = torch.tensor([a for *_, a in spots], device=DEVICE)
    return torch.cat([advise(Raw(raw.cards[i : i + 1000], raw.nums[i : i + 1000]), act[i : i + 1000], **ways) for i in range(0, len(act), 1000)]).tolist()


def split(o, a):
    """这个动作选中的牌和留下的牌的位置。"""
    return [[i for i in range(len(o["hand"])) if (MASKS[a % N_SUB] >> i & 1) == on] for on in (1, 0)]


def wins(env, a, main=False):
    """直接让引擎打这一手，看过没过关。main：还要是等级最高的牌型。"""
    env = env.clone()
    levels, events = env.observe()["levels"], env.step(("play", MASKS[a % N_SUB]))[2]
    best = [h for h, n in levels.items() if n == max(levels.values())]
    return any(e[0] in ("blind_defeated", "won") for e in events) and (not main or next(e[1] for e in events if e[0] == "hand_scored") in best)


def test_advice_waits_for_the_final_strike(spots):
    """规则改动作的时候，手里一定有一手主力牌型能过关；没有的时候，哪怕弃的是蓝封也不管。"""
    said = [(env, o, a, new) for (env, o, a), new in zip(spots, advice(spots)) if new >= 0]
    for env, o, *_ in said[::20]:
        assert any(wins(env, i, True) for i, m in enumerate(MASKS) if ("play", m) in set(env.legal_actions()))
    tossed = [(env, o, a, new) for (env, o, a), new in zip(spots, advice(spots)) if a >= N_SUB and any(alive(o["hand"])[i] for i in split(o, a)[0])]
    early = [x for x in tossed if x[3] < 0]
    assert len(early) > 30
    for env, o, *_ in early[::20]:
        assert o["consumable_slots"] == 0 or not any(wins(env, i, True) for i, m in enumerate(MASKS) if ("play", m) in set(env.legal_actions()))


def test_advice_is_legal_and_safe(spots):
    said = {way: 0 for way in ("keep", "seek", "spend")}
    for way in said:
        only = {w: w == way for w in said}
        for (env, o, a), new in zip(spots, advice(spots, **only)):
            if new < 0:
                continue
            said[way] += 1
            kind, legal = ("play", "discard")[new // N_SUB], set(env.legal_actions())
            assert (kind, MASKS[new % N_SUB]) in legal and new != a
            blue, (picked, left) = alive(o["hand"]), split(o, new)
            if way == "keep":  # 动作的种类不变，至少留住一张蓝封：比原来多，或者原来过关的不是主力牌型
                more = sum(blue[i] for i in left) > sum(blue[i] for i in split(o, a)[1])
                assert new // N_SUB == a // N_SUB and any(blue[i] for i in left) and (more or a < N_SUB and not wins(env, a, True))
                assert a >= N_SUB or wins(env, new, True)
                continue
            assert a < N_SUB and wins(env, a, True) and not set(picked) & set(split(o, a)[0]) and not any(blue[i] for i in picked)  # 过关的那手牌和蓝封都留着
            assert any(alive(o["unseen"])) or way == "seek"
            assert (kind == "discard" and o["discards_left"]) if way == "seek" else (kind == "play" and not o["discards_left"] and o["hands_left"] > 1)
            if way == "spend":
                assert not wins(env, new) and not (o["next_blind"] == "Boss" and o["blinds"][2] in COSTLY)
                if o["next_blind"] == "Boss" and o["blinds"][2] == "bl_eye":  # 垫过小牌以后，原来那一手照样能过关
                    after = env.clone()
                    after.step(("play", MASKS[new % N_SUB]))
                    assert after.observe()["eye_used"] and not set(after.observe()["eye_used"]) & {h for h, n in o["levels"].items() if n == max(o["levels"].values())}
                assert len(picked) * sum(alive(o["unseen"])) >= LUCK * len(o["unseen"]) - 1e-6  # 找到的机会够大才多打一手
    assert min(said.values()) > 30, said


def test_no_advice_without_blue_seals():
    """牌里没有蓝封，或者槽位满了，规则就没有意见。"""
    seen = []

    def act(obs):
        kinds, subs = chase(obs)
        seen.extend((None, o, k * N_SUB + s) for o, k, s in zip(obs, kinds, subs))
        return kinds, subs

    for _ in play_all([Game(Env(r, {"levels": {"Flush": 6}}), by_value) for r in splits.DIAGNOSTICS[:40]], act, "ante3"):
        pass
    assert len(seen) > 300 and set(advice(seen)) == {-1}
    full = [(None, {**o, "consumable_slots": 0}, a) for _, o, a in seen]
    assert set(advice(full)) == {-1}


def test_spare_plays_find_more_blue_seals():
    def result(choose):
        games, blue, won = [Game(Env(r, BLUES)) for r in splits.DIAGNOSTICS[:80]], 0, 0
        for _, before, _, sub, cleared in play_all(games, choose, "ante"):
            if cleared:
                blue += min(2, sum(b and not MASKS[sub] >> i & 1 for i, b in enumerate(alive(before["hand"]))))
                won += 1
        return blue / won, won

    (some, won), (more, again) = result(holding(chase, spend=False)), result(holding(chase))
    assert more > some + 0.2 and again >= won - 5


def test_copying_waits_for_the_strong_card():
    """有死神也有强牌时：强牌在手里就叫它去抄，不在手里就叫它别用；没有死神、没有强牌就没有意见。"""
    star = altered([("Spades", 5)], enhancement="m_steel", seal="Red")
    seen = []

    def act(obs):
        seen.extend(obs)
        return chase(obs)

    for deck in (star, None):
        for held in (["c_death"], ["c_death", "c_justice"], ["c_justice"]):
            for _ in play_all([Game(Env(r, {"consumables": held} | ({"deck": deck} if deck else {})), by_value) for r in splits.DIAGNOSTICS[:12]], act, "ante"):
                pass
    raw = encode(seen)
    slots = options(raw)
    joint_ = torch.full((len(seen), 2 * N_SUB + 2), -9.0, device=DEVICE)
    joint_[:, 2 * N_SUB :] = torch.where(slots >= 0, -9.0, -1e9)
    joint_[:, 7] = -1.0
    lazy = copying(raw, joint_).tolist()  # 策略最想出牌
    eager = joint_.clone()
    eager[:, 2 * N_SUB :] = torch.where(slots == DEATH, 0.0, eager[:, 2 * N_SUB :])
    hasty = copying(raw, eager).tolist()  # 策略最想马上用死神
    strong = lambda c: c is not None and sum(x is not None for x in c[2:5]) >= 2  # 被 Boss 封住的也算，抄了照样留在牌组里
    count = Counter()
    for o, wait, rush, slot in zip(seen, lazy, hasty, slots.tolist()):
        owned = DEATH in slot and any(strong(c) for zone in ("hand", "unseen", "discard") for c in o[zone])
        here = any(strong(c) for c in o["hand"])
        assert wait == (2 * N_SUB + slot.index(DEATH) if owned and here else -1)
        assert rush == (7 if owned and not here else -1)
        count[owned, here] += 1
    assert min(count[True, True], count[True, False], count[False, True], count[False, False]) > 20, count


def test_lesson_only_counts_when_asked():
    """带着教材但力度是 0 时，更新和没有教材时一模一样；有力度时，照规则做的概率变大，该照旧打的局面不受牵连。"""
    torch.manual_seed(4)  # 没练过的网络各打各的，这一个留下足够多规则有建议的局面
    first = PlayNet(goal=8).to(DEVICE)
    shop, cfg = ShopNet(goal=8).to(DEVICE), joint.Config(goal=8, minibatch=128, epochs=1, tarot=1)
    plays, visits = joint.Track(2000), joint.Track(2000)
    starts = [BLUES, {}] * 20  # 一半有蓝封，一半没有。主力牌型是对子，没练过的策略也打得出来
    joint.rollout(first, shop, [Game(Env(r, {**d, "levels": {"Pair": 9}}, 0.3), None) for r, d in zip(splits.DIAGNOSTICS, starts)], plays, visits, 1, 0.01, 8)
    batch = plays.batch(np.zeros((40, 8), np.float32), 0.9, torch.ones(8, device=DEVICE) / 8)
    text, stray = joint.lesson(first, batch)
    told, calm = text["hint"] >= 0, text["calm"]
    assert told.sum() > 20 and calm.sum() > 100 and not (told & calm).any() and 0 < stray < 1

    def junk(net):
        """该照旧打的局面里，先出一手过不了关的小牌的概率。"""
        joint_, raw = think(pick(batch, calm)["x"], net).joint(), Raw(reshaped(batch["x"].cards[calm].long(), None, N_HAND)[0], batch["x"].nums[calm])
        return (joint_[:, :N_SUB].exp() * ~sight(raw)[2]).sum(1).mean().item()

    def learn(teach, text=text, rounds=1):
        torch.manual_seed(1)
        net = PlayNet(goal=8).to(DEVICE)
        net.load_state_dict(first.state_dict())
        opt = torch.optim.Adam(net.parameters(), 3e-3)
        for _ in range(rounds):
            torch.manual_seed(2)
            update(net, opt, batch | text, cfg, True, teach)
        return net

    a, b = learn(0.0).state_dict(), learn(0.0, {}).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    before, taught, alone = (joint.follow(net, batch | text) for net in (first, learn(5.0, rounds=16), learn(0.0, rounds=16)))
    assert taught > 10 * before and alone < 2 * before
    held, leaked = junk(learn(5.0, rounds=16)), junk(learn(5.0, text | {"calm": torch.zeros_like(calm)}, rounds=16))
    assert abs(held - junk(first)) < 0.1 and abs(leaked - junk(first)) > 2 * abs(held - junk(first)), (junk(first), held, leaked)


def test_lesson_about_copying():
    """教死神的教材：强牌在手时叫它抄，强牌不在手时叫它别用；没有强牌、槽里却有死神的局面照旧打。"""
    torch.manual_seed(1)
    net, shop = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    plays, visits = joint.Track(2000), joint.Track(2000)
    star = altered([("Spades", 5), ("Hearts", 9), ("Clubs", 3)], enhancement="m_steel", seal="Red")
    joint.rollout(net, shop, [Game(Env(r, {"consumables": ["c_death"], **({"deck": star} if i % 2 else {})}, 0.05), None) for i, r in enumerate(splits.DIAGNOSTICS[:100])], plays, visits, 1, 0.01, 8)
    batch = plays.batch(np.zeros((100, 8), np.float32), 0.9, torch.ones(8, device=DEVICE) / 8)
    text, stray = joint.lesson(net, batch, "copy")
    raw = Raw(batch["x"].cards.long(), batch["x"].nums)
    held, use = (options(raw) == DEATH).any(1), text["hint"] >= 2 * N_SUB
    assert use.sum() > 5 and (held | (text["hint"] < 0)).all() and text["calm"].equal(held & (text["hint"] < 0)) and text["calm"].sum() > 20 and 0 <= stray < 1
    blue, both = joint.lesson(net, batch, "blue")[0], joint.lesson(net, batch, "both")[0]  # 两招一起教：死神有意见的先听它的
    assert both["hint"].equal(torch.where(text["hint"] >= 0, text["hint"], blue["hint"])) and both["calm"].equal((both["hint"] < 0) & (blue["calm"] | text["calm"]))
    net2, opt = PlayNet(goal=8).to(DEVICE), None
    net2.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net2.parameters(), 3e-3)
    for _ in range(32):  # 换三个起始网络量过：教 16 步只涨 1.3 到 1.6 倍，32 步涨 3.3 到 3.7 倍；不教，32 步都在 0.8 到 1.1 倍
        update(net2, opt, batch | text, joint.Config(goal=8, minibatch=128, epochs=1, tarot=1), True, 5.0)
    chance = lambda n: think(pick(batch, use)["x"], n).joint().gather(1, text["hint"][use][:, None]).exp().mean().item()
    assert chance(net2) > min(0.5, 2 * chance(net))


@pytest.mark.parametrize("topic", ("blue", "room"))
def test_training_with_a_lesson(tmp_path, monkeypatch, topic):
    """带着规则跑三次更新：力度逐次减小，记录里有建议的占比和照做的概率，跑完能写出总结。"""
    monkeypatch.setattr(joint, "DATA", tmp_path)
    monkeypatch.setattr(joint, "snapshot", lambda name: {"net": PlayNet().state_dict(), "shop": ShopNet().state_dict(), "config": {}})
    monkeypatch.setattr(splits, "DEV_PILOT", splits.DIAGNOSTICS[:8])
    monkeypatch.setattr(joint, "random_start", lambda rng, _: {**random_start(rng), "deck": BLUES["deck"], "levels": {"Pair": 40}})  # 没练过的策略也能走到商店，也打得出主力牌型
    # 编号 1 的初始网络爱打对子，规则才有得改。有的编号一开始只爱打单张，一条建议也没有
    cfg = joint.Config(start="T-x-s1-main", seed=1, updates=3, check=3, games=6, gift=12, practice=0, minibatch=64, shop_minibatch=64, tarot=1, standard=1, spectral=1, goal=8, curve="line2", dev="pilot", warm=1, teach=2, topic=topic, crew=2, flow=16)  # fmt: skip
    out = tmp_path / cfg.name
    out.mkdir()
    try:
        joint.train(cfg, out)
    finally:
        torch.use_deterministic_algorithms(False)
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["teach"] for r in rows] == [0.0, 1.0, 0.5] and all(0 <= r["told"] < 1 and 0 <= r["stray"] < 1 for r in rows) and (topic == "room" or any(r["told"] > 0 and 0 <= r["follow"] <= 1 for r in rows))
    joint.record(cfg, out)
    assert "幻灵包" in (out / "run.md").read_text()
