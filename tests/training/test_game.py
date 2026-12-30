"""Moving games forward: everything the engine allows can be chosen, the network sees in every phase the same thing in the same place, and several processes
play exactly the same games as one."""

from collections import Counter

import numpy as np
import pytest
from conftest import opening

torch = pytest.importorskip("torch")

from balatro_jokerless import Env  # noqa: E402

from training.consumables import slots  # noqa: E402
from training.crew import Crew, Squad, Start, begin, drive, play_out, priced  # noqa: E402
from training.encoding import BUY_AT, DEVICE, ITEM, N_DECK, N_HOLD, N_SUB, OUTLOOK, PICKS, SLOT_F, TICKET_AT, encode, item_of, shop_digits, upload  # noqa: E402
from training.game import Game, options, progress  # noqa: E402
from training.network import SELL, USE, Stop, decide, named, pack, refreshed, tokens, what  # noqa: E402
from training.tables import AIMED, BIGGER, CHOSEN, GROW, PLANET_HAND, POINTLESS, TICKETS, USELESS  # noqa: E402


def kind_of(key):
    return "" if key is None else "card" if isinstance(key, tuple) else "planet" if key in PLANET_HAND else "aimed" if key in AIMED else "voucher" if key in TICKETS else "other"


def excused(o, a):
    """Is this one of the few legal actions that are left out on purpose, see game.options."""
    key, size = item_of(o, a)[0], sum(len(o[zone]) for zone in ("hand", "unseen", "discard"))
    if a[0] == "buy_voucher":
        return key in (*POINTLESS, *BIGGER) or len(o["shop_vouchers"]) > len(TICKET_AT)
    if a[0] in ("buy_card", "buy_and_use", "pick", "use"):
        return key in POINTLESS or a[0] != "use" and size + (1 if isinstance(key, tuple) else GROW.get(key, 0)) > N_DECK
    return a[0] == "open_pack" and size >= N_DECK or a[0] == "skip_blind" and "tag_juggle" in o["skip_tags"]


def test_every_legal_action_is_offered(walks):
    """Outside of blinds. In blinds: what can be used or sold is what the engine allows; cards without any effect can only be sold."""
    seen, left = Counter(), Counter()
    for o, env, _ in walks:
        if o["phase"] == "hand":
            continue
        row, legal = options(o, env), {a[:2] for a in env.legal_actions()}
        mine = {a[:2] for a in row if a}
        assert mine <= legal and len(mine) == sum(a is not None for a in row)
        for a in legal - mine:
            assert excused(o, a), (o["phase"], a)
            left[a[0]] += 1
        for a in mine:
            seen[o["phase"], a[0], kind_of(item_of(o, a)[0])] += 1
    packs = ("planet_pack", "tarot_pack", "spectral_pack", "standard_pack")
    must = [(p, "sell", "aimed") for p in ("shop", "blind_select", *packs)] + [(p, "skip_pack", "") for p in packs]
    must += [("shop", "buy_card", "card"), ("shop", "buy_card", "planet"), ("shop", "buy_voucher", "voucher"), ("tarot_pack", "use", "aimed"), ("blind_select", "reroll_boss", "")]
    assert all(seen[k] for k in must), {k: seen[k] for k in must}
    assert set(left) <= {"buy_card", "buy_and_use", "pick", "use", "buy_voucher", "open_pack"}


def test_every_legal_action_in_a_blind(net, walks):
    some = [(o, env) for o, env, _ in walks if o["phase"] == "hand" and len(o["hand"]) <= 8 and o["blinds"][2] != "bl_serpent"]
    some = [x for x in some if x[0]["consumables"]][:200] + some[::15]
    joint, seen = decide(pack(encode([o for o, _ in some])), net).joint() > -50, Counter()
    for (o, env), row in zip(some, joint.tolist()):
        legal, held = env.legal_actions(), [k for k, _ in o["consumables"]]
        for k, name in enumerate(("play", "discard")):
            assert {PICKS[i] for i in range(N_SUB) if row[k * N_SUB + i]} == {a[1] for a in legal if a[0] == name}
        for i in range(N_HOLD):
            use, may = row[2 * N_SUB + i], any(a[:2] == ("use", i) for a in legal)
            assert row[2 * N_SUB + N_HOLD + i] == (("sell", i) in legal)
            assert use == may or may and (held[i] in USELESS or held[i] in AIMED)  # nothing to choose if every card in hand is like that already
            seen[use, may] += 1
    assert seen[True, True] > 50 and seen[False, True] <= 0.3 * seen[True, True]


# ---------------------------------------------------------------- one network for every phase


def test_blinds_and_shops_show_the_same_thing(walks):
    """The columns about the whole situation are the same whether they are worked out from a blind on the graphics card or written down for a shop."""
    raw = encode([o for o, *_ in walks if o["phase"] == "hand"][::5])
    assert torch.allclose(refreshed(raw)[0], raw.nums[:, OUTLOOK], atol=1e-5)
    n = 0
    for o, _, _ in walks:
        if o["phase"] != "shop" or not o["consumables"] or n > 60:
            continue
        there = encode([{**o, "phase": "hand", "hand": o["unseen"][:8], "unseen": o["unseen"][8:]}])
        glob, _, _, _, held = (torch.from_numpy(x).to(DEVICE) for x in shop_digits([o], [[None] * 20]))
        assert torch.allclose(tokens(slots(there), refreshed(there)[0]), tokens(held[:, :-1].unflatten(1, (N_HOLD, SLOT_F)), glob), atol=1e-5)
        n += 1
    assert n > 20


def test_order_of_the_slots_does_not_matter(net, walks):
    some = [o for o, *_ in walks if o["phase"] == "hand" and len(o["consumables"]) >= 2][:40]
    with torch.no_grad():
        a, b = (decide(pack(encode(x)), net) for x in (some, [{**o, "consumables": o["consumables"][::-1]} for o in some]))
    assert torch.allclose(a.value, b.value, atol=1e-5) and torch.allclose(a.sub.exp(), b.sub.exp(), atol=1e-5)
    two = [i for i, o in enumerate(some) if len(o["consumables"]) == 2]
    assert torch.allclose(a.use[two][:, [0, 1]].exp(), b.use[two][:, [1, 0]].exp(), atol=1e-5)


def test_action_numbers():
    act = torch.tensor([0, N_SUB, 2 * N_SUB, 2 * N_SUB + 2, 2 * N_SUB + 3, 2 * N_SUB + 5, 2 * N_SUB + 6], device=DEVICE)
    kind, sub = what(act)
    assert kind.tolist() == [0, 1, USE, USE + 2, SELL, SELL + 2, 0] and sub.tolist()[-1] == N_SUB
    assert named(torch.arange(8, device=DEVICE)).tolist() == [0, 1, USE, USE + 1, USE + 2, SELL, SELL + 1, SELL + 2]


def test_shelf_and_mixed_packs_are_priced(net):
    """With Magic Trick playing cards are on the shelf, with Omen Globe Spectral cards are among the Tarots: all of them get a price and, if needed, a target."""
    found = Counter()
    squad = Squad([Game(Env(*opening(i))) for i in (0, 1, 4, 6, 7, 10, 12, 13, 18, 19, 24, 25)])
    for _ in range(400):
        now = squad.look()
        if now is None or found["mixed"] > 3 and found["shelf"] > 3:
            break
        x, target = priced(net, now)
        doing = []
        for j, (_, g) in enumerate(squad.shops):
            o, row = g.obs, squad.slots[j]
            if o["phase"] == "tarot_pack" and any(k in CHOSEN for k in o["pack"]) and any(k in AIMED for k in o["pack"]):
                for i, k in enumerate(o["pack"]):
                    if k in CHOSEN or k in AIMED:
                        assert x.valid[j, i].item() == (target[j, i].item() >= 0) or row[i] is None
                        found["mixed"] += x.valid[j, i].item() and abs(x.item[j, i, ITEM["gain"].start].item()) > 0
            for i, (k, _) in enumerate(o["shop"] if o["phase"] == "shop" else ()):
                if isinstance(k, tuple) and row[BUY_AT[i]]:
                    assert x.item[j, BUY_AT[i], ITEM["price"].start] != 0 and x.item[j, BUY_AT[i], ITEM["gain"].start] == 0 and target[j, BUY_AT[i]] == -1
                    found["shelf"] += 1
            packs = [k for k, a in enumerate(row) if a and a[0] == "open_pack" and "arcana" in o["shop_packs"][a[1]][0]]  # open Arcana Packs, then leave
            k = packs[0] if packs else next(k for k, a in enumerate(row) if a and x.valid[j, k] and a[0] in ("skip_pack", "leave_shop", "play_blind"))
            doing.append((k, target[j, k].item()))
        hands = [(0, int(p.argmax())) for p in upload_scores(now, net)] if len(now.hands) else []
        squad.act(doing, hands)
    assert found["mixed"] > 3 and found["shelf"] > 3, found


def upload_scores(now, net):
    """Something sensible to play: the selections by how likely the network finds them."""
    return decide(pack(upload(*now.raw)), net).sub[:, 0].exp()


# ---------------------------------------------------------------- many games at once


def test_processes_play_the_same_games(net):
    """Several processes and a single one, playing game by game, give the same results and the same actions."""
    starts = [Start(*opening(i)[:2]) for i in range(9)]
    crew, alone = Crew(3), Squad([begin(s) for s in starts])
    crew.start(starts)
    for squad in (crew, alone):
        drive(net, squad, lambda x, _: net(x).logp.argmax(1), lambda x, _: decide(x, net).greedy())
    results, logs = crew.results(), crew.logs()
    crew.close()
    assert results == alone.results() and logs == {i: g.log for i, g in alone.games.items()}
    assert all(r["stage"] % 3 == progress_of(starts[i], logs[i]) % 3 for i, r in results.items())
    again, stage = play_out(net, [s.seed for s in starts[:3]], workers=2)
    assert len(again) == 3 and stage.tolist() == [progress_of(Start(s.seed), log) for s, log in zip(starts, again)]


def progress_of(start, log):
    """Blinds beaten, counted by going through the actions again."""
    env, done = begin(start).env, 0
    env = Env(start.seed, start.state)
    for a in log:
        before = env.observe()
        events = env.step(a)[2]
        if a[0] == "play":
            done = progress(before, any(e[0] in ("blind_defeated", "won") for e in events))
    return done


def test_flow_replaces_finished_games(net):
    """The number of running games stays the same, every game gets the next number, and each is played as if it were alone."""
    launch = lambda i: Start(*opening(i)[:2])
    crew = Crew(3, launch).flow(8)
    drive(net, crew, lambda x, _: net(x).logp.argmax(1), lambda x, _: decide(x, net).greedy(), enough=lambda: len(crew.over) >= 12)
    over = dict(crew.over)
    crew.close()
    some = sorted(over)[:6]
    alone = Squad([begin(launch(i)) for i in some])
    drive(net, alone, lambda x, _: net(x).logp.argmax(1), lambda x, _: decide(x, net).greedy())
    assert [over[i] for i in some] == [r for _, r in sorted(alone.results().items())]


def test_short_games_stop_in_the_next_shop(net):
    """until: the game ends in the first shop after the Boss of that Ante, which is still looked at once because its value counts as the result."""
    starts, looked = [Start(*opening(i)[:2], until=1) for i in range(12)], Counter()
    squad = Squad([begin(s) for s in starts])

    def buy(x, who):
        looked.update(i for i, (n, g) in zip(who.tolist(), squad.shops) if g.obs["ante"] > 1)
        return net(x).logp.argmax(1)

    drive(net, squad, buy, lambda x, _: decide(x, net).greedy())
    results = squad.results()
    stopped = {i for i, r in results.items() if r["stopped"]}
    assert stopped == set(looked) and all(looked[i] == 1 and results[i]["stage"] == 3 for i in stopped) and all(results[i]["stage"] < 3 for i in set(results) - stopped)


def test_errors_reach_the_main_process():
    crew = Crew(2)
    with pytest.raises(RuntimeError, match="error in a game process"):
        crew.start([Start(1), Start(2, {"vouchers": ["no such voucher"]})]).look()
    crew.close()


def test_a_position_given_as_numbers_is_complete(net, walks):
    """Whatever is stored of a shop position is enough to compute the same answer again."""
    some = [(o, env) for o, env, _ in walks if o["phase"] == "shop"][:30]
    x = Stop(*(torch.from_numpy(v).to(DEVICE) for v in shop_digits([o for o, _ in some], [options(o, env) for o, env in some])))
    with torch.no_grad():
        whole, parts = net(x), [net(Stop(*(f[i : i + 1] for f in x))) for i in range(len(some))]
    assert torch.allclose(whole.logp.exp(), torch.cat([p.logp for p in parts]).exp(), atol=1e-5) and torch.allclose(whole.value, torch.cat([p.value for p in parts]), atol=1e-5)
    assert (whole.logp.exp().sum(1) - 1).abs().max() < 1e-4
    assert np.isfinite(whole.value.cpu().numpy()).all()
