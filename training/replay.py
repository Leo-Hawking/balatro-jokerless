"""Print a game step by step, or prepare games for the real game to play.

    python -m training.replay RUN 2190000                       # the network of this run plays this opening
    python -m training.replay RUN 7QK2M4XA --watch games.jsonl  # a seed of the original game. oracle/README.md says how to watch the file being played
"""

import argparse
import json
from pathlib import Path

import torch
from balatro_jokerless import Env

from .crew import Squad, Start, begin, drive, play_out
from .encoding import PICKS, item_of
from .network import SELL, USE, decide, what
from .rounds import player
from .tables import H, KEYS, PLANET_HAND, table

RANK = {11: "J", 12: "Q", 13: "K", 14: "A"}
SUIT = {"Spades": "♠", "Hearts": "♥", "Clubs": "♣", "Diamonds": "♦"}
SHORT = {**{e["key"]: e["name"].split()[0].lower() for e in table("enhancements")}, "holo": "holographic"}
NAME = {x["key"]: x["name"] for t in ("tarots", "planets", "spectrals", "vouchers", "boosters", "tags", "blinds") for x in table(t)}
VERBS = {
    "buy_and_use": "buy and use", "buy_card": "buy", "open_pack": "open", "buy_voucher": "buy", "pick": "take", "use": "use", "sell": "sell",
    "reroll": "reroll the shop", "leave_shop": "leave the shop", "skip_pack": "take nothing more", "play_blind": "play the blind", "skip_blind": "skip for", "reroll_boss": "reroll the Boss",
}  # fmt: skip


def card(c, hidden="hidden"):
    """10♠, with whatever was added to it in brackets. Debuffed cards are marked with x."""
    if c is None:
        return hidden
    more = [SHORT.get(x, str(x).lower()) for x in c[2:4] if x] + ([f"{c[4].lower()} seal"] if c[4] else [])
    return ("x" if c[6] else "") + RANK.get(c[1], str(c[1])) + SUIT[c[0]] + (f"[{', '.join(more)}]" if more else "")


def say(o, action, hidden=lambda i: "hidden"):
    """An action in words. hidden: what to call the i-th card in hand if it is face down."""
    kind, chosen = action[0], lambda mask: " ".join(card(c, hidden(i)) for i, c in enumerate(o["hand"]) if mask >> i & 1)
    if kind in ("play", "discard"):
        return f"{kind} {chosen(action[1])}"
    key, _ = item_of(o, action)
    text = VERBS[kind] + (f" {card(key) if isinstance(key, tuple) else NAME[key]}" if key else "")
    if kind in ("buy_and_use", "use", "pick") and key in PLANET_HAND:
        text += f" ({PLANET_HAND[key]} to level {o['levels'][PLANET_HAND[key]] + 1})"
    if (aim := (*action, None, None)[2]) is not None:
        text += f" on {card(o['hand'][aim[0]])}, making it {card(o['hand'][aim[1]])}" if isinstance(aim, tuple) else f" on {chosen(aim)}"
    return text


def where(o):
    blind = NAME[o["blinds"][2]] if o["next_blind"] == "Boss" else f"{o['next_blind']} Blind"
    if o["phase"] == "hand":
        return f"Ante {o['ante']}, {blind}: {max(o['target'] - o['chips'], 0):,.0f} points to go, {o['hands_left']} hands, {o['discards_left']} discards"
    return f"Ante {o['ante']}, {'before the ' + blind if o['phase'] == 'blind_select' else o['phase'].replace('_', ' ')}, ${o['dollars']}"


def story(root, log):
    """A game as text, one line per action."""
    env, lines = Env(root), [f"Opening {root}. Debuffed cards are marked with x."]
    for action in log:
        o = env.observe()
        events = env.step(action)[2]
        if action[0] == "play_blind":
            lines += ["", f"{where(env.observe())}, ${o['dollars']}"]
            continue
        line = f"  hand {' '.join(map(card, o['hand']))} | " if action[0] in ("play", "discard") else "  "
        line += say(o, action) + (f", ${o['dollars']}" if action[0] == "leave_shop" else "")
        for e in events:
            if e[0] == "hand_scored":
                line += f" | {e[1]}, {e[4]:,.0f} points"
            elif e[0] in ("blind_defeated", "won", "lost"):
                line += {"blind_defeated": " | beaten", "won": " | the game is won", "lost": " | lost"}[e[0]]
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------- for the real game


def dark(o):
    """What each hidden card in hand can be: [[its place in hand, "9♠ 10♠"]], None instead of more than 5 cards. The engine works this out from how the hand is
    sorted, see `maybe` in docs/API.md."""
    out = []
    for j, i in enumerate(i for i, c in enumerate(o["hand"]) if c is None):
        some = sorted({(-v[j][1], v[j][0]) if v[j][2] != "m_stone" else (0, "") for v in o["maybe"]})
        out.append([i, " ".join(card((s, -r, None, None, None, False, False)) if r else "a Stone Card" for r, s in some) if len(some) <= 5 else None])
    return out or None


def watched(net, seed, most=4):
    """Play an opening, and note before every action how likely the network found it and the best others. One line of the file oracle/real/show.lua gets."""
    squad, notes = Squad([begin(Start(seed))]), {}
    (game,) = squad.games.values()

    def note(p, best, name):
        """p: probability of every option; best: the one taken."""
        some = [best] + [i for i in p.topk(min(most, len(p))).indices.tolist() if i != best and p[i] > 0]
        rows = [[name(i), round(p[i].item(), 3)] for i in some[:most]]
        notes[len(game.log)] = {"title": where(game.obs), "columns": ["probability"], "pick": 1, "rows": rows, "dark": dark(game.obs)}

    def buy(x, _):
        p = net(x).logp[0].exp()
        note(p, best := int(p.argmax()), lambda i: say(game.obs, squad.slots[0][i]))
        return torch.tensor([best], device=p.device)

    def fight(x, _):
        moves = decide(x, net)
        p, (kind, sub) = moves.joint()[0].exp(), moves.greedy()
        kinds, subs = (v.tolist() for v in what(torch.arange(len(p), device=p.device)))

        def name(i):
            k = kinds[i]
            action = (("play", "discard")[k], PICKS[subs[i]]) if k < USE else ("sell" if k >= SELL else "use", k % USE)
            return say(game.obs, action, lambda j: f"hidden card @{j}@")  # the plan replaces @j@ by its place on the screen

        note(p, next(i for i, k in enumerate(kinds) if k == kind[0] and (k >= USE or subs[i] == sub[0])), name)
        return kind, sub

    with torch.no_grad():
        drive(net, squad, buy, fight)
    alone = {"title": f"Seed {seed}", "columns": [], "pick": 1, "rows": [], "dark": None}  # a blind that was played without anything to decide
    return {"seed": seed, "title": f"Seed {seed}", "actions": game.log, "notes": [notes.get(i, alone) for i in range(len(game.log))], "stage": squad.results()[0]["stage"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("openings", nargs="+", help="numbers, or seeds of the original game: 8 letters and digits")
    parser.add_argument("--watch", type=Path, metavar="FILE", help="write the games to this file for the real game")
    args = parser.parse_args()
    roots, net = [int(x) if x.isdecimal() and not args.watch else x for x in args.openings], player(args.run)
    if args.watch:
        games = [watched(net, x) for x in roots]
        args.watch.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in games))
        print("\n".join(f"{g['seed']}: {len(g['actions'])} actions, {g['stage'] // 3} Antes beaten" for g in games))
        return
    logs, stage = play_out(net, roots, workers=1)
    for root, log, s in zip(roots, logs, stage):
        print(story(root, log), f"\n{s // 3} Antes beaten\n")


assert set(NAME) >= set(KEYS) and len(H) == 12

if __name__ == "__main__":
    main()
