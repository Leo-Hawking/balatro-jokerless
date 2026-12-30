"""One game, moved forward from decision to decision, and what can be chosen outside of blinds."""

from collections import Counter

from .consumables import AIMS
from .encoding import BUY_AT, LAST_KINDS, N_CHOICES, N_DECK, N_PACKS, N_PICKS, N_SHELF, PICKS, SELL_AT, TICKET_AT, USE_AT, WIDE
from .network import SELL, USE
from .tables import BIGGER, GROW, JUGGLE, PACKS, PLANET_HAND, POINTLESS, SLOTS


def roomy(o, more):
    """Would the hand still be small enough for the network if the hand size grew by `more`? Juggle Tags waiting for the next blind count too."""
    return o["hand_size"] + more + JUGGLE * sum(k == "tag_juggle" for k, _ in o["tags"]) <= WIDE


def doors(o, env):
    """Before a blind: play it, skip it for its Tag, or pay for another Boss. Skipping is closed only if Juggle Tags would make the hand too large."""
    out = [("play_blind",)]
    if o["next_blind"] != "Boss":
        double = sum(k == "tag_double" for k, _ in o["tags"])  # each copies the next Tag
        if o["skip_tags"][SLOTS[o["next_blind"]]] != "tag_juggle" or roomy(o, JUGGLE * (1 + double)):
            out.append(("skip_blind",))
    if {"v_directors_cut", "v_retcon"} & set(o["vouchers"]) and ("reroll_boss",) in env.legal_actions():
        out.append(("reroll_boss",))
    return out


def options(o, env):
    """The N_CHOICES options in a shop, an open pack or before a blind, each in its fixed place (see encoding.py), None where there is nothing.
    Target cards are left open; crew.priced fills them in by looking ahead.

    Everything the engine allows is offered, with two exceptions. Things without any effect in this challenge (tables.POINTLESS). And what the network could
    not be shown afterwards: a deck of more than N_DECK cards or a hand of more than WIDE. If three or more vouchers are on display, the first two are
    offered, and the next one after one of them is bought."""
    slots, seen, size, tickets = [None] * N_CHOICES, set(), sum(len(o[zone]) for zone in ("hand", "unseen", "discard")), iter(TICKET_AT)
    useful = lambda key: key not in POINTLESS and size + (1 if isinstance(key, tuple) else GROW.get(key, 0)) <= N_DECK
    for a in doors(o, env) if o["phase"] == "blind_select" else ():
        slots[LAST_KINDS[a[0]] - 1] = a
    for a in env.legal_actions():
        if a[:2] in seen:  # the same card with other targets
            continue
        seen.add(a[:2])
        kind, i = (*a, None)[:2]
        if kind == "sell":
            slots[SELL_AT[i]] = a
        elif kind == "use" and useful(o["consumables"][i][0]):
            slots[USE_AT[i]] = ("use", i, None)
        elif kind == "pick" and useful(o["pack"][i]):
            slots[i] = ("pick", i, None)
        elif kind == "skip_pack":
            slots[N_PICKS] = a
        elif kind in ("buy_and_use", "buy_card") and useful(o["shop"][i][0]):
            slots[i if kind == "buy_and_use" else BUY_AT[i]] = a
        elif kind == "open_pack" and (size < N_DECK or o["shop_packs"][i][0] not in PACKS["Standard"]):
            slots[N_SHELF + i] = a
        elif kind in ("reroll", "leave_shop"):
            slots[N_SHELF + N_PACKS + (kind == "leave_shop")] = a
        elif kind == "buy_voucher" and (key := o["shop_vouchers"][i][0]) not in POINTLESS and (key not in BIGGER or roomy(o, 1)):
            if (at := next(tickets, None)) is not None:
                slots[at] = a
    return slots


def progress(o, cleared):
    """How many blinds are behind the player: 3 per Ante. o is the position before the last play, cleared whether that play won the blind."""
    return max(0, 3 * (o["ante"] - 1) + SLOTS[o["next_blind"]] + bool(cleared))


class Game:
    """Stops at every decision; obs is the position there, or None when the game is over. A blind with nothing to decide before it is simply played.
    until: if not 0, stop in the first shop after the Boss of this Ante (crew.Squad does that)."""

    def __init__(self, env, until=0):
        self.env, self.until, self.log, self.count = env, until, [], Counter()
        self._advance()

    def _do(self, action):
        self.log.append(action)
        return self.env.step(action)[2]

    def _advance(self):
        while True:
            self.obs = o = self.env.observe()
            if o["phase"] in ("won", "lost"):
                self.obs = None
            elif o["phase"] == "blind_select" and not o["consumables"] and len(doors(o, self.env)) == 1:
                self._do(("play_blind",))
                continue
            return

    def note(self, action):
        """Count what was done, by what it was done with."""
        kind, o = action[0], self.obs
        if kind == "open_pack":
            kind = o["shop_packs"][action[1]][0].split("_")[1]
        elif kind in ("buy_and_use", "buy_card"):
            item = o["shop"][action[1]][0]
            kind = "card" if isinstance(item, tuple) else ("planet" if kind == "buy_and_use" else "hold_planet") if item in PLANET_HAND else "tarot"
        elif kind == "buy_voucher":
            self.count[o["shop_vouchers"][action[1]][0]] += 1
        elif kind == "sell" and o["consumables"][action[1]][0] in PLANET_HAND:
            kind = "sell_planet"
        elif kind == "use" and o["phase"].endswith("_pack"):
            kind = "use_in_pack"
        self.count[kind] += 1

    def shop(self, action):
        """One of options."""
        self.note(action)
        self._do(action)
        self._advance()

    def play(self, kind, sub):
        """In a blind. kind: 0 play, 1 discard, USE + i, SELL + i. sub: which cards, as a place in PICKS; for USE the targets as a place in AIMS, -1 for none.
        Returns whether the blind was won."""
        if kind >= USE:
            sell, i = kind >= SELL, kind % USE
            planet = self.obs["consumables"][i][0] in PLANET_HAND
            self.count[("sell_planet" if planet else "sell") if sell else "used_planet" if planet else "used"] += 1
            self._do(("sell", i) if sell else ("use", i, AIMS[sub] if sub >= 0 else None))
            self._advance()
            return False
        events = self._do(("discard" if kind else "play", PICKS[sub]))
        self._advance()
        return any(e[0] in ("blind_defeated", "won") for e in events)
