# Training interface

Python package `balatro_rl`, with type stubs in [py/balatro_rl.pyi](../py/balatro_rl.pyi). Install: `maturin develop --release -m py/Cargo.toml`.

```python
import random
from balatro_rl import Env

env, done = Env(seed=1, score_scale=0.2), False
while not done:
    seen = env.observe()
    action = random.choice(env.legal_actions())
    reward, done, events = env.step(action)   # 1 for a win, otherwise 0
```

| Method | Description |
|---|---|
| `Env(seed, start_state=None, score_scale=1.0)`, `reset(...)` | An integer seed uses fast random numbers; use this for training. A string (1 to 8 characters from `1-9A-Z`) is an original seed and matches the original game step by step |
| `observe()` | The visible state, as a dictionary |
| `legal_actions()` | All legal actions. Never empty while the game is unfinished |
| `step(action)` | Returns `(reward, done, events)`. An illegal action raises `ValueError` and changes nothing |
| `clone()` | Full copy, **including the hidden parts and random numbers** |
| `resample_hidden(seed=None)` | Redraws everything hidden and all future random numbers; `observe()` stays the same |
| `set_boss(key)` | Replaces this Ante's Boss, ignoring minimum Antes. Choices are in `BOSSES` |

`ValueError` messages are in Chinese.

For search, copy first and then resample. Otherwise the search peeks at the deck order:

```python
trial = env.clone()
trial.resample_hidden()
trial.step(action)
```

A fuller example: for each candidate action, resample several times, play randomly to the end of the round, and pick the action with the highest average score. It only demonstrates the interface and is not a serious strategy.

```python
import random
from balatro_rl import Env

def rollout(env, action, seed):
    """Resample, take this action, then play randomly to the end of the round. Returns the points scored."""
    trial, rng, score = env.clone(), random.Random(seed), 0.0
    trial.resample_hidden(seed)
    while True:
        _, done, events = trial.step(action)
        score += sum(e[4] for e in events if e[0] == "hand_scored")
        if done or trial.observe()["phase"] != "hand":
            return score
        action = rng.choice([a for a in trial.legal_actions() if a[0] in ("play", "discard")])

def choose(env, rng):
    actions = env.legal_actions()
    if env.observe()["phase"] != "hand":
        return rng.choice(actions)
    some = rng.sample(actions, min(30, len(actions)))
    return max(some, key=lambda a: sum(rollout(env, a, seed) for seed in range(8)))

env, rng, done = Env(1, score_scale=0.2), random.Random(0), False
while not done:
    reward, done, events = env.step(choose(env, rng))
print("won" if reward else "lost", env.observe()["ante"])
```

## Custom start

Anything not given in `start_state` is the same as a normal start:

```python
{
    "deck": [("Spades", 14), ("Hearts", 2, "m_glass", "polychrome", "Red")],  # suit, rank, enhancement, edition, seal
    "vouchers": ["v_paint_brush", "v_palette"],  # a tier-2 voucher needs its tier-1 voucher too
    "dollars": 20,
    "levels": {"Pair": 3},
    "consumables": ["c_death"],                  # Tarot and Planet cards only
    "ante": 5,                                   # start at the Small Blind of this Ante, 1 to 8
}
```

Starting with Hieroglyph or Petroglyph still reduces hands or discards, but the Ante is 1 unless `ante` says otherwise. When starting at a later Ante, each earlier Ante counts as having shown one Boss.

## Actions

Positions start at 0. Cards in hand are given as a bit mask: bit n is the nth card in `observe()["hand"]`.

| Action | Form |
|---|---|
| Blind select | `("play_blind",)`, `("skip_blind",)`, `("reroll_boss",)` |
| Play, discard | `("play", 0b10110)`, `("discard", 0b1)` |
| Shop | `("buy_card", i)`, `("buy_and_use", i)`, `("buy_voucher", i)`, `("open_pack", i)`, `("reroll",)`, `("leave_shop",)` |
| Pack | `("pick", i, targets)`, `("skip_pack",)` |
| Consumables | `("use", slot, targets)`, `("sell", slot)` |

`targets` is `None`, a bit mask of hand positions, or `(card to change, card to copy)` for Death. Played cards are arranged automatically for the highest multiplier.

## Fields of observe()

A card is `(suit, rank, enhancement, edition, seal, played this Ante, debuffed)`, with ranks from 2 to 14 and 14 for the Ace. All other names are the original keys. The full lists are `HANDS`, `CONSUMABLES`, `VOUCHERS`, `TAGS`, `PACKS`, `BOSSES`, `ENHANCEMENTS`, `EDITIONS`, `SEALS` and `SUITS`.

| Field | Meaning |
|---|---|
| `phase` | `blind_select`, `hand`, `shop`, `tarot_pack`, `planet_pack`, `spectral_pack`, `standard_pack`, `won`, `lost` |
| `ante`, `round`, `dollars`, `chips`, `target`, `score_scale` | Ante, round, money, points scored, current target (0 outside a round), target score factor |
| `next_blind`, `blinds`, `targets` | Position of the current or next blind; this Ante's three blinds and their targets |
| `skip_tags`, `orbital` | Tags for skipping the Small and Big Blind; the hand that is levelled up if the tag is Orbital |
| `boss_rerolled`, `bosses_used` | Whether the Boss was rerolled this Ante; how often each Boss has appeared |
| `eye_used`, `mouth_hand` | Hands already used against The Eye; the hand The Mouth is locked to |
| `hands_left`, `discards_left`, `hands_played`, `discards_used` | Remaining and used counts this round |
| `round_hands`, `round_discards`, `hand_size`, `extra_hand_size` | Counts per round; hand size, and the part of it added temporarily by Juggle |
| `hand`, `forced` | Cards in hand, with hidden cards as `None` at the end, from high to low rank; positions forced by Cerulean Bell |
| `maybe` | What the hidden cards in hand can be: 12 equally likely guesses, each listing the hidden cards in the same order as in `hand`. Empty when there are none |
| `deck_count`, `unseen` | Number of cards in the deck; all unseen cards, meaning the deck plus hidden cards |
| `discard`, `discard_hidden` | Visible cards in the discard pile; number of cards discarded without being turned over |
| `levels`, `times_played`, `visible_hands` | Poker hand levels, times played, and discovered hands |
| `most_played`, `last_hand`, `total_hands_played`, `unused_discards`, `skips` | The hand The Ox targets, the last hand played, and counters used by some tags |
| `consumables`, `consumable_slots`, `last_used` | Consumables with sell values, number of slots, the card The Fool would copy |
| `vouchers`, `voucher`, `tags` | Vouchers owned; this Ante's voucher, `None` until it has been shown; tags held |
| `shop`, `shop_vouchers`, `shop_packs`, `reroll_cost` | Items in the shop and their prices |
| `pack`, `pack_choices` | The open pack and the number of picks left |

## Events

`step` returns what happened in that step. Shaping rewards are up to the training code:

`("blind_started", blind, target)`, `("hand_scored", hand, chips, mult, score)`, `("hook_discarded", count)`, `("blind_defeated", blind, income)`, `("card_added", card)`, `("card_destroyed", card)`, `("consumable_created", consumable)`, `("tag_gained", tag)`, `("tag_used", tag)`, `("level_changed", hand, new level)`, `("dollars_changed", net change)`, `("won",)`, `("lost",)`.

## What is hidden

Hidden: deck order, hidden (face-down) cards, unopened packs, random number state, and the voucher before the first shop. Points that are easy to miss:

- **Hidden cards count as `unseen`.** If only the deck were listed, the missing card would be the hidden one.
- **Hidden cards can be narrowed down by sorting.** The player can sort the hand by rank or by suit at any time, and face-down cards move along. A hidden card between two Spades is a Spade, and one between a 10 and a 9 is a 10 or a 9. [engine/src/guess.rs](../engine/src/guess.rs) works out everything that both orders allow, including what cards already played have shown, and `maybe` lists 12 guesses spread evenly over all possibilities. What was worked out about a card is forgotten when it is discarded.
- **A hidden card stays hidden after being discarded** until the round ends. Playing it reveals it.
- **A hidden card changed by a consumable is revealed**, as it is in the original. The evidence is in "What is visible" in [MECHANICS.md](MECHANICS.md).

The result of `resample_hidden()` depends only on what is visible, what the player has already seen, and the seed. Hidden cards in hand are drawn from the possibilities that both sort orders allow, each equally likely. Two cases follow the player's memory: cards from a hand used earlier in the same shop stay at the bottom of the deck, and hidden cards under The Mark are always face cards. Inferences such as working out hidden cards from the score are not made.

## Information-leak tests

[engine/tests/leak.rs](../engine/tests/leak.rs) plays 3,600 random games that meet every Boss, half of the time with a Boss that turns cards face down. At every step it randomly changes the hidden parts in a way that leaves both sort orders looking the same, and `observe()` and `legal_actions()` must be exactly the same; about 240,000 states, each changed twice. It also checks that:

- two states that differ only in hidden content become identical after resampling with the same seed, so resampling does not peek;
- after resampling every unseen card is equally likely, and hidden cards in hand follow the same distribution as trying every possible set of cards and keeping those that look the same in both orders.

The tests themselves were tested by breaking the code in 16 places on purpose. 15 were detected. The remaining one removes the reordering before actions are listed; the result is the same either way, so it is not a leak.

[tests/leak/test_env.py](../tests/leak/test_env.py) checks again from the Python side and tests custom starts, illegal actions and `set_boss`.

## Throughput

Measured on 2026-12-25 on an AMD Ryzen 9 9955HX (16 cores, 32 threads, WSL2). States come from random games with a target score factor of 0.001.

| Operation, single thread | Rust | Python |
|---|---|---|
| `clone` | 0.15 µs | 0.14 µs |
| `clone` + `step` | 0.63 µs | 0.89 µs |
| `clone` + `resample_hidden` | 0.94 µs | 0.96 µs |
| `observe` | 2.1 µs | 11.6 µs |
| `legal_actions` | 1.2 µs | 6.7 µs |

| Complete random games | Rust | Python |
|---|---|---|
| Single thread, no observation | 675,000 steps/s | 133,000 steps/s |
| Single thread, observing every step | 274,000 steps/s | 51,000 steps/s |
| 16 threads (16 processes in Python), observing every step | 3,196,000 steps/s | 559,000 steps/s |

Python spends most of its time building dictionaries and tuples. If this limits training later, encoding into arrays can move to Rust.

To measure again:

```bash
cargo run --release -p balatro-engine --example throughput
python py/bench.py
```
