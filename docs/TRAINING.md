# The player and its training

A single neural network plays the whole Jokerless challenge. It beats all 8 Antes in **38.8%** of games (95% margin ±1.1 points), measured once on 8,192 openings that nothing had used before.

| | |
|---|---|
| [The player](#the-player) | What it sees, what it can do, how it chooses |
| [Training](#training) | What it is rewarded for, which games it learns from |
| [Commands](#commands) | Train another round, compare two versions, read or watch a game |
| [Measuring](#measuring) | How to tell a better version from a lucky one |
| [Files](#files) | What is in `training/` |

## The player

One network of 1.58 million parameters ([network.py](../training/network.py)) makes every decision. It gets only what `observe()` shows, turned into numbers by [encoding.py](../training/encoding.py).

- **It sees the same things in the same places everywhere:** the whole deck, every consumable held, levels, money, the Boss, vouchers. In a blind it also gets, for each of the 218 ways to select 1 to 5 of 8 cards, what that play scores now and what the cards kept have a chance of becoming.
- **It can do nearly everything the game allows.** Left out are things without any effect in this challenge (Blank, Antimatter, The Wheel of Fortune, Temperance, Judgement) and what it could not be shown afterwards: a deck of more than 90 cards or a hand of more than 16. [game.py](../training/game.py) has the exact list.
- **Target cards are chosen by looking one step ahead** ([lookahead.py](../training/lookahead.py)). Every way to use a Tarot is tried on the position, and the value head says which result is best. The same gives a price for playing cards on offer. When Death could be combined with another card, it looks two steps ahead.
- **Its value head estimates the chance of beating each Ante.** Only the last one counts; the other seven help it to understand a position.

Why a single network: an earlier version had one for blinds and one for the shop. Neither could weigh "use this Tarot now" against "keep it for the next pack or Boss", because the other half of that choice belonged to the other network. Merging them and training another round raised the win rate from 29.4% to 32.7%.

## Training

- **Reward:** 1 for beating Ante 8, otherwise 0. Nothing else pays.
- **Method:** PPO. All decisions of a game, in blinds and in shops, form one line in the order they were made, so spending a card to win a blind is weighed against what it could have done in the next shop.
- **Games:** each update uses about 2,400 of them. 200 are ordinary games and 40 start with a changed deck ([decks.py](../training/decks.py)). The rest are practice games from saved positions ([pool.py](../training/pool.py)): at a Boss's door, in the first shop of an Ante, with Blue Seals in the deck, or with an Observatory. A player seldom gets into some of these positions by itself and would never learn what they are worth.
- **Three trainings, one network:** the same start is trained three times on different openings, and the parameters are averaged. What the three learned in common stays; the luck of a single run mostly cancels.

**Training starts from a trained network,** and one comes with the code: [training/player.pt](../training/player.pt), 6 MB, is the player described here. A beginner never wins, so this reward alone would teach it nothing. The first networks were trained in stages, with a reward for every Ante; that code is not part of `main`.

## Commands

Training needs PyTorch and an NVIDIA graphics card; times are for an RTX 5060 Laptop with 8 GB. Everything is saved in `data/training/`, which is not committed: a run is a folder there, with its settings, one line of numbers per update, and its networks. The network that comes with the code is used like a run named `player`.

```bash
pip install torch numpy
python -m training.rounds go player next --seeds 301 302 303    # one round from the run player, about 3 hours; the result is next-mean
python -m training.rounds tell player next-mean                 # compare the two
```

| Step of `go` | Time | What it does |
|---|---:|---|
| Exam of `player` | 18 min | Only if it has not been played yet. The practice positions are taken from these games |
| Calibrate | 10 min | Shifts the value head until it agrees with how games really end, and saves `player-fit`. An averaged network plays better than its value head believes |
| Train three times | 3 × 43 min | The settings are in `Train` in [learn.py](../training/learn.py) |
| Average | | Writes `next-mean` |
| Exam | 18 min | 8,192 whole games; every action is saved |

- **If it breaks off, give the same command again.** Finished steps are skipped, and a training continues from what it saved last.
- **Use new `--seeds` every time.** Each number stands for its own openings.
- **Make new practice positions when the player has become much better:** `python -m training.pool pool next-mean`, 20 seconds. Otherwise the old ones are used again.
- **Leave the computer alone meanwhile.** With 12 GB of memory, tests next to a training push it to disk and make it several times slower.

To see how it plays, no graphics card needed:

```bash
python -m training.replay player 2190000                       # print one game step by step
python -m training.replay player 7QK2M4XA --watch games.jsonl  # prepare a game for the real Balatro, see oracle/README.md
```

## Measuring

- **Always compare on the same openings.** `rounds exam` plays the same 8,192 every time ([splits.py](../training/splits.py)), and `tell` works with the difference per opening. The margin of a comparison is about ±1.3 points; two separate win rates would need twice as many games for that.
- **Confirm a final version once with `exam RUN --fresh`.** After many versions have been picked by the usual exam, its result is a little too good.
- **"Not significant" does not mean "no better".** Also compare how two versions play: levels, cards bought, how the deck changes. The saved games have all of it.
- **During training the win rate looks low,** around 20%. The player then tries things out; in the exam it always takes the action it likes best.

| Same 8,192 openings | Win rate | Points more than the first | Antes beaten |
|---|---:|---:|---:|
| Two networks, one for blinds and one for shops; a reward for every Ante | 29.4% |  | 4.71 |
| One network for both; a reward for every Ante | 32.7% | +3.4 ±1.3 | 4.82 |
| One network, every action open, only winning pays | 36.8% | +7.4 ±1.3 | 4.79 |
| The same, trained one more round | 38.6% | +9.3 ±1.3 | 4.83 |
| **This player:** the same, trained two more rounds | 39.9% | +10.6 ±1.3 | 4.81 |
| The same, trained three more rounds | 39.6% | +10.2 ±1.3 | 4.81 |

**More rounds of the same kind no longer help.** The last two rounds together added 1.0 ±1.3 points, so training stopped there. On the unused openings this player won 1.9 ±1.3 points more than the one before the extra rounds (38.8% and 36.9%). Going further needs a change in how it is trained.

## Files

| | |
|---|---|
| [tables.py](../training/tables.py), [encoding.py](../training/encoding.py) | The rules as tables; positions as numbers; what every play scores, computed for thousands of positions at a time on the graphics card |
| [consumables.py](../training/consumables.py), [lookahead.py](../training/lookahead.py) | What each Tarot does to a position; choosing targets and prices by looking ahead |
| [network.py](../training/network.py) | The network |
| [game.py](../training/game.py), [crew.py](../training/crew.py) | One game from decision to decision; 1,024 games at once in 8 processes |
| [learn.py](../training/learn.py), [pool.py](../training/pool.py), [decks.py](../training/decks.py) | One training run; where its games start |
| [rounds.py](../training/rounds.py), [replay.py](../training/replay.py) | A whole round, exams, comparisons; reading games |
| `tests/training/` | About 3 minutes without a graphics card. What the graphics card computes is compared with the engine really doing it |

## Known weaknesses

- **Half of all games end before Ante 6.** Antes 2 to 4 cost the most, 38% of all games: the deck and the levels are still weak there. Since only winning pays, it gets past Ante 3 a little less often than its predecessor, 67% instead of 72%, and wins more in the end.
- **It nearly always plays Straights:** they are the main hand in 93% of its wins, a Flush in the other 7%. It does not turn to Four of a Kind or Full House, even with a deck that would suit them.
- **It uses a good deck but seldom builds one.** Its winning decks have 50 cards, and the most frequent suit makes up a third of them; in the standard deck it is a quarter.
- **The Flint, The Water, The Wall and The Hook** cause 36% of the lost Boss fights. It beats The Flint three times out of four, most other Bosses nine times out of ten.
- **Slots are sometimes full when Blue Seals pay out.** 0.24 Planet cards per game are lost that way, out of 2.6.
- **It has nearly given up Observatory.** It was shown how to use it, but buys it only 25% of the time when it can, down from 83% before the last two rounds, and then holds only 0.2 Planet cards of its main hand on average. Few games ever offer one, so training says little about what it is worth.
- **It could use more money early.** With an earlier version, $10 more at the start raised the win rate from 29% to 49%. No way of playing that earns more has been found.
