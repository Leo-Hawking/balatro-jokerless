# Training

How the Jokerless player is built, trained and measured, and where everything is. What was tried, what failed and why is in [TRAINING_LOG.md](TRAINING_LOG.md) (in Chinese), one entry per bottleneck.

## Result of version 1

Version 1 beats all 8 Antes in **28.5%** of games (95% error ±1.0), measured once on 8,192 openings nothing had used before. The network it was trained on from won 26.6% of the same openings, 1.9 ±1.2 points less. Letting its three trainings vote instead of averaging them gives 29.1%, no clear difference (+0.5 ±1.2) for three times the computation.

How it got there:

| Stage | What was new | Win rate at Ante 8 | Antes beaten per game |
|---|---|---:|---:|
| Ante 1, then Ante 2 | PPO for hands; the shop learned as well; Tarots | 0.0% | 2.34 |
| All 8 Antes | A reward for every Ante beaten | 0.5% | 3.20 |
| Deck building | Games that start with a gift deck, demonstrations for Blue Seals and Death, Standard and Spectral packs | 5.4% | 3.69 |
| More actions | Vouchers, skipping blinds, selling planets | 13.1% | 4.02 |
| Steeper rewards | More ordinary games; each Ante pays 1.5 times the one before | 14.2% | 3.98 |
| Three into one | One network taught by the vote of three trainings | 21.6% | 4.42 |
| Boss practice | Trained on, with extra fights at a Boss's door | 24.9% | 4.51 |
| Averaging | The same training three times, parameters averaged | 26.5% | 4.64 |
| Continued, three more demonstrations | Free a slot before Blue Seals pay out, use held cards inside open packs, spend the money in the last shop | 29.2% | 4.72 |

Every row played the same 4,096 openings, which no policy was trained on (`python -m training.studies.attribution ladder`). The error of a single win rate is about ±1.4 points.

What raised the Boss pass rate between the second row and the last (`attribution lifts`): more Glass and Steel Cards 48%, vouchers for hand size, hands and discards 23%, better play with the same cards 15%, higher hand levels 9%. Levels still supply about 70% of the points in a hand; the first full-game version had already learned to raise them.

What version 1 cannot do without (`attribution without`: the same games with one thing removed from the shop, no retraining; 28.7% with everything):

| Removed | Win rate | Removed | Win rate |
|---|---:|---|---:|
| Planet cards and Celestial packs | 1.1% | The High Priestess, The Fool | 20.5% |
| Tarot cards and Arcana packs | 1.1% | Justice (Glass Cards) | 20.5% |
| Rerolls | 12.1% | Blue Seals | 22.9% |
| Vouchers | 12.6% | The Chariot (Steel Cards) | 24.4% |
| The Hermit | 15.1% | The Hanged Man; the four suit Tarots | 27.2%; 27.5% |

The Hermit matters more than Glass because it feeds everything else: it brings in 28% of all money in Antes 2 to 7 (`attribution purse`).

## The player

One policy is two networks that share no weights, 1.08 million parameters in all, both plain MLPs that pool over sets of cards. They see only what `observe()` shows.

| | Play network ([models.py](../training/models.py)) | Shop network ([shopnet.py](../training/shopnet.py)) |
|---|---|---|
| Decides | Play, discard or use a held Tarot; then which of the 218 ways to pick 1 to 5 of 8 cards (more ways for bigger hands) | One of 20 slots: buy, open a pack, reroll, use, sell, leave; what to take from a pack; play or skip a blind |
| Sees | Every candidate hand already scored by the rules, the deck, levels, Boss, money, held cards | Shelf and prices, both skip tags, the Boss, levels, money, deck make-up, and what each Tarot or Spectral card would gain |
| Value head | 8 probabilities: will the Boss of Ante 1, 2, … 8 be beaten? | The same |

Which cards a Tarot is used on is not learned directly. The play network's value head looks at the hand after every possible use, and the best one is taken ([tarot.py](../training/tarot.py), [spectral.py](../training/spectral.py)).

## How it is trained

- **Algorithm:** PPO with GAE, λ = 0.9, no discount. Both networks learn from the same games.
- **Reward:** only for beating the Boss of an Ante, 1.5 times more for each Ante, 1 in total. Money, purchases and blinds pay nothing by themselves.
- **Games per update:** 200 full games, 40 games that start with a changed deck ([decks.py](../training/decks.py)), and about 2,000 short ones that start from saved positions: at a Boss's door, or at the first shop of an Ante ([pool.py](../training/pool.py)).
- **Demonstrations:** for moves it never finds by itself, a hand-written rule marks the wanted action during the first updates and then fades out ([dig.py](../training/dig.py), `lesson` and `spending` in [joint.py](../training/joint.py)). Whether the habit stays is decided by winning and losing.
- **Three trainings, one network:** the same start is trained three times with different openings, and the parameters are averaged. A single training of this length shows no gain, because the luck of one run is as large as what it learns. The average keeps what the three have in common.

## One round

About 95 minutes on an RTX 5060 Laptop. `START` is the run to continue from, a folder in `data/training/`.

```bash
python -m training.rounds go START r9 --seeds 201 202 203     # the result is saved as T8-r9-mean
python -m training.rounds tell mean0 r9                       # compare with version mean0 on the same openings
```

| Step | Time | What it does |
|---|---:|---|
| Calibrate | 10 min | Shifts the value heads to the true win rates and saves `START-fit`. An averaged network plays better than its value head believes. Without this step the error is credited to whatever happens just before a blind, mostly "leave the shop" |
| Train three times | 3 × 24 min | The options are in `RECIPE` in [rounds.py](../training/rounds.py); `--more "…"` adds others. `python -m training.joint --help` explains them all |
| Average | | Writes `T8-r9-mean` |
| Exam | 14 min | 8,192 whole games. Every move is saved, so any question about them can be answered later without playing again |

- **Version 1 came from one such round:** start `T8-T8121-mean-main`, seeds 181 to 183, `--more "--last 12 --teach 12 --topic room"` for the demonstrations. A second round from version 1 with the same settings gave 28.3%, no further gain.
- **After a crash, run the same command again.** Finished steps are skipped and a training continues from its last save.
- **Use new `--seeds` every time.** Each value has its own openings.
- **Copy `training/` before queueing long jobs,** and run the copy with `PYTHONPATH=<copy> BALATRO_ROOT=<worktree>`. Then the code can be edited meanwhile.
- **Do not run tests or anything else that needs memory at the same time.** On a 12 GB machine the training is pushed to disk and becomes three times slower.

## Measuring

- Openings are split into ranges that never overlap ([splits.py](../training/splits.py)). `TEST` is still sealed.
- `rounds exam` always uses the first 8,192 openings of `CONFIRM11`, so versions can be compared game by game. `--fresh` uses the other half; use it once, to confirm the final version.
- Keep a round's result if it is not worse than before. Say "it improved" only when the difference on fresh openings is larger than its 95% error.
- "Not significant" does not mean "no difference". Also compare how it plays: levels reached, cards bought, how the deck changes.

## Where things are

| | |
|---|---|
| `training/` | The player, training, averaging, exams: [encoding](../training/encoding.py) turns observations into features, [crew](../training/crew.py) plays many games at once, [joint](../training/joint.py) is the training loop, [ppo](../training/ppo.py) the update, [rounds](../training/rounds.py) one round |
| `training/studies/` | One file per question, no training: what a card is worth, why games are lost, what wins them ([attribution](../training/studies/attribution.py)), whether it discards well ([odds](../training/studies/odds.py)) |
| `training/reporting/` | Builds the HTML reports from saved results; the list is in [reports.py](../training/reporting/reports.py) |
| `tests/training/` | Tests. They run without a GPU, about 20 minutes one file after another |
| `data/training/` | Not committed: runs, exams, saved games. Reports are in `data/training/reports/`, starting with `00-目录.html` |
| `training-plan/` | Not committed: the first design notes. A few comments cite them by number, for example `training-plan 04b` |

Version 1 is `data/training/T8-r1-mean-new/policy_66.pt`, one file of 4 MB with both networks and the settings they were trained with. `training.schools.pair("T8-r1-mean-new")` loads them.

To watch it play: `python -m training.studies.watch` writes a web page with six recorded games; `python -m training.studies.live` plays in the real game, which opens windows on the desktop.

## Known weaknesses

- Half of all games end before Ante 6. Antes 3 to 5 cost 36% of the openings, Antes 6 to 8 only 20%, and the last round improved only the later ones.
- Money after Ante 2 decides much of the rest: the poorest fifth of the games goes on to win 18%, the richest fifth 51%. Part of this is luck, since most of the gap comes from finding The Hermit early. The money itself matters as well: the same openings with $10 more at the start win 48.7% instead of 28.7%. It does not overspend, though: every rule that made it save in Antes 1 and 2 lost 5 to 28 points.
- In 4 of 10 lost Boss fights the hand type it has levelled never comes together. A Flush fails in 20% of the fights, a Straight in 6%, because the deck is not turned into one suit far enough.
- It settles on Straights or a Flush early and rarely changes to another plan.
- It does not reshape the deck step by step: it uses a good deck but seldom builds one.
- It has seen too few games with the very strongest cards to copy them many times.
- The Flint, Violet Vessel, The Water and The Wall cause 40% of the lost Boss fights.
- It never buys Observatory, because planet cards are always used at once.
