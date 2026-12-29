# Training

How the Jokerless player is built, trained and measured, and where everything is. What was tried, what failed and why is in [TRAINING_LOG.md](TRAINING_LOG.md) (in Chinese), one entry per bottleneck.

## Result of version 1

<!--result-->

| Stage | What was new | Win rate at Ante 8 | Antes beaten per game |
|---|---|---:|---:|
| Ante 1, then Ante 2 | PPO for hands; the shop learned as well; Tarots | never got there | 2.33 |
| All 8 Antes | A reward for every Ante beaten | 0.3% | 3.14 |
| Deck building | Games that start with a gift deck, demonstrations for Blue Seals and Death, Standard and Spectral packs | 5.1% | 3.62 |
| More actions | Vouchers, skipping blinds, selling planets | 13.0% | 4.00 |
| Steeper rewards | Each Ante pays 1.5 times the one before | 15.2% | |
| Three trainings averaged | One network taught by the vote of three, trained three times, parameters averaged | 27.0% | 4.64 |

The numbers come from openings no policy had been trained or tuned on. Rows from different stages used different openings.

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

About 75 minutes on an RTX 5060 Laptop. `START` is the run to continue from, a folder in `data/training/`.

```bash
python -m training.rounds go START r9 --seeds 201 202 203     # the result is saved as T8-r9-mean
python -m training.rounds tell mean0 r9                       # compare with version mean0 on the same openings
```

| Step | Time | What it does |
|---|---:|---|
| Calibrate | 5 min | Shifts the value heads to the true win rates and saves `START-fit`. An averaged network plays better than its value head believes. Without this step the error is credited to whatever happens just before a blind, mostly "leave the shop" |
| Train three times | 3 × 16 min | The options are in `RECIPE` in [rounds.py](../training/rounds.py); `--more "…"` adds others. `python -m training.joint --help` explains them all |
| Average | | Writes `T8-r9-mean` |
| Exam | 11 min | 8,192 whole games. Every move is saved, so any question about them can be answered later without playing again |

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
| `training/studies/` | One file per question, no training: what a card is worth, why games are lost, what wins them ([attribution](../training/studies/attribution.py)) |
| `training/reporting/` | Builds the HTML reports from saved results; the list is in [reports.py](../training/reporting/reports.py) |
| `tests/training/` | Tests. They run without a GPU, about 15 minutes with 5 files at a time |
| `data/training/` | Not committed: runs, exams, saved games. Reports are in `data/training/reports/`, starting with `00-目录.html` |

<!--model-->

To watch it play: `python -m training.studies.watch` writes a web page with six recorded games; `python -m training.studies.live` plays in the real game, which opens windows on the desktop.

## Known weaknesses

- It settles on Straights or a Flush early and rarely changes to another plan.
- It does not reshape the deck step by step: it uses a good deck but seldom builds one.
- It has seen too few games with the very strongest cards to copy them many times.
- The Flint, Violet Vessel, The Water and The Wall end the most games.
