# Jokerless reinforcement learning: phase 1 plan (simulator and verification)

**End goal**: maximise the win rate at Ante 8 in Balatro's Jokerless challenge.

**This phase does one thing**: write a fast Jokerless simulator and prove that it matches the original game. Training belongs to the next phase.

Rules in this document have one of three statuses:

- **Verified**: supported by public sources or real game records. Sources are in Appendix B.
- **Player-tested**: tried in the real game. M1 must still add the source location, because the simulator has to match step by step.
- **To verify**: an expectation written from knowledge of the original code. It must be confirmed in the source during M1 before it goes into the simulator.

## 1. Key decisions

| Topic | Decision | Reason |
|---|---|---|
| Where to develop | The Linux VM's own disk | Complete tooling and fast I/O; the D: drive only supplies the game files |
| Ground truth | The unpacked original Lua code, run headless in the VM | The source defines the rules, not guides or memory |
| Simulator language | Rust, exposed to Python through PyO3 | Search and training need many games; pure Python is too slow |
| Order of verification | Logic checks first, then Monte Carlo, then spot checks on the real game | Logic checks point to the exact step and field that is wrong |
| Random numbers | Two interchangeable sources: the original algorithm for verification, a fast one for training | See section 8 |
| Actions | The environment implements all 15 kinds at once; training masks some of them off | Enabling an action later needs no environment change |

## 2. Rules for the coding agent

1. `vendor/` holds the copyrighted original code: read-only, never committed, never uploaded, never pasted into public documents.
2. Values are exported automatically from the original tables, never copied by hand.
3. For any item marked "to verify", find its location in the source and record it in `docs/MECHANICS.md` before writing code.
4. Every rule gets a comparison test before its implementation is merged.
5. When the simulator disagrees with the original, assume the simulator is wrong. Differences that really must stay go into `docs/DIVERGENCES.md` with the reason.
6. Third-party projects are for cross-checking only; do not copy their code. Immolate, for example, is licensed under CC BY-NC-SA.
7. Out of scope for this phase: Jokers, other decks and stakes, endless mode, a user interface, training code.

## 3. Environment

### 3.1 Where things live

- The repository goes in `~/balatro-rl` inside the VM. Do not put it in `/mnt/c`, `/mnt/d` or a shared folder; cross-system I/O is much slower.
- Copy `Balatro.exe` from the D: drive only once. In WSL2 the D: drive is `/mnt/d`; with VMware or VirtualBox use a shared folder or `scp`.
- 12 GB of memory is enough. This phase uses only the CPU.
- Leave the Windows installation of the game as it is; it is used for the final spot checks.
- If training later needs a GPU, WSL2 can use an NVIDIA card directly, while VMware and VirtualBox usually cannot.

### 3.2 Setup

```bash
sudo apt update
sudo apt install -y build-essential pkg-config git curl unzip luajit python3-venv
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

mkdir -p ~/balatro-rl/vendor && cd ~/balatro-rl && git init
printf 'vendor/\ndata/\ntarget/\n.venv/\n' > .gitignore

# Change this to your own path: in Steam, right-click the game, Manage, Browse local files
cp "/mnt/d/SteamLibrary/steamapps/common/Balatro/Balatro.exe" vendor/
sha256sum vendor/Balatro.exe | tee vendor/Balatro.exe.sha256
unzip -q vendor/Balatro.exe -d vendor/balatro_src
cat vendor/balatro_src/version.jkr

python3 -m venv .venv && . .venv/bin/activate
pip install maturin pytest numpy scipy
```

`unzip` warns about extra bytes at the start of the file and returns exit code 1. This is normal.

### 3.3 Version

- The expected version is 1.0.1o-FULL; `version.jkr` is authoritative. Record the version and the exe hash in `docs/VERSION.md`.
- As of 2026-12-10, 1.1 has not been released. The developer says Steam will offer an optional 1.0 branch after the release. Spot checks on the real game must use the same version as the VM.

### 3.4 Layout

```
balatro-rl/
  CLAUDE.md            one sentence only: read docs/PLAN.md first, follow section 2 and docs/WORKFLOW.md
  docs/                PLAN.md  MECHANICS.md  DIVERGENCES.md  VERSION.md
  vendor/              original exe and source, local only
  tables/              value tables exported from the original (JSON)
  oracle/              original-game driver (Lua)
  engine/              simulator (Rust)
  diff/                comparison tools
  py/                  Python interface
  tests/               scoring  replay  montecarlo  leak
  data/                replays and logs, not committed
```

## 4. The three components

### 4.1 Original-game driver (`oracle/`)

Purpose: run the original code headless in the VM and provide the ground truth.

- Load the original code with LuaJIT in the order used by `main.lua`, with `love`'s graphics, sound, file and thread interfaces replaced by empty stubs. LuaJIT is required, because plain Lua implements random numbers differently.
- Use a save with the tutorial completed and everything unlocked.
- Start a run with both a seed and the Jokerless challenge. The UI does not offer this combination. BalatroBot passes the seed straight to the start-run function, so adding a challenge argument should work (to verify).
- After every action, advance the original event queue until it is empty and the state is stable.
- The driver advances time; it never reads the real clock. Someone building a headless Slay the Spire saw different events from the same seed because time stood still.
- Take commands and return states as JSON Lines. The commands are `start`, `step`, `dump`, `set_state` and `call` (call an original function directly).
- Fallback: if the stubs turn out to be unworkable, run the unpacked source directly in LÖVE. BalatroBot's native Linux mode works this way.

**BalatroBot is not used as the ground truth**, for three reasons:

- It depends on Steamodded, which rewrites the scoring and pack-opening code.
- Its start-run interface takes only a deck, a stake and a seed, with no challenge argument.
- It cannot use consumables from the slots while a pack is open.

### 4.2 Simulator (`engine/`)

- The core is one function: `step(state, action, rng)`.
- Random numbers sit behind an interface with two implementations, the original algorithm and a fast one.
- Each kind of random event uses its own stream, named as in the original, so that streams can be matched one by one.

### 4.3 Comparison tools (`diff/`)

- Run the same seed and the same actions on both sides and compare the state at every step.
- Report the first difference: which step, which field, and which random stream advanced one time too many or too few.
- What is compared:
  - Progress: phase, Ante, blind, target score, current score.
  - Resources: money, remaining hands and discards, hand size, reroll cost.
  - Cards: deck (including order), hand, discard pile, and every attribute of every card.
  - Other: poker hand levels and counts, consumables, shop, pack contents, vouchers, tags, how often each Boss has appeared, and the current value of every random stream.

## 5. Milestones

| Stage | Output | Pass criteria |
|---|---|---|
| M0 Environment | Repository skeleton, frozen game files | Version and hash recorded; `cargo test` runs and the 4 tests in Appendix A pass |
| M1 Rule tables | `tables/*.json`, `docs/MECHANICS.md` | Every item in section 7.2 has a source location and a conclusion; the ban list matches section 7.1 and voucher effects match section 7.3 |
| M2 Original-game driver | `oracle/` | Can start Jokerless with a given seed; all 15 actions can be executed; the same seed and actions give an identical state twice |
| M3 Scoring core | Random numbers, hand detection, scoring, Boss effects on scoring | 1 million random hands with zero differences from the original |
| M4 Full game | The whole simulator flow and the comparison tools | 1 million replayed steps with zero differences; every row of the coverage table in section 8.1 is met |
| M5 Probability and real game | Monte Carlo report, real-game logs | Every event in section 8.2 passes; 20 games on the real game with zero differences |
| M6 Training interface | Python package | Information-leak tests pass; throughput is measured; the v1.0 tag is set |

First thing after M6: get a baseline win rate with "search for plays, rules for the shop", then start training.

## 6. Actions (please review)

### 6.1 All 15 kinds

| Phase | Action | Parameters | Conditions and notes |
|---|---|---|---|
| Blind select | `PlayBlind` | none | Play the current blind |
| Blind select | `SkipBlind` | none | Small and Big Blind only. Gives a tag and forfeits this blind's reward and shop. If the tag is a free pack, the pack opens immediately |
| Blind select | `RerollBoss` | none | $10 each time. Once per Ante with Director's Cut, unlimited with Retcon |
| In a round | `Play` | 1 to 5 cards | 218 choices with 8 cards in hand |
| In a round | `Discard` | 1 to 5 cards | Same, and a discard must remain |
| Shop | `BuyCard` | card position | Tarot and Planet cards go to a slot and need a free one; playing cards go straight into the deck |
| Shop | `BuyAndUse` | card position | Buy and use at once without taking a slot. Only for consumables that need no target cards |
| Shop | `BuyVoucher` | voucher position | |
| Shop | `OpenPack` | pack position | Paying enters the pack-opening phase |
| Shop | `Reroll` | none | First one $5, then $1 more each time. Refreshes only the single cards, not packs or vouchers |
| Shop | `LeaveShop` | none | Go to blind select |
| Pack | `PickFromPack` | which card, plus target cards | Mega packs allow 2 picks, others 1 |
| Pack | `SkipPack` | none | Give up the remaining picks |
| Any time | `UseConsumable` | slot, plus target cards | See 6.2 for the limits |
| Any time | `SellConsumable` | slot | Gives money and frees the slot |

End of a game: beating the Ante 8 Boss counts as 1. Failing any blind counts as 0, including running out of both deck and hand before reaching the target.

### 6.2 When consumables can be used (to verify)

| Phase | Use | Sell |
|---|---|---|
| Blind select | Only those that need no target cards | Yes |
| In a round | All | Yes |
| Shop | Only those that need no target cards | Yes |
| Arcana and Spectral packs | All; targets are the hand dealt when the pack opens | Yes |
| Celestial and Standard packs | Only those that need no target cards | Yes |

### 6.3 Target selection

| Targets | Choices with 8 cards | Tarot cards | Spectral cards |
|---|---|---|---|
| None | 1 | Fool, High Priestess, Emperor, Hermit, Temperance | Familiar, Grim, Incantation, Sigil, Ouija, Immolate |
| Exactly 1 | 8 | Lovers (Wild), Chariot (Steel), Justice (Glass), Devil (Gold), Tower (Stone) | Talisman (Gold Seal), Deja Vu (Red Seal), Trance (Blue Seal), Medium (Purple Seal), Aura (random edition), Cryptid (2 copies) |
| 1 to 2 | 36 | Magician (Lucky), Empress (Mult), Hierophant (Bonus), Strength (rank +1), Hanged Man (destroy) | none |
| 1 to 3 | 92 | Star (Diamonds), Moon (Clubs), Sun (Hearts), World (Spades) | none |
| Ordered pair | 56 | Death: first the card to change, then the card to copy | none |
| Not usable | 0 | Wheel of Fortune, which needs a Joker | Ectoplasm, Ankh, Hex, which need a Joker |

- Planet cards never need targets.
- Fool, High Priestess and Emperor need a free consumable slot.
- Temperance can be used, but gives $0.
- Aura can only target a card that has no edition yet (to verify).

### 6.4 Handled by the environment, not actions

| Item | Handling | Does it cost win rate? |
|---|---|---|
| Order of played cards | Automatically arranged for the highest multiplier | No. Across 4,000 random groups with all 120 orders each, the rule was optimal every time |
| Rearranging the hand | Not offered | No. Death's left/right relation is replaced by an ordered target |
| Cashing out | Automatic | No |
| Using consumables on the cash-out screen | Not offered | No. Waiting until the shop is never worse |

The rule for play order: treat each scoring card as turning `m` into `a*m + b` and sort by `b/(a-1)` from high to low, left to right. Cards with `a = 1` go leftmost. Only Lucky cards with Polychrome need expected values for sorting, which is rare.

### 6.5 Legal actions that must stay and are easily removed by mistake

- Adding non-scoring cards to a play swaps more cards for the price of one hand. This is already among the 218 choices.
- Playing fewer than 5 cards against The Psychic, or repeating a hand type against The Eye: legal, scores 0, but still replaces cards (to verify).
- Using a Tarot from a slot on the hand dealt for an Arcana or Spectral pack.
- With full slots, buying a Planet card with `BuyAndUse` to level up directly.
- Cerulean Bell forces one card to be selected, and both plays and discards must include it. With 8 cards that leaves 99 choices each.

### 6.6 Data structures

```rust
type CardSet = u64; // bit mask of hand positions

enum Targets { None, Set(CardSet), Ordered { change: u8, copy_from: u8 } }

enum Action {
    PlayBlind, SkipBlind, RerollBoss,
    Play(CardSet), Discard(CardSet),
    BuyCard(u8), BuyAndUse(u8), BuyVoucher(u8), OpenPack(u8), Reroll, LeaveShop,
    PickFromPack { index: u8, targets: Targets }, SkipPack,
    UseConsumable { slot: u8, targets: Targets }, SellConsumable(u8),
}
```

It is 64 bits wide because The Serpent always draws 3 cards; playing or discarding only 1 at a time can grow the hand to 20 cards in the default setup. A play then has 21,699 choices, so search needs a cap.

Vouchers also add choices: 218 with a hand size of 8, 637 at 10 with every hand-size voucher, and 2,379 at 13 with a Juggle Tag on top.

### 6.7 What the AI can see

- **Visible**: face-up cards in hand, the composition of the remaining deck, the discard pile, poker hand levels and counts, money, remaining hands and discards, the target score, this Ante's three blinds and two skip tags, the shop, vouchers, consumables, and the Bosses that have appeared this run.
- **Hidden**: deck order, what the face-down cards are, unopened packs, random number state.
- **Information-leak test**: change only the hidden parts; the output of `observe()` must be exactly the same.

## 7. Mechanics

### 7.1 Item pools (verified; M1 re-checks against the exported tables)

| Category | What can appear | Notes |
|---|---|---|
| Tarot cards | 21 | Judgement is banned. Wheel of Fortune and Temperance still appear and take up space |
| Planet cards | 9, up to 12 | Planet X, Ceres and Eris require having played their hand first |
| Spectral cards | 15 | Wraith and The Soul are banned; for Black Hole see 7.2 item 1 |
| Tags | 10 kinds in Ante 1, then 16 | Uncommon, Rare, Negative, Foil, Holographic, Polychrome, Buffoon and Top-up are banned |
| Vouchers | 31 | Antimatter is banned. Blank appears but does nothing |
| Packs | Arcana, Celestial, Standard, Spectral | Buffoon packs are banned |
| Regular Bosses | 23 kinds | Antes 1 to 6 open up 8, 18, 20, 21, 22 and 23 of them |
| Showdown Bosses | 2 kinds | Cerulean Bell, and Violet Vessel with a target of 300,000 |

Other settled rules:

- Played and discarded cards are not shuffled back into the deck during the round. If deck and hand are both empty and the score is too low, the game is lost immediately (verified). Deleting the whole deck also loses (player-tested).
- When the hand size drops to 0, the next blind is lost as soon as it starts (verified).
- A round starts with at least 1 hand. The Needle combined with Hieroglyph also gives 1, not 0, and does not lose outright (player-tested).
- A Glass card is checked for breaking once per play; a Red Seal does not add checks (verified).
- After a reroll from a Boss Tag, Director's Cut cannot reroll again in the same Ante (verified).

Running out of cards is a real risk with a thin deck. By default a round has 7 operations (4 hands and 3 discards), so a deck of 30 or fewer can run out early. With every hand and discard voucher there are 11 operations, and 50 or fewer is at risk. The Hook makes it happen sooner.

### 7.2 Details to verify

A player reviewed the expectations for items 3 to 19 and found no problems.

| # | To confirm | Expectation | Impact |
|---|---|---|---|
| 1 | Whether Black Hole can appear | Undecided. The challenge description does not ban it, but the source condition that checks "is The Soul banned" seems to wrap the Black Hole check as well | 0.3% per card, or 0 |
| 2 | How hands are dealt when two Arcana or Spectral packs are opened in one shop | A new set of cards each time (player-tested). Still to confirm how: used cards go to the bottom of the deck and drawing continues, or the deck is reshuffled first | If drawing continues and the deck is large enough, the two hands never overlap and each card is seen at most once per shop |
| 3 | When The Hook discards | Before scoring | Steel cards kept in hand may be discarded first |
| 4 | A Purple Seal card discarded by The Hook | Still creates a Tarot card | Value of Purple Seals |
| 5 | When The Arm lowers the level | Before scoring | The current hand scores less |
| 6 | Debuffed cards | Still count for hand detection; a debuffed Wild card has only its base suit | Whether a flush counts |
| 7 | What The Pillar counts as "played" | Non-scoring cards that were played also count | Which cards to use on the Small and Big Blind |
| 8 | Scope of the Red Seal | Also applies to Steel and Gold cards held in hand; Lucky cards roll again on each trigger | Value of seals |
| 9 | Which money interest is based on | Gold card money arrives first, then interest is computed | Saving strategy |
| 10 | The Ox's "most played hand" | When it is fixed and how ties are broken must be read from the source | Whether money is wiped out |
| 11 | Whether The Tooth can push money below zero | Yes | Money needs a signed integer |
| 12 | How the Boss is drawn | From those that have appeared least this run; a rerolled Boss counts as having appeared | One reroll in Ante 8 always gives the other showdown Boss |
| 13 | After Hieroglyph and Petroglyph lower the Ante | How the target, Boss and number of shops change must be read from the source | The length of a run is not fixed |
| 14 | Cards already in the shop or slots | Do not appear in packs | Keeping an unwanted card raises the odds of opening the wanted one |
| 15 | Which hand Telescope picks on a tie | Read the source | Early choice of direction |
| 16 | When tags take effect | Free packs open at once; Coupon, D6 and Voucher Tags in the next shop; Investment after beating the Boss | Value of skipping blinds |
| 17 | Voucher unlocks | Locked tier-2 vouchers do not appear | Real-game spot checks must use the same unlock state |
| 18 | Starting parameters | 52 standard cards, 4 hands, 3 discards, 8 cards in hand, $4, 2 slots, White Stake | The starting point of everything |
| 19 | Places that iterate with `pairs` | Find every one that affects results and hard-code the order | Iteration order may differ between environments |
| 20 | When a fully deleted deck loses | At the start of the next blind, not at the moment of deletion | With a shop in between, a Standard pack can refill the deck |
| 21 | When vouchers take effect | Immediately on purchase, including in the current shop | Buying Paint Brush before opening an Arcana pack deals one more card |
| 22 | How many cards are added when buying Overstock | All empty positions are filled at once | Buying single cards first and then Overstock shows more cards |
| 23 | Where a newly bought playing card goes in the deck | Read together with item 2 | Whether an Arcana pack opened later in the same shop can draw it |

### 7.3 Parameters changed by vouchers

All 31 vouchers are listed here. The values are verified; for timing see 7.2 item 21.

**Affecting rounds and cash-out:**

| Parameter (base value) | Voucher | Change |
|---|---|---|
| Hands per round (4) | Grabber, Nacho Tong | +1 each |
| Discards per round (3) | Wasteful, Recyclomancy | +1 each |
| Hand size (8) | Paint Brush, Palette | +1 each. Also deals more cards for Arcana and Spectral packs |
| Consumable slots (2) | Crystal Ball | +1 |
| Scoring | Observatory | X1.5 Mult for each Planet card in the slots that matches the hand |
| Ante, hands | Hieroglyph | -1 Ante, -1 hand per round |
| Ante, discards | Petroglyph | -1 Ante, -1 discard per round |
| Interest cap ($5) | Seed Money, Money Tree | Becomes $10, $20 |

**Affecting the shop and blind select:**

| Parameter (base value) | Voucher | Change |
|---|---|---|
| Single-card positions (2) | Overstock, Overstock Plus | +1 each |
| Prices | Clearance Sale, Liquidation | 25% off, 50% off |
| First reroll price ($5) | Reroll Surplus, Reroll Glut | -$2 each |
| Tarot weight (4) | Tarot Merchant, Tarot Tycoon | Becomes 9.6, 32 |
| Planet weight (4) | Planet Merchant, Planet Tycoon | Becomes 9.6, 32 |
| Playing card weight (0) | Magic Trick | Becomes 4 |
| Playing cards in the shop | Illusion | May have an enhancement and an edition. The description also mentions seals; whether they really appear is to be verified |
| Foil, Holographic and Polychrome odds | Hone, Glow Up | X2, X4 |
| Celestial pack contents | Telescope | Always contains the Planet card for the most played hand |
| Arcana pack contents | Omen Globe | Each card has a 20% chance of being a Spectral card |
| Boss reroll | Director's Cut, Retcon | Once per Ante, unlimited; $10 each |
| None | Blank | No effect |

## 8. Verification

### 8.1 Logic checks: same seed, equal at every step

In the original game the seed fully determines every random result, so equality can be required at every step without statistics. This approach has already been tried out: computing from the seed alone reproduced the Joker-independent random results of 4 real game records, including 17 consecutive draws, a shop and a Mega Arcana pack (Appendix A).

| Layer | What it does | Pass criteria |
|---|---|---|
| L0 Value tables | Compare the tables loaded by the simulator with those exported from the original, item by item | Identical |
| L1 Random numbers | Compare the implementation in Appendix A with LuaJIT | 1 million calls with zero differences (the prototype already passes) |
| L2 Single rules | Build random situations and compute each on both sides: hand type, scoring, shop and pack generation, every consumable, every Boss and tag | 1 million scored hands with zero differences; 10,000 of every other kind with zero differences |
| L3 Full replays | Same seed, same actions, compared step by step | 1 million steps with zero differences |

**Reaching the late game.** Random actions usually lose very early, so L3 runs like this:

1. Multiply the target score by a small factor so that random play can also finish all eight Antes.
2. Pick the kind of action first, then its parameters. Otherwise the 436 plays and discards drown out everything else.
3. Start some games from randomly modified mid-game states.

**Minimum counts for the coverage table:**

| Subject | Minimum |
|---|---|
| Each consumable, in each phase where it can be used | 100 |
| Each Boss | 1,000 hands |
| Each voucher, bought and followed by a full Ante | 100 |
| Each combination of a round-affecting voucher with The Needle, The Water or The Manacle | 100 |
| Deck sizes from 0 to 50 | 100 rounds for each size |
| Each tag | 100 |
| The 180 combinations of enhancement, edition and seal | 100 scorings each |

**Edge cases that must be constructed on purpose.** Random games rarely reach them. Run 100 seeds for each:

- Entering a blind with 0 cards in the deck, and with fewer cards than the hand size.
- Opening an Arcana pack with 0 cards in the deck. The original skip button may require cards in hand, which would get stuck (to verify).
- Drawing the whole deck within one round, once with enough score and once without.
- The Needle with Hieroglyph: 1 hand.
- The Water with Petroglyph: discards do not go negative.
- The Manacle with Paint Brush, and a very small hand size after several Ouijas.
- Buying a voucher first, then opening packs, rerolling or buying single cards in the same shop.
- Triggering Blue and Purple Seals with full slots.
- Entering the shop after The Tooth pushed money below zero.
- Drawing the deck empty against The Serpent.

One invariant is checked as well: in any unfinished state, `legal_actions()` is not empty.

**What zero differences can prove.** n consecutive steps with zero differences only show, with 95% confidence, that the difference rate is below 3/n. One million steps correspond to 3 in a million.

### 8.2 Monte Carlo: probabilities unchanged with fast random numbers

Logic checks use the original random numbers, while training uses fast ones. Monte Carlo has to prove that this swap does not change any probability.

The premise of the swap has already been checked with 10 million random seeds on 6 original random streams, 200 million draws each:

- The distribution is uniform, with nothing unusual in the chi-square test.
- Glass cards break 25.005% of the time after a break and 24.993% after no break. No correlation between successive draws was found.
- Both Lucky card rewards trigger together 1.3341% of the time; the theoretical value for independent events is 1.3333%.

**Criteria**:

- Draw each event 20 million times.
- The whole 99.9% confidence interval must lie within ±2% of the theoretical value (relative error). For events with a probability below 1% the limit is ±5%.
- "No significant difference" is not enough; it may only mean that the sample is too small.

| Event | Theoretical value |
|---|---|
| A single shop card is a Tarot, a Planet | 50% each * |
| Share of Tarot cards after Tarot Merchant, Tarot Tycoon | 70.59%, 88.89% * |
| A pack is Arcana, Celestial, Standard | 31.75% each |
| A pack is Spectral | 4.74% |
| A single card in a Celestial or Spectral pack is Black Hole | 0.3% or 0, see 7.2 item 1 * |
| Normal, Jumbo, Mega among the first three kinds of pack | 61.54%, 30.77%, 7.69% |
| Normal, Jumbo, Mega among Spectral packs | 61.86%, 30.93%, 7.22% |
| A single Standard pack card is enhanced | 40%, split evenly over 8 kinds |
| A single Standard pack card is Foil, Holographic, Polychrome | 4%, 2.8%, 1.2% |
| A single Standard pack card has a seal | 20%, split evenly over 4 kinds |
| A Glass card breaks | 25% |
| A Lucky card gives +20 Mult, gives $20 | 20%, 6.67% |
| The Wheel turns a card face down | 14.29% |
| Aura gives Foil, Holographic, Polychrome | 50%, 35%, 15% * |
| Sigil's suit, Ouija's rank | 25% each, 7.69% each |
| Tags in Ante 1, tags afterwards | 10% each, 6.25% each |
| The first voucher | 6.25% for each of the 16 tier-1 vouchers |
| The first Boss in Ante 1 | 12.5% for each of 8 |
| The Ante 8 Boss | 50% for each of 2 * |

Theoretical values marked * depend on items to verify and are fixed once M1 has confirmed them.

Two kinds of combined behaviour are checked too:

- **Conditional probabilities**: no duplicates within a pack, owned cards do not appear again, Bosses do not repeat, tier-2 vouchers require their tier-1 voucher.
- **Whole-game statistics**: play 1 million games with the same fixed policy on each source of random numbers and compare the Ante reached, money and the number of Spectral packs seen.

### 8.3 Real-game spot checks: confirm the ground truth itself was not broken

The original-game driver replaces all graphics and timing, which could introduce errors, so it must be compared with the real game once.

- Use Lovely to inject a small mod into the Windows game, without installing Steamodded.
- The mod does only three things: start Jokerless with a given seed and target score factor, execute actions from a file, and write a state log at every step.
- The simulator generates the actions; nobody has to play by hand.
- 20 games in total, at least 5 of them finishing all eight Antes, compared step by step. Zero differences is a pass.

## 9. Interfaces reserved for training

| Interface | Purpose |
|---|---|
| `reset(seed, start_state, score_scale)` | `start_state` can set the deck, vouchers, money, poker hand levels and consumables. `score_scale` is for curriculum learning: always play all eight Antes while the target rises gradually from 0.2x to 1x |
| `legal_actions()`, `step(action)`, `observe()` | The basic loop |
| `clone()`, `resample_hidden()` | Play search has to copy the state and reshuffle the unseen cards, otherwise it peeks at the deck order |
| `set_boss(key)` | Draw Bosses uniformly during training so that the rare ones get practice |

The environment returns only 1 for a win and 0 for a loss, plus a record of events for each step. Shaping rewards belong in the training code, not in the environment.

## 10. Decisions for you

| Question | Default | Impact |
|---|---|---|
| Is the VM WSL2, or VMware or VirtualBox | Written for WSL2 | Only affects copying files and later GPU use |
| May the AI use sorting to infer face-down cards? A human can switch between sorting by rank and by suit to guess them | Not in the first version | Concerns The House, The Wheel, The Fish and The Mark; the win rate will be slightly lower |
| Treat all vouchers as unlocked | Yes | If the save has not unlocked everything, real-game probabilities differ |
| Write the simulator in Rust | Yes | C++ with pybind11 would also work; nothing else changes |

## Appendix A: random number reference implementation (tests pass)

Goes into `engine/src/rng.rs`. Verification so far:

- Compared with LuaJIT 2.1 on 60,001 seeds and about 1.2 million calls (including 120,000 shuffles), with zero differences.
- All 4 tests below pass. The first 3 use data from real games.

```rust
use std::{collections::HashMap, f64::consts::PI};

/// String → [0,1). Lua's `x % 1` equals x - floor(x).
pub fn pseudohash(s: &str) -> f64 {
    let mut num = 1.0f64;
    for (i, &b) in s.as_bytes().iter().enumerate().rev() {
        let x = (1.1239285023 / num) * b as f64 * PI + PI * (i + 1) as f64;
        num = x - x.floor();
    }
    num
}

/// LuaJIT 2.1's math.random (Tausworthe, period 2^223)
pub struct LuaRandom([u64; 4]);
impl LuaRandom {
    pub fn new(mut d: f64) -> Self {
        let (mut r, mut u) = (0x1109_0601u32, [0u64; 4]);
        for x in &mut u {
            let m = 1u64 << (r & 255);
            r >>= 8;
            d = d * PI + std::f64::consts::E;
            *x = d.to_bits();
            if *x < m { *x += m; }
        }
        let mut g = LuaRandom(u);
        for _ in 0..10 { g.step(); }
        g
    }
    fn step(&mut self) -> u64 {
        const P: [(u32, u32, u32, u32); 4] =
            [(63, 31, 18, 45), (58, 19, 28, 30), (55, 24, 7, 48), (47, 21, 8, 39)];
        let mut r = 0;
        for (z, (k, q, s, t)) in self.0.iter_mut().zip(P) {
            *z = (((*z << q) ^ *z) >> t) ^ ((*z & (u64::MAX << (64 - k))) << s);
            r ^= *z;
        }
        r
    }
    /// math.random(), range [0,1)
    pub fn f64(&mut self) -> f64 {
        f64::from_bits((self.step() & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000) - 1.0
    }
    /// math.random(n), range 1..=n
    pub fn int(&mut self, n: usize) -> usize { (self.f64() * n as f64).floor() as usize + 1 }
}

/// All random streams of one game: one per key
pub struct Streams { seed: String, hashed: f64, state: HashMap<String, f64> }
impl Streams {
    pub fn new(seed: &str) -> Self {
        Self { seed: seed.into(), hashed: pseudohash(seed), state: HashMap::new() }
    }
    /// The original pseudoseed(key); each call advances the stream by one step
    pub fn seed(&mut self, key: &str) -> f64 {
        let seed = &self.seed;
        let st = self.state.entry(key.into()).or_insert_with(|| pseudohash(&format!("{key}{seed}")));
        let x = 2.134453429141 + *st * 1.72431234;
        *st = format!("{:.13}", x - x.floor()).parse::<f64>().unwrap().abs();
        (*st + self.hashed) / 2.0
    }
    pub fn roll(&mut self, key: &str) -> f64 { LuaRandom::new(self.seed(key)).f64() }
    pub fn pick(&mut self, key: &str, n: usize) -> usize { LuaRandom::new(self.seed(key)).int(n) }
    /// The original pseudoshuffle: sort by creation order first, then shuffle
    pub fn shuffle<T>(&mut self, v: &mut [T], key: &str) {
        let mut g = LuaRandom::new(self.seed(key));
        for i in (1..v.len()).rev() { let j = g.int(i + 1) - 1; v.swap(i, j); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real game BBBBBBB (Red Deck): the opening 8 cards, 5 drawn after playing 5, 4 drawn after discarding 4
    #[test]
    fn draws_match_real_run() {
        let mut deck: Vec<String> = "CDHS".chars()
            .flat_map(|s| "23456789AJKQT".chars().map(move |r| format!("{s}{r}")))
            .collect();
        Streams::new("BBBBBBB").shuffle(&mut deck, "nr1");
        deck.reverse(); // draw from the end of the pile
        let sorted = |v: &[String]| { let mut v = v.to_vec(); v.sort(); v.join(" ") };
        assert_eq!(sorted(&deck[0..8]), "C6 CA CQ D6 D7 DJ H3 S5");
        assert_eq!(sorted(&deck[8..13]), "C8 D8 H2 SJ ST");
        assert_eq!(sorted(&deck[13..17]), "C9 S3 S7 SK");
    }

    /// Real game VEBROR8: Mega Arcana pack = Wheel of Fortune, Sun, Star, Hanged Man, Chariot (Tarot numbers 1 to 22)
    #[test]
    fn arcana_pack_matches_real_run() {
        let mut s = Streams::new("VEBROR8");
        let got: Vec<_> = (0..5).map(|_| s.pick("Tarotar11", 22)).collect();
        assert_eq!(got, [11, 20, 18, 13, 8]);
    }

    /// Real game 7IDNRIV: the 3rd card of a Mega Celestial pack is Black Hole (roll above 0.997)
    #[test]
    fn black_hole_matches_real_run() {
        let mut s = Streams::new("7IDNRIV");
        let hit: Vec<_> = (0..5).map(|_| s.roll("soul_Planet1") > 0.997).collect();
        assert_eq!(hit, [false, false, true, false, false]);
    }

    /// A seed whose hash degenerates to NaN always gives the same result
    #[test]
    fn nan_seed_is_constant() {
        let mut s = Streams::new("XEQH7CP9");
        assert!((0..52).all(|_| s.pick("erratic", 52) == 52));
    }
}
```

**Do not replace the `format!("{:.13}")` step.** `round(x * 1e13) / 1e13` looks equivalent, but in practice it differs about once every 2,600 calls, enough to go off course within a single game.

Random streams already matched against real games (the 1 at the end of a name is the Ante):

| Stream | Used for | Matching record |
|---|---|---|
| `nr1` | Shuffle at the start of each round | 17 draws in BBBBBBB |
| `cdt1` | Category of a single shop card | BBBBBBB: one Planet card, one Joker |
| `Planetsho1` | Planet cards in the shop | BBBBBBB: Neptune |
| `Voucher1` | Voucher | BBBBBBB: Hieroglyph |
| `shop_pack1` | Packs in the shop | BBBBBBB: Standard pack; QKNXF682: Arcana pack |
| `Tarotar11` | Cards in an Arcana pack | The 5 cards in VEBROR8; the 1st card in QKNXF682 |
| `soul_Planet1` | Black Hole in a Celestial pack | The 3rd card in 7IDNRIV |

M1 exports the names of the remaining streams from the source.

## Appendix B: sources

- Random number mechanism, based on the 1.0.1o-FULL source: [Balatro Pseudorandom](https://rennsax.com/posts/balatro-pseudorandom/)
- Real game records: the BBBBBBB log in the test directory of [BalatroBench](https://github.com/coder/balatrobench); `test_pack.py` and `fixtures.json` in [BalatroBot](https://github.com/coder/balatrobot). Both ran the real game with Steamodded and the Red Deck, not Jokerless
- Jokerless ban list: [Dot Esports challenge list](https://dotesports.com/indies/news/balatro-deck-list-how-to-unlock), [1.0.1 patch notes](https://press-start.com.au/news/2024/04/08/the-latest-balatro-update-has-some-massive-changes-that-should-make-winning-easier/)
- Weights and probabilities: [RNG Mechanics Guide](https://gameplay.tips/guides/balatro-rng-mechanics-guide.html), [Immolate](https://github.com/SpectralPack/Immolate)
- Losing when the cards run out or the hand size is 0: [running out of cards](https://steamcommunity.com/app/2379780/discussions/0/4346606879508199022), [hand size 0](https://steamcommunity.com/app/2379780/discussions/0/4364626769118438446/)
- Voucher effects: [BalatroBot API documentation](https://coder.github.io/balatrobot/api)
- Boss effects and minimum Antes: [Every Boss Blind](https://gameranx.com/features/id/495212/article/balatro-every-boss-blind-explained/)
- Fragments of the original code (Black Hole condition, Boss draw, Glass breaking), quoted from patch files: [Steamodded](https://github.com/Steamodded/smods)
- Inferring face-down cards from sorting: [Epic Games beginner's guide](https://store.epicgames.com/news/the-basics-of-balatro-guide-essential-tips-and-strategies-for-your-first-runs?lang=en-US)
- The timing trap in headless versions: [Debug the Spire](https://dev.to/doronsinger/part-5-debug-the-spire-1pjl)
- Release status of 1.1: [Balatro HQ](https://balatrohq.com/news/patches/)
- Advice on WSL file locations: [Microsoft Learn](https://learn.microsoft.com/en-us/windows/wsl/setup/environment)
