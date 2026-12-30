# Mechanics

Based on the 1.0.1o-FULL source. Locations are written as `file:line`, relative to `vendor/balatro_src/`. Only locations and conclusions are given; no original code is quoted.

File abbreviations: `SE` = functions/state_events.lua, `CE` = functions/common_events.lua, `MF` = functions/misc_functions.lua, `BC` = functions/button_callbacks.lua, `UI` = functions/UI_definitions.lua.

Statuses: **Confirmed** (matches the expectation in PLAN), **Corrected** (differs from the expectation, or was undecided; the source is authoritative), **Extended** (the expectation is right, but the source has further details that affect results).

The conclusions come from reading the source. Compared with the original hand by hand: the whole "Scoring" section, and the parts of items 3, 5, 6, 8, 10 and 11 that concern scoring a play (1 million hands with zero differences, `tests/test_scoring.py`). Item 19 was measured separately. The rest was compared in the M4 full-game replays.

## Details to verify (PLAN section 7.2)

| # | To confirm | Status | Source location | Conclusion |
|---|---|---|---|---|
| 1 | Whether Black Hole can appear | Corrected | CE:2088, CE:2022 | **No, the probability is 0.** The Black Hole check sits entirely inside the condition "The Soul is not banned", and the challenge bans The Soul. Black Hole is also always unavailable in ordinary draws. The `soul_*` random streams therefore never advance |
| 2 | How hands are dealt when two packs are opened in one shop | Confirmed | BC:2592, cardarea.lua:34, cardarea.lua:77 | When a pack closes, the hand goes to the bottom of the deck one card at a time from left to right, without a reshuffle, and the next pack continues drawing. Shuffles happen only at the start of the run, at cash-out (BC:2918) and at the start of a round (SE:344). The order of the hand therefore affects what is drawn later |
| 3 | When The Hook discards | Confirmed | SE:488, blind.lua:466 | Before scoring. The played cards are moved away first, then up to 2 random cards are discarded from the rest of the hand |
| 4 | A Purple Seal card discarded by The Hook | Confirmed | blind.lua:482, SE:400, card.lua:2254 | Still creates a Tarot card, provided there is a free slot and the card is not debuffed |
| 5 | When The Arm lowers the level | Confirmed | SE:614, SE:640, blind.lua:550 | One level before scoring; the current hand already uses the lowered values. The minimum is level 1 |
| 6 | Debuffed cards | Extended | MF:522, card.lua:4064, blind.lua:626 | Still count for hand detection; a debuffed Wild card has only its base suit. In addition, every suit-debuffing Boss debuffs Wild cards, while Stone cards are not debuffed by suit Bosses or The Plant |
| 7 | What The Pillar counts as "played" | Extended | SE:481, SE:266, blind.lua:634 | Non-scoring cards that were played count too. The mark is cleared after beating the Boss. Debuffs are decided when the blind starts, so a card first played this round is not debuffed on the spot. Copies (Death, Cryptid) copy the mark as well |
| 8 | Scope of the Red Seal | Confirmed | SE:669, SE:813, SE:192, card.lua:984, card.lua:1068 | Scoring cards, Steel cards in hand and Gold cards at the end of the round all repeat once. Lucky cards roll again on each trigger. Glass cards are checked only once (SE:961) |
| 9 | Which money interest is based on | Confirmed | SE:222, SE:1191 | Gold card money arrives first. The blind reward and money for remaining hands do not count towards the interest base |
| 10 | The Ox's "most played hand" | Corrected | SE:129, blind.lua:560 | Updated only **when a Boss is beaten** and constant for the whole Ante; High Card until the first update. On a tie it takes the **last** one in iteration order (the variable used for comparison is never updated in the original, so hand rank plays no role); for the iteration order see item 19. When triggered, money is set to 0 before scoring, even if it was negative; money earned while scoring that hand arrives afterwards |
| 11 | Whether The Tooth can push money below zero | Confirmed | blind.lua:497 | Yes. $1 per card played, including non-scoring cards |
| 12 | How the Boss is drawn | Confirmed | CE:2338 | Keep only the available Bosses that have appeared least, sort by name and draw uniformly. A rerolled Boss counts as having appeared. The first reroll in Ante 8 always gives the other showdown Boss; after another reroll with Retcon both counts are equal and it is 50% each again |
| 13 | After Hieroglyph and Petroglyph lower the Ante | Corrected | card.lua:1957, CE:191, blind.lua:107, SE:111 | The Ante drops by 1 at once, and blinds started afterwards use the new Ante for the target (base 100 at Ante 0 and below). The Boss and the two tags already drawn stay. The run therefore gets one more round of three blinds. **If it is bought only at Ante 8 (including the shop right after beating the Ante 7 Boss), the showdown Boss already drawn stays with Ante 7. Beating it does not win, and Ante 8 needs another showdown Boss** |
| 14 | Cards already in the shop or slots | Confirmed | card.lua:350, card.lua:4742, CE:1987 | As long as a card of the same name exists it does not appear again. This covers the shop, the slots, cards already generated in the same pack, and the card that is being used and has not disappeared yet. The Fool and Blue Seals name a specific card and are not restricted |
| 15 | Which hand Telescope picks on a tie | Confirmed | card.lua:1737, globals.lua:487 | The higher-ranking hand, unlike The Ox. If no hand has been played yet, it draws the normal way |
| 16 | When tags take effect | Extended | BC:2773, game.lua:3094, game.lua:3162, game.lua:3215, tag.lua:117 | As expected. In addition: Coupon makes only the initial single cards and packs free, not vouchers or rerolled cards; only one Coupon and one D6 take effect per shop, and extras wait for the next shop; D6 starts rerolls at $0, still adding $1 each time; Investment gives $25 at cash-out after beating the Boss and does not count towards the interest base |
| 17 | Voucher unlocks | Confirmed | CE:1988 | Locked vouchers do not appear, and tier-2 vouchers also require buying tier 1 first. The original-game driver treats everything as unlocked |
| 18 | Starting parameters | Confirmed | MF:1868, `tables/challenge.json` | As expected; there are 0 Joker slots |
| 19 | Places that iterate with `pairs` | Corrected | SE:131, UI:1511 | Only two affect results: ties for The Ox, and the order of candidate hands for the Orbital Tag. Both iterate over the poker hand table. Details below |
| 20 | When a fully deleted deck loses | Confirmed | game.lua:3056, SE:92 | When the next blind cannot draw any card. A shop in between can still add cards |
| 21 | When vouchers take effect | Confirmed | card.lua:1880 | Immediately on purchase. Discounts change the prices of cards already in the shop and the sell value of cards in the slots at once; reroll vouchers change the current reroll price; Hone affects only cards generated later |
| 22 | How many cards are added when buying Overstock | Confirmed | CE:1097 | All empty positions are filled at once |
| 23 | Where a newly bought playing card goes in the deck | Confirmed | BC:2427, BC:2224, cardarea.lua:34 | The bottom of the deck. Cards taken from a Standard pack too |

## Details of the full flow that are easy to get wrong

| Topic | Source location | Conclusion |
|---|---|---|
| Losing to the Ante 8 Boss | SE:113 | The original sets "won" to true first and only then decides that the game is lost. So check for a loss before looking at the won flag |
| Hand order | CE:419, card.lua:950 | Re-sorted after every draw from the deck: rank from high to low, then Spades, Hearts, Clubs, Diamonds, then the suit the card was created with, and finally older cards first. Stone cards go last. When comparing age, the original also mixes in a global number; if two cards differ by more than about 160,000 it would outweigh the original suit, but a full game uses only about 10,000, so it never happens. Without a draw there is no re-sort; cards added by Spectral cards go to the far right |
| Moving cards | cardarea.lua:33, cardarea.lua:77 | Cards entering the deck go to the bottom; draws come from the top. The discard pile returns to the bottom of the deck one card at a time, starting with the last |
| Enhancing clears "played this Ante" | card.lua:277 | After a Tarot card enhances a card, The Pillar no longer debuffs it. Changing suit, rank, seal or edition has no such effect |
| Death and Cerulean Bell | CE:2161 | The changed card also copies "forced selection", so both cards must be played; the changed card keeps any mark it already had |
| Consumables that are "present" | card.lua:350, card.lua:4741 | Marked present on creation. On disappearing, the mark is removed unless the slots hold another of the same name; the shop and packs are not checked. So after using a duplicate from the slots, the copy in the shop counts as absent |
| Running out of Planet cards | CE:2042 | When all 9 to 12 kinds are present, Pluto is given, still advancing the random stream once |
| Buying any voucher | card.lua:1850 | This Ante's fixed voucher is cancelled, even if the one bought was the extra from a Voucher Tag |
| Forced selection and consumables | cardarea.lua:201 | Consumables that need no targets are not affected by Cerulean Bell |
| Hand emptied by a consumable | game.lua:2546, game.lua:3057 | If the deck has cards, draw again; if the deck is empty too, the game is lost at once |
| Fool | card.lua:1373, MF:1219 | Copies the last Tarot or Planet card used before the Fool. Afterwards "last used" becomes the Fool, so it cannot be used twice in a row |

## Automatic play order

The rule from PLAN section 6.4: each scoring card turns the multiplier m into a·m + b; sort by b/(a−1) from high to low, left to right, with a = 1 leftmost. It is implemented as `play_order` in `engine/src/score.rs`, with three additions:

- The +20 Mult of Lucky cards counts at its expected value.
- Debuffed cards have no multiplier effect and are treated as a = 1.
- Face-down cards are also treated as a = 1 and keep their order in the hand. Otherwise the sorted order would reveal them.

## Scoring

The order is fixed. Every step uses double-precision floating point, so the order affects the last digit.

| Step | Source location | Conclusion |
|---|---|---|
| 1. On play | SE:488, blind.lua:464 | The Tooth takes $1 per card. The Hook discards up to 2 cards from the rest of the hand using the `hook` stream, advancing once per card; candidates are ordered by creation number |
| 2. Hand detection | MF:376, SE:540 | Stone cards have no rank or suit. Flushes and Straights need exactly 5 cards. An Ace can be 1 or 14, without wrapping around |
| 3. Scoring cards | SE:583 | The cards that form the hand plus all Stone cards, scored left to right. High Card scores only the highest rank; an all-Stone play is also High Card |
| 4. Boss check | SE:614, blind.lua:519 | The Psychic with fewer than 5 cards, a repeated hand against The Eye, a different hand against The Mouth: 0 points and all later steps are skipped. The Arm lowers the level here, and The Ox wipes out the money here |
| 5. Base values | SE:640, CE:464 | Chips and Mult at the current level |
| 6. The Flint | blind.lua:510 | Base chips and base Mult are each halved and rounded; Mult is at least 1 |
| 7. Each scoring card | SE:704, CE:580 | Debuffed cards are skipped. Otherwise, in order: add chips, add Mult, give money, multiply Mult (Glass), then the edition. A Red Seal repeats the whole sequence |
| 8. Lucky cards | card.lua:984, card.lua:1068 | Each trigger first draws `lucky_mult` (+20 Mult below 1/5), then `lucky_money` (+$20 below 1/15). Gold Seal gives $3 |
| 9. Cards in hand | SE:813, card.lua:1011 | Left to right, each Steel card that is not debuffed gives X1.5, once more with a Red Seal |
| 10. Observatory | card.lua:2295 | X1.5 for each Planet card in the slots that matches the hand, after the cards in hand |
| 11. Glass cards | SE:961 | Each scoring Glass card that is not debuffed draws `glass` once and breaks below 1/4. Red Seals have no influence |
| 12. Score | SE:1049 | Chips times Mult, rounded down |

## Item 19: iteration order of the poker hand table

- The `lua51.dll` shipped with the game is **LuaJIT 2.0.5**. Its order is fixed: two independent launches gave the same result, recorded in `tables/hand_pairs_order.json`.
- LuaJIT 2.1 on Linux uses a **different order on every launch**. The original-game driver must switch these two places to the game's order, otherwise the same seed gives different results.
- The simulator hard-codes the order in `hand_pairs_order.json`.
- Not verified: quitting and loading a save mid-run rebuilds the poker hand table, which may change the order. In real-game spot checks each game must be played in one go.
- The `%.13f` rounding of random streams does not differ between the two versions: the same 1-million-call test also shows zero differences with the game's DLL (`tests/test_rng.py`).

## Behaviour not in PLAN that affects results

| Topic | Source location | Conclusion |
|---|---|---|
| Spectral cards never enter slots | Call sites of CE:2082 | In this mode Spectral cards come only from packs and are used as soon as they are picked. Slots hold only Tarot and Planet cards |
| Familiar, Grim, Incantation, Immolate, Sigil, Ouija | card.lua:1570 | Need at least 2 cards in hand, otherwise they cannot be used |
| Opening an Arcana or Spectral pack with 0 cards in the deck | BC:2132 | Skipping is indeed impossible. If the pack has no card that can be used directly, the game gets stuck. The simulator allows skipping, see DIVERGENCES.md |
| Cerulean Bell and consumables | cardarea.lua:187, cardarea.lua:201 | The forced card cannot be deselected, so a Tarot card that needs targets **must include it**. A Tarot card with exactly 1 target can only be used on it |
| Fool, Emperor, High Priestess | card.lua:1550 | From a slot they work even with full slots (using the card frees one); from the shop or a pack they need a free slot |
| Illusion | UI:766 to UI:795 | 40% enhanced; separately 20% with an edition, of which 50% Foil, 35% Holographic, 15% Polychrome. **Never a seal.** Once bought, every generated single card advances the `illusion` stream, even if it is a Tarot card |
| Hone, Glow Up | CE:2055, card.lua:1761 | Affect Standard packs, but not the editions from Illusion |
| Non-compliant plays against The Psychic and The Eye | SE:574, blind.lua:519 | Legal, scoring 0. The hand still counts towards hand counts; Glass cards do not break, Gold Seals pay nothing, and The Tooth still takes money |
| The Serpent | SE:363 | After the first play or discard, always draws exactly 3 cards regardless of hand size |
| The Fish | blind.lua:494, blind.lua:602 | Only cards drawn after a play are face down; those drawn after a discard are normal |
| Empty hand with cards left in the deck | game.lua:2546 | Draws again automatically, without a player action |
| Target reached after a play | game.lua:3196 | The round ends at once, without another draw |
| Hand for the Orbital Tag | UI:1509 | Drawn once per Ante and blind position on entering blind select, and remembered; the Boss position also consumes the random stream. After the Ante is lowered the old results are reused |
| Voucher refresh | SE:263 | Beating the Boss draws the next one using the new Ante, one per Ante |
| Sell value | card.lua:382 | Half the current price, rounded down, at least $1 |

## What is visible

Decides what `observe()` reveals (PLAN section 6.7).

| Topic | Source location | Conclusion |
|---|---|---|
| Face-down cards in the deck view | cardarea.lua:42, UI:513, UI:3264, UI:3295 | Face-down cards in hand still count as "not drawn", with only their number shown separately. The remaining deck therefore does not reveal which cards they are |
| Discarding a face-down card | cardarea.lua:38, SE:307 | It goes to the discard pile without being turned over and still counts as not drawn in the deck view; the mark is cleared only when the next round starts. The simulator reveals it when the round ends. Only the shop lies in between, so there is no difference |
| Changing face-down cards with Tarot cards, Sigil or Ouija | card.lua:1108, card.lua:1148, card.lua:1229, card.lua:1260, card.lua:4113 | Cards are turned over before the change, which shows their face. Turning over also clears the face-down mark, so the deck view has one card fewer. This counts as revealed |
| Sorting face-down cards | cardarea.lua:577, card.lua:950 | The hand can be sorted by rank or by suit at any time, and face-down cards are sorted along with the others. Their place in both orders, among the visible cards and among themselves, is therefore public |
| This Ante's voucher | game.lua:3125, SE:263 | Shown only in the shop. Invisible before the first shop; afterwards every change is followed immediately by a shop |
| Hand for the Orbital Tag | tag.lua:108, UI:1506 | Shown only when the skip tag is Orbital |

## Random streams

The `N` at the end of a name is the Ante at that time. When an unavailable card is drawn, `<name>_resample2`, `_resample3` and so on are used in turn to draw again.

| Used for | Name |
|---|---|
| Shuffles: start of run, cash-out, start of round | `shuffle`, `cashoutN`, `nrN` |
| Boss, tags, Orbital hand | `boss`, `TagN`, `orbital` |
| Vouchers: regular, Voucher Tag | `VoucherN`, `Voucher_fromtag` |
| Single shop cards: category, Tarot, Planet | `cdtN`, `TarotshoN`, `PlanetshoN` |
| Playing cards in the shop: face, enhancement, Illusion | `frontshoN`, `EnhancedshoN`, `illusion` |
| Shop packs | `shop_packN` |
| Arcana pack, Omen Globe check, the Spectral card it becomes | `Tarotar1N`, `omen_globe`, `Spectralar2N` |
| Celestial pack, Spectral pack | `Planetpl1N`, `SpectralspeN` |
| Standard pack: enhanced or not, enhancement, face, edition, seal, kind of seal | `stdsetN`, `EnhancedstaN`, `frontstaN`, `standard_editionN`, `stdsealN`, `stdsealtypeN` |
| Purple Seal, Emperor, High Priestess | `Tarot8baN`, `TarotempN`, `PlanetpriN` |
| Aura, Sigil, Ouija, Immolate | `aura`, `sigil`, `ouija`, `immolate` |
| Familiar, Grim, Incantation | `random_destroy`, `familiar_create`, `grim_create`, `incantation_create`, `spe_card` |
| Lucky card Mult, Lucky card money, Glass card | `lucky_mult`, `lucky_money`, `glass` |
| The Hook, The Wheel, Cerulean Bell | `hook`, `wheel`, `cerulean_bell` |
| Only concerns Jokers; the simulator may skip it | `idolN`, `mailN`, `ancN`, `casN` |

When choosing randomly from a group of cards, the original first sorts them by creation order (MF:253), so the simulator gives every card an increasing creation number.
