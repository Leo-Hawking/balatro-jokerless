# Intentional differences

When the simulator disagrees with the original, assume the simulator is wrong. Only differences that really must stay are recorded here.

| Difference | Original behaviour (source location) | Simulator behaviour | Reason |
|---|---|---|---|
| Opening an Arcana or Spectral pack with 0 cards in the deck | With an empty hand and a hand size above 0, the skip button is disabled (functions/button_callbacks.lua:2132). If the pack holds no card that can be used directly, the game gets stuck | `SkipPack` is always allowed | Every unfinished state must have a legal action (PLAN section 8.1). Confirmed 2026-12-25 |
| Cerulean Bell with hand and deck both empty while hands remain | No card can be forced after drawing; `math.random(0)` raises an error and the game crashes (blind.lua:583, functions/misc_functions.lua:266) | The game is lost | Other Bosses lose in the same situation, and no other outcome makes sense |
| "Debuffed" marks in the discard pile under The Pillar | Gaining or losing a consumable re-evaluates every card, so cards played this Ante also become debuffed in the discard pile (card.lua:641, card.lua:698) | Cards in the discard pile are not re-evaluated | It has no effect: the discard pile is not scored and the mark is cleared when the round ends. The comparison ignores only this mark |
