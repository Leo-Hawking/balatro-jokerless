-- Shared by the original driver and the mod for the real game: tells whether the position is stable, exports the state, carries out actions. Require it only after the original code has been loaded.
-- list is a function that makes a JSON array; raw_pairs is pairs before it was changed.
return function(list, raw_pairs)
local S = G.STATES
local decision = {
  [S.BLIND_SELECT] = 'blind_select', [S.SELECTING_HAND] = 'hand', [S.SHOP] = 'shop',
  [S.TAROT_PACK] = 'tarot_pack', [S.SPECTRAL_PACK] = 'spectral_pack',
  [S.PLANET_PACK] = 'planet_pack', [S.STANDARD_PACK] = 'standard_pack',
}
local function busy()
  for _, e in ipairs(G.E_MANAGER.queues.base) do if not e.background then return 'event' end end
  if not G.STATE_COMPLETE then return 'state' end
  if G.CONTROLLER.locked then return 'locked' end
  if (G.GAME.STOP_USE or 0) > 0 then return 'stop_use' end
  return nil
end
local function outcome()
  -- look for a loss first: when the Boss of Ante 8 is lost, the original sets won to true as well (state_events.lua:111)
  if G.STATE == S.GAME_OVER then return 'lost' end
  if G.GAME.won then return 'won' end
end
---------------------------------------------------------------- Exporting the state
local function dump_card(c)
  local a = c.ability
  local playing = a.set == 'Default' or a.set == 'Enhanced'
  return {
    id = c.sort_id, center = c.config.center.key, card = playing and c.config.card_key or nil,
    edition = c.edition and c.edition.type or nil, seal = c.seal, debuff = c.debuff and true or false,
    facing = c.facing, cost = c.cost, sell_cost = c.sell_cost,
    bonus = playing and a.bonus or nil, perma_bonus = playing and a.perma_bonus or nil,
    played_this_ante = a.played_this_ante and true or nil, forced = a.forced_selection and true or nil,
    couponed = a.couponed and true or nil, origin = c.base and c.base.suit_nominal_original or nil,
  }
end
local function dump_area(area)
  local out = list()
  if area and area.cards then for i, c in ipairs(area.cards) do out[i] = dump_card(c) end end
  return out
end
local function copy(t)
  local out = {}
  for k, v in raw_pairs(t or {}) do if type(v) ~= 'table' and type(v) ~= 'function' then out[k] = v end end
  return out
end
local function dump()
  local g = G.GAME
  local round, resets, blind = g.current_round, g.round_resets, g.blind
  local hands = {}
  for k, v in raw_pairs(g.hands) do
    hands[k] = { level = v.level, chips = v.chips, mult = v.mult, played = v.played,
      played_this_round = v.played_this_round, visible = v.visible }
  end
  local tags = list()
  for i, t in ipairs(g.tags) do
    tags[i] = { key = t.key, hand = t.key == 'tag_orbital' and t.ability.orbital_hand or nil }
  end
  local used = list()
  for k in raw_pairs(g.used_vouchers) do used[#used + 1] = k end
  table.sort(used)
  local in_play = list()
  for k in raw_pairs(g.used_jokers) do if k:sub(1, 2) == 'c_' and k ~= 'c_base' then in_play[#in_play + 1] = k end end
  table.sort(in_play)
  local orbital = {}
  for ante, v in raw_pairs(g.orbital_choices or {}) do orbital[tostring(ante)] = copy(v) end
  return {
    challenge = g.challenge, seed = g.pseudorandom.seed, jokers = #G.jokers.cards, joker_slots = G.jokers.config.card_limit,
    phase = outcome() or decision[G.STATE] or ('state_' .. tostring(G.STATE)),
    ante = resets.ante, round = g.round, dollars = g.dollars, chips = g.chips,
    blind = { on_deck = g.blind_on_deck, states = copy(resets.blind_states), choices = copy(resets.blind_choices),
      tags = copy(resets.blind_tags), boss_rerolled = resets.boss_rerolled and true or false,
      name = blind.name, chips = blind.chips, disabled = blind.disabled and true or false,
      only_hand = blind.only_hand or nil, hands = blind.name == 'The Eye' and copy(blind.hands) or nil },
    hands_left = round.hands_left, discards_left = round.discards_left,
    hands_played = round.hands_played, discards_used = round.discards_used,
    round_hands = resets.hands, round_discards = resets.discards,
    hand_limit = G.hand.config.card_limit, consumable_limit = G.consumeables.config.card_limit,
    reroll_cost = round.reroll_cost, reroll_base = resets.reroll_cost, reroll_override = resets.temp_reroll_cost,
    reroll_increase = round.reroll_cost_increase, extra_hand_size = resets.temp_handsize,
    hand_size = G.hand.config.real_card_limit or G.hand.config.card_limit, pack_from = decision[g.PACK_INTERRUPT], most_played = round.most_played_poker_hand,
    pack_choices = g.pack_choices, voucher = round.voucher, last_tarot_planet = g.last_tarot_planet,
    last_hand = g.last_hand_played, skips = g.skips, total_hands_played = g.hands_played,
    unused_discards = g.unused_discards,
    hands = hands, tags = tags, vouchers = used, in_play = in_play, bosses_used = copy(g.bosses_used), orbital = orbital,
    rates = { tarot = g.tarot_rate, planet = g.planet_rate, playing = g.playing_card_rate, edition = g.edition_rate,
      discount = g.discount_percent, interest_cap = g.interest_cap, shop = g.shop.joker_max },
    deck = dump_area(G.deck), hand = dump_area(G.hand), discard = dump_area(G.discard),
    consumables = dump_area(G.consumeables), shop = dump_area(G.shop_jokers),
    shop_vouchers = dump_area(G.shop_vouchers), shop_packs = dump_area(G.shop_booster), pack = dump_area(G.pack_cards),
    streams = copy(g.pseudorandom),
  }
end

---------------------------------------------------------------- Actions
local function check(ok, why) if not ok then error({ illegal = why }, 0) end end
local function phase(...)
  for _, p in ipairs { ... } do if decision[G.STATE] == p then return end end
  check(false, 'the current phase is ' .. tostring(decision[G.STATE]))
end
-- ask the original's own check for the button; it leaves config.button set if the button can be used
local function button(func, card)
  local e = { config = { ref_table = card, button = 'pending' }, states = {}, children = {},
    UIBox = { states = {}, alignment = { offset = {} } } }
  for i = 1, 2 do e.children[i] = { children = { { config = {} } } } end
  G.FUNCS[func](e)
  check(e.config.button, func .. ' does not allow it')
  return e
end
local function pick(area, i, what)
  local c = area and area.cards and type(i) == 'number' and area.cards[i]
  check(c, 'there is no ' .. what .. ' number ' .. tostring(i))
  return c
end
-- Selects cards in hand. positions are places in the current hand (from 1), in the order wanted from left to right.
local function highlight(positions)
  G.hand:unhighlight_all()
  positions = positions or {}
  local slots, cards, seen = {}, {}, {}
  for i, p in ipairs(positions) do
    cards[i] = pick(G.hand, p, 'card in hand')
    check(not seen[p], 'a card is selected twice'); seen[p] = true
    slots[i] = p
  end
  check(#cards <= G.hand.config.highlighted_limit, 'too many cards selected')
  for _, c in ipairs(G.hand.highlighted) do
    local included = false
    for _, d in ipairs(cards) do included = included or c == d end
    check(included, 'the forced card must be selected')
  end
  table.sort(slots)
  for i, slot in ipairs(slots) do G.hand.cards[slot] = cards[i] end -- same as the player dragging cards around
  G.hand:align_cards()
  for _, c in ipairs(cards) do
    if not c.highlighted then G.hand:add_to_highlighted(c, true) end
  end
end
-- Targets of a consumable. One that needs no selection leaves the hand alone
local function aim(card, targets)
  local c = card.ability.consumeable
  if c and (c.max_highlighted or card.ability.name == 'Aura') then return highlight(targets) end
  check(not targets or #targets == 0, 'this card takes no targets')
end
local function in_pack() phase('tarot_pack', 'spectral_pack', 'planet_pack', 'standard_pack') end

local actions = {}
function actions.play_blind()
  phase 'blind_select'
  G.FUNCS.select_blind({ config = { ref_table = G.P_BLINDS[G.GAME.round_resets.blind_choices[G.GAME.blind_on_deck]] } })
end
function actions.skip_blind()
  phase 'blind_select'
  check(G.GAME.blind_on_deck ~= 'Boss', 'the Boss cannot be skipped')
  G.FUNCS.skip_blind({ UIBox = G.blind_select_opts[G.GAME.blind_on_deck:lower()] })
end
function actions.reroll_boss() phase 'blind_select'; G.FUNCS.reroll_boss(button 'reroll_boss_button') end
function actions.play(a)
  phase 'hand'; highlight(a.cards)
  G.FUNCS.play_cards_from_highlighted(button 'can_play')
end
function actions.discard(a)
  phase 'hand'; highlight(a.cards)
  G.FUNCS.discard_cards_from_highlighted(button 'can_discard')
end
function actions.buy_card(a)
  phase 'shop'
  local e = button('can_buy', pick(G.shop_jokers, a.index, 'card in the shop'))
  check(G.FUNCS.check_for_buy_space(e.config.ref_table), 'no free slot')
  G.FUNCS.buy_from_shop(e)
end
function actions.buy_and_use(a)
  phase 'shop'
  local card = pick(G.shop_jokers, a.index, 'card in the shop')
  check(card.ability.consumeable, 'not a consumable')
  local e = button('can_buy_and_use', card)
  e.config.id = 'buy_and_use'
  G.FUNCS.buy_from_shop(e)
end
function actions.buy_voucher(a) phase 'shop'; G.FUNCS.use_card(button('can_redeem', pick(G.shop_vouchers, a.index, 'voucher'))) end
function actions.open_pack(a) phase 'shop'; G.FUNCS.use_card(button('can_open', pick(G.shop_booster, a.index, 'pack'))) end
function actions.reroll() phase 'shop'; G.FUNCS.reroll_shop(button 'can_reroll') end
function actions.leave_shop() phase 'shop'; G.FUNCS.toggle_shop() end
function actions.pick(a)
  in_pack()
  local card = pick(G.pack_cards, a.index, 'card in the pack')
  aim(card, a.targets)
  G.FUNCS.use_card(button(card.ability.consumeable and 'can_use_consumeable' or 'can_select_card', card))
end
function actions.skip_pack()
  in_pack()
  check(G.pack_cards and G.pack_cards.cards and G.pack_cards.cards[1], 'the pack has no cards yet')
  -- can_skip_booster is not used: the original freezes when the hand is empty, see docs/DIVERGENCES.md
  G.FUNCS.skip_booster({ config = {} })
end
function actions.use(a)
  local card = pick(G.consumeables, a.index, 'consumable')
  aim(card, a.targets)
  G.FUNCS.use_card(button('can_use_consumeable', card))
end
function actions.sell(a) G.FUNCS.sell_card(button('can_sell_card', pick(G.consumeables, a.index, 'consumable'))) end


return { decision = decision, busy = busy, outcome = outcome, dump = dump, dump_card = dump_card, copy = copy,
  check = check, phase = phase, actions = actions }
end
