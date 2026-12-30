-- Exports values from the tables and functions of the original as JSON. Usage: luajit export_tables.lua <original source folder> <output folder>
-- Only rule values are exported, no descriptions and no code.
local src, out = arg[1], arg[2]
package.path = src .. '/?.lua;' .. package.path

-- replace graphics, sound and so on with empty functions
local void = {}
setmetatable(void, { __index = function() return void end, __call = function() return void end })
love = void
_RELEASE_MODE = true

require 'engine/object'
require 'functions/misc_functions'
require 'game'
require 'globals'
require 'functions/common_events'
function localize() return '' end

-- treat the save as if everything were unlocked and discovered
local all = setmetatable({}, { __index = function() return true end })
function STR_UNPACK() return { unlocked = all, discovered = all, alerted = all } end
function get_compressed() return 'return {}' end
function convert_save_to_meta() end
Game.save_progress = function() end
Game.start_up = function() end
G.SETTINGS.profile = 1
G:init_item_prototypes()
require 'challenges'
G.GAME = G:init_game_object()
G.jokers, G.consumeables, G.playing_cards = { cards = {} }, { cards = {} }, {}

---------------------------------------------------------------- JSON
local function number(n)
  local s = string.format('%.14g', n)
  return tonumber(s) == n and s or string.format('%.17g', n)
end
local function encode(v, indent)
  local kind = type(v)
  if kind == 'number' then return number(v) end
  if kind == 'boolean' then return tostring(v) end
  if kind == 'string' then return '"' .. v:gsub('[%c"\\]', function(c) return string.format('\\u%04x', c:byte()) end) .. '"' end
  assert(kind == 'table', kind)
  local pad, parts = indent .. '  ', {}
  if #v > 0 or v.is_list then
    for _, x in ipairs(v) do parts[#parts + 1] = pad .. encode(x, pad) end
    return #parts == 0 and '[]' or '[\n' .. table.concat(parts, ',\n') .. '\n' .. indent .. ']'
  end
  local keys = {}
  for k in pairs(v) do keys[#keys + 1] = k end
  table.sort(keys, function(a, b) return tostring(a) < tostring(b) end)
  for _, k in ipairs(keys) do parts[#parts + 1] = pad .. encode(tostring(k), pad) .. ': ' .. encode(v[k], pad) end
  return #parts == 0 and '{}' or '{\n' .. table.concat(parts, ',\n') .. '\n' .. indent .. '}'
end
local function save(name, value)
  local f = assert(io.open(out .. '/' .. name .. '.json', 'w'))
  f:write(encode(value, ''), '\n')
  f:close()
end

---------------------------------------------------------------- Prototype tables
local function rows(source, fields, filter)
  local list = { is_list = true }
  for key, v in pairs(source) do
    if not filter or filter(v) then
      local row = { key = key }
      for _, f in ipairs(fields) do row[f] = v[f] end
      list[#list + 1] = row
    end
  end
  table.sort(list, function(a, b)
    if a.order ~= b.order then return (a.order or 0) < (b.order or 0) end
    return a.key < b.key
  end)
  return list
end
local function set(name) return function(v) return v.set == name end end

local consumable = { 'name', 'order', 'cost', 'config' }
save('tarots', rows(G.P_CENTERS, consumable, set 'Tarot'))
save('planets', rows(G.P_CENTERS, consumable, set 'Planet'))
save('spectrals', rows(G.P_CENTERS, consumable, set 'Spectral'))
save('vouchers', rows(G.P_CENTERS, { 'name', 'order', 'cost', 'config', 'requires' }, set 'Voucher'))
save('boosters', rows(G.P_CENTERS, { 'name', 'order', 'cost', 'config', 'weight', 'kind' }, set 'Booster'))
save('enhancements', rows(G.P_CENTERS, { 'name', 'order', 'config', 'effect' }, set 'Enhanced'))
save('editions', rows(G.P_CENTERS, { 'name', 'order', 'config' }, set 'Edition'))
save('seals', rows(G.P_SEALS, { 'order' }))
save('blinds', rows(G.P_BLINDS, { 'name', 'order', 'dollars', 'mult', 'debuff', 'boss' }))
save('tags', rows(G.P_TAGS, { 'name', 'order', 'config', 'min_ante', 'requires' }))
-- ranks and chips are written in the code of the original Card:set_base, so call it for every card to read them
require 'engine/node'
require 'engine/moveable'
require 'card'
for _, card in pairs(G.P_CARDS) do
  local c = { config = {}, set_sprites = function() end }
  Card.set_base(c, card, true)
  card.rank, card.chips = c.base.id, c.base.nominal
  -- values for sorting the hand (card.lua:950)
  card.sort_face, card.sort_suit, card.sort_origin = c.base.face_nominal, c.base.suit_nominal, c.base.suit_nominal_original
end
save('cards', rows(G.P_CARDS, { 'suit', 'value', 'rank', 'chips', 'sort_face', 'sort_suit', 'sort_origin' }))
save('handlist', G.handlist)
save('hands', rows(G.GAME.hands, { 'order', 'visible', 'level', 's_chips', 's_mult', 'l_chips', 'l_mult' }))

---------------------------------------------------------------- The Jokerless challenge
local challenge
for _, v in ipairs(G.CHALLENGES) do if v.id == 'c_jokerless_1' then challenge = v end end
local params = get_starting_params()
for _, v in ipairs(challenge.rules.modifiers) do params[v.id] = v.value end
local banned = { is_list = true }
for _, group in ipairs { 'banned_cards', 'banned_tags', 'banned_other' } do
  for _, v in ipairs(challenge.restrictions[group]) do
    for _, key in ipairs(v.ids or { v.id }) do banned[#banned + 1] = key end
  end
end
table.sort(banned)
for _, key in ipairs(banned) do G.GAME.banned_keys[key] = true end
local custom = { is_list = true }
for _, v in ipairs(challenge.rules.custom) do custom[#custom + 1] = v.id end
save('challenge', { id = challenge.id, starting_params = params, banned_keys = banned, custom_rules = custom })

local defaults = {}
for _, k in ipairs { 'win_ante', 'edition_rate', 'tarot_rate', 'planet_rate', 'spectral_rate', 'playing_card_rate',
  'discount_percent', 'interest_cap', 'interest_amount', 'bankrupt_at' } do defaults[k] = G.GAME[k] end
defaults.shop_slots = G.GAME.shop.joker_max
defaults.most_played_poker_hand = G.GAME.current_round.most_played_poker_hand
defaults.blind_amounts = { is_list = true } -- index starts at 0: Ante 0 (and below) to Ante 8
for ante = 0, 8 do table.insert(defaults.blind_amounts, get_blind_amount(ante)) end
save('defaults', defaults)

---------------------------------------------------------------- Item pools worked out by the original functions
local function pool(kind)
  local list = { is_list = true }
  for _, key in ipairs(get_current_pool(kind)) do if key ~= 'UNAVAILABLE' then list[#list + 1] = key end end
  return list
end
local pools = { tarot = pool 'Tarot', spectral = pool 'Spectral', planet_start = pool 'Planet', voucher_start = pool 'Voucher',
  tags = {}, bosses = {}, booster = { is_list = true } }
for _, hand in pairs(G.GAME.hands) do hand.played = 1 end
pools.planet_all = pool 'Planet'

local seen = {} -- buy every voucher that can appear, round after round, until there is nothing new
repeat
  local before = #seen
  for _, key in ipairs(pool 'Voucher') do
    if not G.GAME.used_vouchers[key] and key:sub(1, 2) == 'v_' then seen[#seen + 1] = key end
  end
  for _, key in ipairs(seen) do G.GAME.used_vouchers[key] = true end
until #seen == before
table.sort(seen)
pools.voucher_all = seen

for _, v in ipairs(G.P_CENTER_POOLS.Booster) do
  if not G.GAME.banned_keys[v.key] then table.insert(pools.booster, v.key) end
end

local captured
function pseudorandom_element(t) -- catches the set of candidates that the original passes to its random function
  captured = { is_list = true }
  for k in pairs(t) do captured[#captured + 1] = k end
  table.sort(captured)
  return t[captured[1]], captured[1]
end
for ante = 0, 8 do
  G.GAME.round_resets.ante = ante
  for k in pairs(G.GAME.bosses_used) do G.GAME.bosses_used[k] = 0 end
  get_new_boss()
  pools.bosses[tostring(ante)], pools.tags[tostring(ante)] = captured, pool 'Tag'
end
save('pools', pools)
