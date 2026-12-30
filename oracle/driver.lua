-- The original driver: runs the unpacked original code without a window. Usage: luajit driver.lua <original source folder> <tables folder>
-- One JSON command per line on standard input, one JSON reply per line on standard output. The protocol is in oracle/README.md.
local src, tables = arg[1], arg[2]
local here = arg[0]:match('^(.*)/') or '.'
package.path = src .. '/?.lua;' .. here .. '/lib/?.lua;' .. package.path
local json = require 'json'
local clock = require 'love_stub' (src)

-- standard output belongs to the protocol; the original's print goes to standard error
local reply_to = io.stdout
function print(...) if os.getenv('ORACLE_DEBUG') then io.stderr:write(table.concat({ ... }, '\t'), '\n') end end

---------------------------------------------------------------- Iteration order of the hand table
-- In the LuaJIT 2.0.5 of the game this order is fixed; in the 2.1 used here it changes with every start, see MECHANICS item 19.
local hand_order
do
  local f = assert(io.open(tables .. '/hand_pairs_order.json'))
  hand_order = json.decode(f:read('*a')); f:close()
end
local raw_pairs = pairs
function pairs(t)
  if G and G.GAME and t == G.GAME.hands and t ~= nil then
    local i = 0
    return function()
      i = i + 1
      local k = hand_order[i]
      if k then return k, t[k] end
    end
  end
  return raw_pairs(t)
end

---------------------------------------------------------------- Start-up
os.time = function() return 0 end -- the original only uses it to seed the random numbers of the interface
assert(loadfile(src .. '/main.lua'))()

-- sound, profiling, saves and badges have no effect on the rules
local function nothing() end
play_sound, modulate_sound, timer_checkpoint, boot_timer = nothing, nothing, nothing, nothing
nuGC, set_alerts, update_canvas_juice = nothing, nothing, nothing
check_for_unlock, set_profile_progress, set_discover_tallies = nothing, nothing, nothing
Game.save_settings, Game.save_progress, Game.save_metrics = nothing, nothing, nothing
G.F_NO_SAVING = true
-- strength of the flame animation; the original computes it in modulate_sound, and it only affects the picture
G.ARGS.score_intensity = { earned_score = 0, required_score = 0, flames = 0, organ = 0 }
G.SETTINGS.tutorial_complete = true
G.SETTINGS.tutorial_progress = nil
G.SETTINGS.reduced_motion = true -- a setting of the game that removes the shaking
G.SETTINGS.GAMESPEED = 4         -- the fastest speed in the game's settings
love.resize = nothing
-- skip the splash screen and main menu, keep only the step in which they create G.GAME
function G:splash_screen() self:prep_stage(G.STAGES.MAIN_MENU, G.STATES.MENU, true) end
G:start_up()
for _, set in ipairs { G.P_CENTERS, G.P_TAGS, G.P_BLINDS, G.P_SEALS } do -- unlock everything
  for _, v in raw_pairs(set) do v.unlocked, v.discovered, v.alerted = true, true, true end
end
G.P_LOCKED = {}
G.SETTINGS.tutorial_complete = true
G.FILE_HANDLER = {}
local challenge
for _, v in ipairs(G.CHALLENGES) do if v.id == 'c_jokerless_1' then challenge = v end end

---------------------------------------------------------------- Moving time forward
local api = require 'game_api' (json.list, raw_pairs)
local decision, busy, outcome, dump, dump_card = api.decision, api.busy, api.outcome, api.dump, api.dump_card
local check, phase, actions, list = api.check, api.phase, api.actions, json.list
local S = G.STATES
local FRAME = 1 / 60
local frames = 0
local MAX_FRAMES = 60 * 600

local function frame()
  clock.now = clock.now + FRAME
  frames = frames + 1
  G:update(FRAME)
end
-- run until the player has to decide or the run is over; the payout is collected automatically
local function settle()
  local limit, quiet = frames + MAX_FRAMES, 0
  while true do
    frame()
    if outcome() then return end
    if frames > limit then
      error('no stable state reached: STATE=' .. tostring(G.STATE) .. ' reason=' .. tostring(busy()), 0)
    end
    quiet = busy() and 0 or quiet + 1
    if quiet >= 2 then
      if G.STATE == S.ROUND_EVAL then
        if G.round_eval and G.GAME.current_round.dollars_ready then
          G.GAME.current_round.dollars_ready = nil
          G.FUNCS.cash_out({ config = {} })
        end
        quiet = 0
      elseif decision[G.STATE] then return end
    end
  end
end
-- the money can only be collected once the last line of the payout has been written
local add_round_eval_row_original = add_round_eval_row
function add_round_eval_row(config)
  add_round_eval_row_original(config)
  if config.name == 'bottom' then
    G.E_MANAGER:add_event(Event { func = function() G.GAME.current_round.dollars_ready = true; return true end })
  end
end

---------------------------------------------------------------- Commands
local commands = {}
function commands.start(m)
  assert(type(m.seed) == 'string', 'seed is missing')
  G:delete_run()
  G.SETTINGS.GAMESPEED = m.speed or 4
  G.STATE_COMPLETE, G.sort_id, G.playing_card, G.orbital_hand, G.from_boss_tag = false, 0, nil, nil, nil
  G:start_run({ stake = 1, seed = m.seed, challenge = challenge })
  local endless = 0 -- the event of the rotating background never ends, so it does not count while waiting
  for _, e in ipairs(G.E_MANAGER.queues.base) do
    if e.trigger == 'immediate' and not e.blocking and not e.blockable then e.background = true; endless = endless + 1 end
  end
  assert(endless == 1, 'there should be exactly 1 background event at the start, but there are ' .. endless)
  if m.score_scale then G.GAME.starting_params.ante_scaling = m.score_scale end
  settle()
  if m.state then commands.set_state(m.state) end
end
function commands.step(m)
  check(not outcome(), 'the run is over')
  local act = actions[m.action or '']
  check(act, 'unknown action ' .. tostring(m.action))
  local order = {}
  for i, c in ipairs(G.hand.cards) do order[i] = c end
  local ok, why = pcall(act, m)
  if not ok then
    if type(why) == 'table' and why.illegal then -- an illegal action does not change the state
      G.hand:unhighlight_all()
      for i, c in ipairs(order) do G.hand.cards[i] = c end
      G.hand:align_cards()
    end
    error(why, 0)
  end
  settle()
end
function commands.dump(m) for _ = 1, m.wait or 0 do frame() end end -- wait: run some frames first

-- For tests: changes the state directly. Only the given fields are changed; a card area is replaced as a whole, in the same order as in dump.
local function clear(area)
  for i = #area.cards, 1, -1 do area.cards[i]:remove() end
end
local function make_card(spec, area)
  local front, center = G.P_CARDS[spec.card], G.P_CENTERS[spec.center or 'c_base']
  assert(front and center, 'unknown card ' .. tostring(spec.card) .. ' ' .. tostring(spec.center))
  local c = create_playing_card({ front = front, center = center }, nil, true, true)
  if spec.edition then c:set_edition({ [spec.edition] = true }, true, true) end
  if spec.seal then c:set_seal(spec.seal, true, true) end
  c.ability.perma_bonus = spec.perma_bonus or 0
  c.ability.played_this_ante = spec.played_this_ante
  if area ~= G.hand then c.facing, c.sprite_facing = 'back', 'back' end
  return c
end
local simple = {
  dollars = function(v) G.GAME.dollars = v end,
  chips = function(v) G.GAME.chips = v end,
  blind_chips = function(v) G.GAME.blind.chips = v end,
  hands_left = function(v) G.GAME.current_round.hands_left = v end,
  discards_left = function(v) G.GAME.current_round.discards_left = v end,
  ante = function(v) G.GAME.round_resets.ante = v end,
  boss = function(v) assert(G.P_BLINDS[v], 'unknown Boss'); G.GAME.round_resets.blind_choices.Boss = v end,
  hand_limit = function(v) G.hand:change_size(v - G.hand.config.card_limit) end,
  last_tarot_planet = function(v) G.GAME.last_tarot_planet = v end,
  score_scale = function(v) G.GAME.starting_params.ante_scaling = v end,
  streams = function(v) for k, x in raw_pairs(v) do G.GAME.pseudorandom[k] = x end end,
  levels = function(v) for k, level in raw_pairs(v) do level_up_hand(nil, k, true, level - G.GAME.hands[k].level) end end,
  -- how often each hand type was played; a played hand type also becomes visible
  played = function(v)
    for k, n in raw_pairs(v) do local h = G.GAME.hands[k]; h.played = n; if n > 0 then h.visible = true end end
  end,
  -- tags for skipping the Small and the Big Blind; change them before the blind-select screen opens
  skip_tags = function(v) G.GAME.round_resets.blind_tags.Small, G.GAME.round_resets.blind_tags.Big = v[1], v[2] end,
  tags = function(v) for _, key in ipairs(v) do add_tag(Tag(key)) end end,
  vouchers = function(v)
    for _, key in ipairs(v) do
      local center = assert(G.P_CENTERS[key], 'unknown voucher')
      G.GAME.used_vouchers[key] = true
      -- some vouchers read self.ability
      Card.apply_to_run({ ability = { name = center.name, extra = center.config.extra } }, center)
    end
  end,
  consumables = function(v)
    clear(G.consumeables)
    for _, key in ipairs(v) do
      local center = assert(G.P_CENTERS[key], 'unknown consumable')
      local c = create_card(center.set, G.consumeables, nil, nil, nil, nil, key, 'oracle')
      c:add_to_deck(); G.consumeables:emplace(c)
    end
  end,
}
-- for the scoring comparison
simple.seed = function(v) G.GAME.pseudorandom = { seed = v, hashed_seed = pseudohash(v) } end
simple.most_played = function(v) G.GAME.current_round.most_played_poker_hand = v end
simple.eye_used = function(v) for _, k in ipairs(v) do G.GAME.blind.hands[k] = true end end
simple.mouth_hand = function(v) G.GAME.blind.only_hand = v end
local set_order = { 'ante', 'boss', 'score_scale', 'dollars', 'vouchers', 'hand_limit', 'levels', 'tags', 'consumables' }
function commands.set_state(m)
  local fields, done = m.state, { deck = true, hand = true, discard = true, blind = true }
  assert(type(fields) == 'table', 'state is missing')
  for k in raw_pairs(fields) do assert(simple[k] or done[k], 'unsupported field ' .. tostring(k)) end
  for _, name in ipairs { 'deck', 'hand', 'discard' } do
    if fields[name] then
      clear(G[name])
      local n = #fields[name]
      for i = 1, n do -- the deck inserts at the front every time, so go backwards
        local c = make_card(fields[name][name == 'deck' and n + 1 - i or i], G[name])
        G[name]:emplace(c)
      end
    end
  end
  local function apply(k) if fields[k] ~= nil and not done[k] then done[k] = true; simple[k](fields[k]) end end
  for _, k in ipairs(set_order) do apply(k) end
  if fields.blind then
    phase 'hand'
    local blind = assert(G.P_BLINDS[fields.blind], 'unknown blind') -- do not put this into the call: assert returns one more value
    G.GAME.blind:set_blind(blind)
  elseif decision[G.STATE] == 'hand' then
    for _, c in ipairs(G.playing_cards) do G.GAME.blind:debuff_card(c) end
  end
  settle()
  -- these come last, or the steps above would change them again
  for k in raw_pairs(simple) do apply(k) end
end

-- Calls an original function directly. func is like "G.GAME.blind:debuff_hand"; the argument {"$":"G.hand.cards.1"} stands for an original object.
local function resolve(path)
  local v = _G
  for part in path:gmatch('[^.]+') do
    v = v[tonumber(part) or part]
    assert(v ~= nil, 'cannot find ' .. path)
  end
  return v
end
local function argument(v)
  if type(v) ~= 'table' then return v end
  if v['$'] then return resolve(v['$']) end
  local out = {}
  for k, x in raw_pairs(v) do out[k] = argument(x) end
  return out
end
local function plain(v, depth)
  if type(v) ~= 'table' then return v end
  if v.is and v.ability then return dump_card(v) end
  if v.is or depth == 0 then return '<object>' end
  local out = #v > 0 and list() or {}
  for k, x in raw_pairs(v) do if type(k) ~= 'table' then out[k] = plain(x, depth - 1) end end
  return out
end
function commands.call(m)
  local args, n = {}, 0
  for i, v in ipairs(m.args or {}) do args[i] = argument(v); n = i end
  local owner, name = m.func:match('^(.*):([^:]+)$')
  local results
  if owner then
    owner = resolve(owner); results = { owner[name](owner, unpack(args, 1, n)) }
  else results = { resolve(m.func)(unpack(args, 1, n)) } end
  if m.settle ~= false then settle() end
  local out = list()
  for i = 1, table.maxn(results) do out[i] = results[i] == nil and json.null or plain(results[i], 5) end
  return out
end

commands.score_batch = require 'score_batch' (reply_to)

for line in io.lines() do
  local ok, result = pcall(function()
    local m = json.decode(line)
    local before = frames
    local cmd = assert(commands[m.cmd], 'unknown command ' .. tostring(m.cmd))
    local r = cmd(m)
    local out = { ok = true, frames = frames - before, result = r }
    if m.quiet then out.phase = outcome() or decision[G.STATE] else out.state = dump() end
    return json.encode(out)
  end)
  if not ok then
    if type(result) == 'table' and result.illegal then
      result = json.encode { ok = false, illegal = result.illegal }
    else
      result = json.encode { ok = false, error = tostring(result) }
    end
  end
  reply_to:write(result, '\n'); reply_to:flush()
end
