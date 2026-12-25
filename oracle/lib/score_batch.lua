-- 批量计分：直接调用原版的 press_play 和 evaluate_play，跳过动画，事件立即执行。
-- 进入后每行一个局面，空行结束。格式（空格分隔，"-" 表示没有）：
--   种子 盲注 资金 最常用牌型 天文台(0/1) 12个等级 The Eye 用过的牌型 The Mouth 锁定的牌型 星球牌 出的牌 手里的牌
-- 牌：创建序号:牌面:强化:版本:蜡封:本底注打出过(0/1)。牌型用 hands.json 的 order 编号。
-- 回复：牌型 筹码 倍率 得分 资金 该牌型的新等级 The Hook 弃掉的位置 碎掉的位置 四条随机流 hook lucky_mult lucky_money glass
return function(reply_to)
  return function()
    local by_order = {}
    for name, h in pairs(G.GAME.hands) do by_order[h.order] = name end
    local nothing = function() end
    -- 只有画面效果的函数
    update_hand_text, card_eval_status_text, highlight_card = nothing, nothing, nothing
    juice_card, play_area_status_text, attention_text = nothing, nothing, nothing
    -- 原版在事件里改资金，这里立即改，数值相同
    function ease_dollars(mod) G.GAME.dollars = G.GAME.dollars + mod end
    -- The Hook 用它弃牌，这里只需要知道选中了哪几张
    local hooked
    G.FUNCS.discard_cards_from_highlighted = function() hooked = G.hand.highlighted end
    function G.hand:add_to_highlighted(card) self.highlighted[#self.highlighted + 1] = card end

    local base = G.E_MANAGER.queues.base
    local function drop() for i = #base, 1, -1 do base[i] = nil end end
    local function drain() -- 立即执行所有事件，动画（ease）除外
      while base[1] do
        local e = table.remove(base, 1)
        if e.trigger ~= 'ease' then e.func() end
      end
    end

    local pool, used = {}, {} -- 牌对象重复使用，都由原版构造函数生成
    local function card_object(front, center)
      local key = front .. center
      local list = pool[key] or {}
      pool[key] = list
      local n = (used[key] or 0) + 1
      used[key] = n
      list[n] = list[n] or Card(0, 0, 1, 1, G.P_CARDS[front], G.P_CENTERS[center], { playing_card = 1 })
      return list[n]
    end
    local function cards(text)
      local out = {}
      if text == '-' then return out end
      for id, front, center, edition, seal, played in text:gmatch('(%d+):([^:]+):([^:]+):([^:]+):([^:]+):(%d)') do
        local c = card_object(front, center)
        c:set_edition(edition ~= '-' and { [edition] = true } or nil, true, true)
        c.seal = seal ~= '-' and seal or nil
        c.sort_id = tonumber(id)
        c.ability.played_this_ante = played == '1' or nil
        c.shattered, c.lucky_trigger = nil, nil
        c.T.x = #out
        G.GAME.blind:debuff_card(c)
        out[#out + 1] = c
      end
      return out
    end
    local planets = {}
    local function planet(key)
      planets[key] = planets[key] or {}
      local n = (used[key] or 0) + 1
      used[key] = n
      planets[key][n] = planets[key][n] or Card(0, 0, 1, 1, nil, G.P_CENTERS[key], {})
      return planets[key][n]
    end
    local function positions(list, wanted)
      local out = {}
      for i, c in ipairs(list) do if wanted(c) then out[#out + 1] = i - 1 end end
      return #out > 0 and table.concat(out, ',') or '-'
    end
    local function stream(name)
      local v = G.GAME.pseudorandom[name]
      return v and string.format('%.17g', v) or '-'
    end

    G.playing_cards = {}
    local blind_key
    for line in io.lines() do
      if line == '' then break end
      local f = {}
      for word in line:gmatch('%S+') do f[#f + 1] = word end
      for k in pairs(used) do used[k] = nil end
      if blind_key ~= f[2] then
        blind_key = f[2]
        G.GAME.blind:set_blind(assert(G.P_BLINDS[blind_key]))
      end
      local blind, game = G.GAME.blind, G.GAME
      game.pseudorandom = { seed = f[1], hashed_seed = pseudohash(f[1]) }
      game.dollars = tonumber(f[3])
      game.current_round.most_played_poker_hand = by_order[tonumber(f[4])]
      game.used_vouchers.v_observatory = f[5] == '1' or nil
      local i = 0
      for level in f[6]:gmatch('%d+') do
        i = i + 1
        level_up_hand(nil, by_order[i], true, tonumber(level) - game.hands[by_order[i]].level)
      end
      for _, name in ipairs(by_order) do if blind.hands then blind.hands[name] = false end end
      if f[7] ~= '-' then for o in f[7]:gmatch('%d+') do blind.hands[by_order[tonumber(o)]] = true end end
      blind.only_hand = f[8] ~= '-' and by_order[tonumber(f[8])] or false
      G.consumeables.cards = {}
      if f[9] ~= '-' then
        for key in f[9]:gmatch('[^,]+') do table.insert(G.consumeables.cards, planet(key)) end
      end
      G.play.cards, G.hand.cards = cards(f[10]), cards(f[11])
      G.hand.highlighted, hooked = {}, {}
      drop()

      blind:press_play()
      drain()
      local held, gone = G.hand.cards, {}
      for _, c in ipairs(hooked) do gone[c] = true end
      G.hand.cards = {}
      for _, c in ipairs(held) do if not gone[c] then table.insert(G.hand.cards, c) end end

      G.FUNCS.evaluate_play() -- 筹码和倍率是原版的全局变量 hand_chips、mult
      drop()
      local text = game.last_hand_played
      reply_to:write(string.format('%d %.17g %.17g %.17g %d %d %s %s %s %s %s %s\n',
        game.hands[text].order, hand_chips, mult, math.floor(hand_chips * mult), game.dollars, game.hands[text].level,
        positions(held, function(c) return gone[c] end), positions(G.play.cards, function(c) return c.shattered end),
        stream 'hook', stream 'lucky_mult', stream 'lucky_money', stream 'glass'))
    end
    reply_to:flush()
    os.exit(0) -- 动画函数已被换掉，这个进程不能再跑正常对局
  end
end
