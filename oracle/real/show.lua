-- Plays a plan slowly for a viewer. Actions and results are the same as in a normal check, there is only a pause at each step. Used when run.sh is called with show.
-- With hidden cards in hand it first clicks "Suit" and then "Rank"; before a play it drags the cards into the best order; the empty Joker area shows how likely the network finds each option.
-- PROBE_FILM is the number of pictures saved per second, 0 for none. film.py turns them into films.
-- PROBE_FROM is the Ante at which to start watching. Everything before it is skipped quickly without picture, sound or film; 0 shows the whole run.
return function(folder)
  local M = { speed = tonumber(os.getenv('PROBE_SPEED') or '2') }
  local note, hint, fonts, game, step = nil, nil, nil, 0, 0
  local rate, shot, jobs = tonumber(os.getenv('PROBE_FILM') or '0'), 0, love.thread.getChannel('film')
  local from, began = tonumber(os.getenv('PROBE_FROM') or '0'), nil -- began: when the film of this run started
  local window = os.getenv('PROBE_JOB') or '0' -- with several windows, the pictures are kept apart by window
  local TINT = { { 0, .72, .58 }, { .95, .65, 0 }, { .93, .5, .67 }, { 1, 1, 1 } }

  -- the seconds are meant for double speed; with a faster game the pauses get shorter as well
  local function wait(seconds)
    local start = love.timer.getTime()
    while love.timer.getTime() - start < seconds * 2 / M.speed do coroutine.yield() end
  end

  -- Skipping: moves the game forward many steps per frame, each as long as usual, so the result stays the same
  local function skip(on)
    M.skipping = on
    G.SETTINGS.SOUND.volume = (on or window ~= '0') and 0 or 50 -- 50 is the game's default volume. With several windows only the first one is heard
    love.window.setVSync(on and 0 or 1)
  end
  function M.rush(tick)
    local start, modulate = love.timer.getTime(), modulate_sound
    function modulate_sound() end -- music once per frame is enough, or the sound thread cannot keep up
    while M.skipping and love.timer.getTime() - start < 0.015 do tick(1 / 60) end
    modulate_sound = modulate
  end

  -- Finds a button in the interface tree
  local function find(node, button)
    if not node then return end
    if node.config and node.config.button == button then return node end
    for _, child in pairs(node.children or {}) do
      local hit = find(child, button)
      if hit then return hit end
    end
  end
  local function press(button, words)
    hint = words
    local e = find(G.buttons and G.buttons.UIRoot, button)
    if e then e:click() else G.FUNCS[button]() end
    wait(1.1)
  end
  -- Looks at both sort orders and then returns to the old one, because the plan counts positions in the old order
  local function look_twice()
    local before = {}
    for i, c in ipairs(G.hand.cards) do before[i] = c end
    press('sort_hand_suit', 'Hidden cards: sort by suit first')
    press('sort_hand_value', 'then by rank')
    hint = nil
    local moved = false
    for i, c in ipairs(before) do
      moved = moved or G.hand.cards[i] ~= c
      G.hand.cards[i] = c
    end
    if moved then G.hand:align_cards() end
  end

  -- Clicks the cards from left to right, then drags them into the order wanted. Returns their positions afterwards
  local function arrange(positions)
    G.hand:unhighlight_all()
    local cards, slots, moved = {}, {}, false
    for i, p in ipairs(positions) do cards[i], slots[i] = G.hand.cards[p], p end
    table.sort(slots)
    for _, p in ipairs(slots) do
      if not G.hand.cards[p].highlighted then
        G.hand:add_to_highlighted(G.hand.cards[p])
        wait(0.09)
      end
    end
    wait(0.3)
    for i, p in ipairs(slots) do
      moved = moved or G.hand.cards[p] ~= cards[i]
      G.hand.cards[p] = cards[i]
    end
    if moved then
      hint = 'Order: +mult on the left, ×mult on the right'
      G.hand:align_cards()
      wait(0.9)
      hint = nil
    end
    return slots
  end

  -- Before a step: show its text, pause, and select the cards
  function M.before(m)
    note, step = type(m.note) == 'table' and m.note or nil, step + 1
    if m.cmd == 'start' then
      game, step, shot, began = game + 1, 0, 0, nil
      skip(from > 0)
      M.title = type(m.note) == 'string' and m.note or nil
      if M.title then love.window.setTitle(M.title) end
      return
    end
    if M.skipping then
      if G.GAME.round_resets.ante < from then return end
      skip(false)
      wait(4) -- give the viewer time to look at the position first
    end
    local hand = m.action == 'play' or m.action == 'discard'
    if hand and note and note.dark then look_twice() end
    wait(note and #note.rows > 1 and 1.2 or 0.4)
    if hand then
      m.cards = arrange(m.cards)
    elseif type(m.targets) == 'table' and #m.targets > 0 then
      m.targets = arrange(m.targets)
    end
  end
  function M.over() note = nil; wait(4 * M.speed) end -- the end stays for 8 seconds at any speed

  local function panel()
    local k = love.graphics.getHeight() / 720
    fonts = fonts or { love.graphics.newFont('resources/fonts/NotoSansSC-Bold.ttf', 15 * k), love.graphics.newFont('resources/fonts/NotoSansSC-Bold.ttf', 13 * k) }
    local x, y, w = 352 * k, 8 * k, 590 * k
    local rows, below = note and note.rows or {}, hint or (note and note.dark) or ''
    local _, wrapped = fonts[2]:getWrap(below, w - 24 * k)
    local lines = below == '' and 0 or #wrapped -- with many hidden cards one line is not enough
    local h = (32 + (#rows > 0 and 20 + 24 * #rows or 0) + 22 * lines) * k
    love.graphics.setColor(0.05, 0.07, 0.08, 0.86)
    love.graphics.rectangle('fill', x, y, w, h, 8 * k)
    local function say(font, s, at, line, color, align, width)
      love.graphics.setFont(fonts[font]); love.graphics.setColor(color)
      love.graphics.printf(s, at, line, width or w, align or 'left')
    end
    local soft, ink = { .72, .75, .77 }, { 1, 1, 1 }
    say(1, note and note.title or M.title or '', x + 12 * k, y + 7 * k, ink)
    local top = y + 32 * k
    if #rows > 0 then
      for i, name in ipairs(note.columns or {}) do say(2, name, x + (200 + 97 * (i - 1)) * k, top, soft) end
      top = top + 20 * k
      for i, row in ipairs(rows) do
        if i == note.pick then
          love.graphics.setColor(1, 1, 1, 0.13)
          love.graphics.rectangle('fill', x + 5 * k, top, w - 10 * k, 22 * k, 5 * k)
        end
        say(2, row[1], x + 12 * k, top + 2 * k, i == note.pick and ink or soft)
        for j = 1, #row - 1 do
          local at, p = x + (200 + 97 * (j - 1)) * k, row[j + 1]
          love.graphics.setColor(TINT[j])
          love.graphics.rectangle('fill', at, top + 6 * k, math.max(46 * p, 1.5) * k, 10 * k, 2 * k)
          say(2, string.format('%d%%', math.floor(100 * p + 0.5)), at + (math.max(46 * p, 1.5) + 6) * k, top + 2 * k, i == note.pick and ink or soft)
        end
        top = top + 24 * k
      end
    end
    if lines > 0 then say(2, below, x + 12 * k, top + 1 * k, { 1, .84, .35 }, 'left', w - 24 * k) end
  end

  function M.draw()
    if not (note or M.title) or G.STAGE ~= G.STAGES.RUN then return end
    love.graphics.push('all')
    love.graphics.reset()
    panel()
    love.graphics.pop()
  end

  -- While skipping, the window shows a single line
  function M.cover()
    fonts = fonts or { love.graphics.newFont('resources/fonts/NotoSansSC-Bold.ttf', 15), love.graphics.newFont('resources/fonts/NotoSansSC-Bold.ttf', 13) }
    love.graphics.push('all')
    love.graphics.reset()
    love.graphics.clear(0.05, 0.07, 0.08)
    love.graphics.setFont(fonts[1])
    local now = G.GAME and G.GAME.round_resets and G.GAME.round_resets.ante or 1
    love.graphics.printf(string.format('Skipping ahead to Ante %d, now at Ante %d', from, now), 0, love.graphics.getHeight() / 2, love.graphics.getWidth(), 'center')
    love.graphics.pop()
  end

  -- Notes when each sound was played, to check whether the film's sound matches the picture
  local heard, play_original = {}, play_sound
  function play_sound(code, per, vol)
    if began then heard[#heard + 1] = string.format('%d %.3f %s %.3f %.3f', game, love.timer.getTime() - began, tostring(code), per or 1, vol or 1) end
    return play_original(code, per, vol)
  end

  -- Saves pictures: several threads turn them into images, renamed when complete, so the reader only sees finished files
  local encoder = [[
    require 'love.image'
    local jobs = love.thread.getChannel('film')
    while true do
      local job = jobs:demand()
      if job == 'stop' then return end
      local data = job[2]:encode('png')
      local f = io.open(job[1] .. '.part', 'wb')
      f:write(data:getString()); f:close(); os.rename(job[1] .. '.part', job[1])
      job[2]:release(); data:release()
    end]]
  local threads = {}
  function M.film()
    if rate == 0 or game == 0 then return end
    if #threads == 0 then for i = 1, 8 do threads[i] = love.thread.newThread(encoder); threads[i]:start() end end
    local now, name = love.timer.getTime(), string.format('%s\\film\\%s-%02d', folder, window, game)
    if not began then -- the time at which this file is written is the start of the film, used to line up the sound
      began = now
      assert(io.open(name .. '.start', 'w')):close()
    end
    local due = math.floor((now - began) * rate) + 1 -- numbered by the clock; film.py fills missing ones with the picture before
    if due <= shot or jobs:getCount() > 24 then return end
    shot = due
    local path = string.format('%s_%06d.png', name, shot)
    love.graphics.captureScreenshot(function(image) jobs:push { path, image } end)
  end
  function M.finish()
    if #threads == 0 then return end
    local f = assert(io.open(string.format('%s\\sounds_%s.txt', folder, window), 'w')); f:write(table.concat(heard, '\n'), '\n'); f:close()
    for _ = 1, #threads do jobs:push('stop') end
    for _, t in ipairs(threads) do t:wait() end
  end

  function M.window()
    G.SETTINGS.reduced_motion, G.SETTINGS.screenshake = true, 0
    G.SETTINGS.GRAPHICS.crt, G.SETTINGS.GRAPHICS.bloom = 0, 0
    love.window.updateMode(1280, 720, { fullscreen = false, vsync = 1, resizable = true })
    love.window.setPosition(30 + 70 * tonumber(window), 40 + 50 * tonumber(window)) -- the windows are shifted so that every title bar can be seen
    love.resize(love.graphics.getWidth(), love.graphics.getHeight())
    skip(from > 0)
  end
  return M
end
