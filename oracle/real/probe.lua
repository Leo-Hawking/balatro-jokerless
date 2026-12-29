-- 真机抽查 mod（PLAN 8.3 节）：用指定种子和目标分系数开无小丑，按文件执行动作，每步写一次状态。
-- 由 lovely 接在 main.lua 后面运行。只在 oracle/real/run.sh 建的游戏副本里用，见 oracle/README.md。
-- 环境变量 PROBE_SHOW 是 1 时慢慢打给人看，见 show.lua；动作和结果不变。
do
  local json, folder = require 'json', os.getenv('PROBE_DIR')
  local job = os.getenv('PROBE_JOB')
  local log = assert(io.open(folder .. '\\log_' .. job .. '.jsonl', 'w'))
  local function write(t) log:write(json.encode(t), '\n'); log:flush() end

  -- 副本里没有 Steam 的 DLL。给一个空模块，保证不会碰到成就和云存档
  package.preload.luasteam = function() return { init = function() return true end, shutdown = function() end } end

  -- 玩家的鼠标键盘不影响测试
  for _, name in ipairs { 'mousepressed', 'mousereleased', 'mousemoved', 'keypressed', 'keyreleased', 'wheelmoved',
    'gamepadpressed', 'gamepadreleased', 'gamepadaxis' } do
    if love[name] then love[name] = function() end end
  end

  G.SETTINGS.tutorial_complete, G.SETTINGS.tutorial_progress = true, nil
  G.SETTINGS.crashreports = false
  local show = os.getenv('PROBE_SHOW') == '1' and require 'show' (folder) or nil
  G.SETTINGS.GAMESPEED = show and show.speed or 4 -- 4 是游戏自带的最高速度
  if show then G.SETTINGS.language = 'zh_CN' end
  G.SETTINGS.SOUND.volume = 0 -- 打给人看时，第一个窗口由 show.lua 打开声音
  G.SETTINGS.WINDOW.screenmode, G.SETTINGS.WINDOW.vsync = 'Windowed', 0

  local api, dollars_ready, resume
  local load_original = love.load
  function love.load(...)
    load_original(...)
    if show then show.window() end
    G.STEAM = nil
    for _, set in ipairs { G.P_CENTERS, G.P_TAGS, G.P_BLINDS, G.P_SEALS } do -- 内容全部解锁
      for _, v in pairs(set) do v.unlocked, v.discovered, v.alerted = true, true, true end
    end
    G.P_LOCKED = {}
    api = require 'game_api' (json.list, pairs)

    -- 结算明细的最后一行写好以后才能领钱
    local row = add_round_eval_row
    function add_round_eval_row(config)
      row(config)
      if config.name == 'bottom' then
        G.E_MANAGER:add_event(Event { func = function() dollars_ready = true; return true end })
      end
    end
    -- 背景旋转动画的事件永远不会结束，等待时不算它
    local start_run = G.start_run
    function G:start_run(args)
      start_run(self, args)
      for _, e in ipairs(G.E_MANAGER.queues.base) do
        if e.trigger == 'immediate' and not e.blocking and not e.blockable then e.background = true end
      end
      G.GAME.starting_params.ante_scaling = args.score_scale
      G.GAME.probe_run = args.probe_run
    end
  end

  local function wait_until(what, limit, ready)
    local start, quiet = love.timer.getTime(), 0
    while quiet < 5 do -- 连续 5 帧都稳定才算
      coroutine.yield()
      quiet = ready() and quiet + 1 or 0
      if love.timer.getTime() - start > limit then
        error('等不到' .. what .. '：STATE=' .. tostring(G.STATE) .. ' 原因=' .. tostring(api.busy()), 0)
      end
    end
  end
  local function settle()
    wait_until('稳定状态', 180, function()
      if api.outcome() then return true end
      if api.busy() then return false end
      if G.STATE == G.STATES.ROUND_EVAL and G.round_eval and dollars_ready then
        dollars_ready = nil
        G.FUNCS.cash_out({ config = {} })
      end
      return api.decision[G.STATE]
    end)
  end

  local challenge
  local function run()
    wait_until('主菜单', 120, function() return G.STATE == G.STATES.MENU and G.MAIN_MENU_UI end)
    for _, v in ipairs(G.CHALLENGES) do if v.id == 'c_jokerless_1' then challenge = v end end
    local count = 0
    for line in io.lines(folder .. '\\plan_' .. job .. '.jsonl') do
      local m, before = json.decode(line), love.timer.getTime()
      if show then show.before(m) end
      if m.cmd == 'start' then
        count, dollars_ready = count + 1, nil
        G.FUNCS.start_run(nil, { stake = 1, seed = m.seed, challenge = challenge, score_scale = m.score_scale, probe_run = count })
        wait_until('开局', 60, function() return G.GAME and G.GAME.probe_run == count end)
      else
        api.actions[m.action](m)
      end
      settle()
      write { ok = true, seconds = love.timer.getTime() - before, state = api.dump() }
      if show and api.outcome() then show.over() end
    end
    if show then show.finish() end
    write { done = true, version = G.VERSION, fps = love.timer.getFPS(), speed = G.SETTINGS.GAMESPEED }
  end

  local update_original = love.update
  local function tick(dt)
    update_original(dt)
    resume = resume or coroutine.create(run)
    if coroutine.status(resume) == 'dead' then return end
    local ok, why = coroutine.resume(resume)
    if not ok then write { ok = false, error = type(why) == 'table' and json.encode(why) or tostring(why) } end
    if coroutine.status(resume) == 'dead' then love.event.quit() end
  end
  function love.update(dt)
    tick(dt)
    if show then show.rush(tick) end
  end
  if show then
    local draw_original = love.draw
    function love.draw()
      if show.skipping then return show.cover() end
      draw_original(); show.draw(); show.film()
    end
  end
  function love.errorhandler(why)
    write { ok = false, error = debug.traceback(tostring(why)) }
    return function() return 1 end
  end
end
