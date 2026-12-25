-- 用原版函数生成随机数对照数据。用法：luajit rng_dump.lua <原版源码目录> <每个种子的轮数>
-- 从标准输入逐行读种子，每轮输出：seed 值、roll、pick(52)、52 张洗牌。
local src, rounds = arg[1], tonumber(arg[2])
package.path = src .. '/?.lua;' .. package.path
require 'functions/misc_functions'

for seed in io.lines() do
  G = { GAME = { pseudorandom = { seed = seed, hashed_seed = pseudohash(seed) } } }
  for _ = 1, rounds do
    local value = pseudoseed('cdt1')
    local roll = pseudorandom('lucky_mult')
    local pick = pseudorandom('erratic', 1, 52)
    local cards = {}
    for i = 1, 52 do cards[i] = { sort_id = i } end
    pseudoshuffle(cards, pseudoseed('nr1'))
    for i = 1, 52 do cards[i] = cards[i].sort_id end
    io.write(string.format('%.17g %.17g %d %s\n', value, roll, pick, table.concat(cards, ',')))
  end
end
