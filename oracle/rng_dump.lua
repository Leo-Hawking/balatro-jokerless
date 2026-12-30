-- Generates reference random numbers with the original functions.
-- Linux: luajit rng_dump.lua <original source folder> <input> <output>; Windows DLL: see win/run.sh.
-- The first input line is the number of rounds per seed, followed by one seed per line. Every round prints: the value of seed, roll, pick(52) and a shuffle of 52 cards.
SRC, IN, OUT = SRC or arg[1], IN or arg[2], OUT or arg[3]
package.path = SRC .. '/?.lua;' .. package.path
require 'functions/misc_functions'

local input, output = assert(io.open(IN)), assert(io.open(OUT, 'w'))
local rounds = tonumber(input:read('*l'))
for seed in input:lines() do
  G = { GAME = { pseudorandom = { seed = seed, hashed_seed = pseudohash(seed) } } }
  for _ = 1, rounds do
    local value = pseudoseed('cdt1')
    local roll = pseudorandom('lucky_mult')
    local pick = pseudorandom('erratic', 1, 52)
    local cards = {}
    for i = 1, 52 do cards[i] = { sort_id = i } end
    pseudoshuffle(cards, pseudoseed('nr1'))
    for i = 1, 52 do cards[i] = cards[i].sort_id end
    output:write(string.format('%.17g %.17g %d %s\n', value, roll, pick, table.concat(cards, ',')))
  end
end
output:close()
