-- 记录游戏自带 LuaJIT 2.0.5 用 pairs 遍历 G.GAME.hands 的顺序（见 docs/MECHANICS.md 第 19 条）。
-- 用法：oracle/win/run.sh oracle/win/hand_order.lua /dev/null tables/hand_pairs_order.json
function localize() return '' end
function HEX() return {} end
function get_starting_params() return {} end
Object = { extend = function() local c = {}; c.__index = c; return c end }
G = { P_BLINDS = {} }
local source = assert(io.open(SRC .. '/game.lua', 'rb'))
assert(loadstring(source:read('*a'), '@game.lua'))()
source:close()

local keys = {}
for k in pairs(Game.init_game_object({}).hands) do keys[#keys + 1] = '  "' .. k .. '"' end
local output = assert(io.open(OUT, 'wb'))
output:write('[\n', table.concat(keys, ',\n'), '\n]\n')
output:close()
