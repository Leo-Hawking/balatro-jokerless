-- Compact JSON encoder and decoder. Object keys are sorted, and numbers survive without loss.
local M = {}
M.null = setmetatable({}, { __tostring = function() return 'null' end })
local list_mt = {}
function M.list(t) return setmetatable(t or {}, list_mt) end

local function number(n)
  if n ~= n then return '"nan"' end
  if n == math.huge then return '"inf"' elseif n == -math.huge then return '"-inf"' end
  if n % 1 == 0 and math.abs(n) < 1e15 then return string.format('%d', n) end
  return string.format('%.17g', n)
end
local function quote(s)
  return '"' .. s:gsub('[%c"\\]', function(c) return string.format('\\u%04x', c:byte()) end) .. '"'
end
function M.encode(v)
  local kind = type(v)
  if v == nil or v == M.null then return 'null' end
  if kind == 'number' then return number(v) end
  if kind == 'boolean' then return tostring(v) end
  if kind == 'string' then return quote(v) end
  if kind ~= 'table' then return quote('<' .. kind .. '>') end
  local parts = {}
  if #v > 0 or getmetatable(v) == list_mt then
    for i = 1, #v do parts[i] = M.encode(v[i]) end
    return '[' .. table.concat(parts, ',') .. ']'
  end
  local keys = {}
  for k in next, v do keys[#keys + 1] = tostring(k) end
  table.sort(keys)
  for i, k in ipairs(keys) do
    local x = v[k]
    if x == nil then x = v[tonumber(k)] end
    parts[i] = quote(k) .. ':' .. M.encode(x)
  end
  return '{' .. table.concat(parts, ',') .. '}'
end

local escapes = { b = '\b', f = '\f', n = '\n', r = '\r', t = '\t' }
function M.decode(s)
  local pos = 1
  local value
  local function skip() pos = s:find('%S', pos) or #s + 1 end
  local function fail(what) error('JSON character ' .. pos .. ': ' .. what, 0) end
  local function str()
    local out = {}
    pos = pos + 1
    while true do
      local a, b = s:find('^[^"\\]+', pos)
      if a then out[#out + 1] = s:sub(a, b); pos = b + 1 end
      local c = s:sub(pos, pos)
      if c == '"' then pos = pos + 1; return table.concat(out) end
      if c ~= '\\' then fail('the string does not end') end
      local e = s:sub(pos + 1, pos + 1)
      if e == 'u' then
        local code = tonumber(s:sub(pos + 2, pos + 5), 16)
        if not code or code > 127 then fail('only ASCII \\u escapes are supported') end
        out[#out + 1] = string.char(code); pos = pos + 6
      else
        out[#out + 1] = escapes[e] or e; pos = pos + 2
      end
    end
  end
  function value()
    skip()
    local c = s:sub(pos, pos)
    if c == '"' then return str() end
    if c == '{' or c == '[' then
      local object, close = c == '{', c == '{' and '}' or ']'
      local t = object and {} or M.list()
      pos = pos + 1; skip()
      if s:sub(pos, pos) == close then pos = pos + 1; return t end
      while true do
        if object then
          skip(); if s:sub(pos, pos) ~= '"' then fail('a key is missing') end
          local k = str(); skip()
          if s:sub(pos, pos) ~= ':' then fail('a colon is missing') end
          pos = pos + 1; t[k] = value()
        else t[#t + 1] = value() end
        skip()
        local d = s:sub(pos, pos); pos = pos + 1
        if d == close then return t elseif d ~= ',' then fail('a comma is missing') end
      end
    end
    for word, v in next, { ['true'] = true, ['false'] = false } do
      if s:sub(pos, pos + #word - 1) == word then pos = pos + #word; return v end
    end
    if s:sub(pos, pos + 3) == 'null' then pos = pos + 4; return nil end
    local a, b = s:find('^-?[%d.eE+-]+', pos)
    local n = a and tonumber(s:sub(a, b))
    if not n then fail('not recognized') end
    pos = b + 1
    return n
  end
  local v = value(); skip()
  if pos <= #s then fail('unexpected text at the end') end
  return v
end
return M
