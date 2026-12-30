-- An empty LÖVE: no graphics, sound, threads or saves; the driver moves the clock.
return function(src)
  local clock = { now = 0 }
  local function nothing() end
  local function module(t) return setmetatable(t or {}, { __index = function() return nothing end }) end

  local font = { getWidth = function(_, s) return 10 * #tostring(s) end, getHeight = function() return 20 end }
  local function drawable()
    return module { getWidth = function() return 100 end, getHeight = function() return 100 end,
      getDimensions = function() return 100, 100 end }
  end
  local function read(path)
    local f = io.open(src .. '/' .. path, 'rb')
    if not f then return nil end
    local s = f:read('*a'); f:close()
    return s
  end
  local channel = module { pop = nothing, push = nothing }

  love = module {
    system = module { getOS = function() return 'Linux' end },
    timer = module { getTime = function() return clock.now end, step = function() return 0 end, getFPS = function() return 60 end },
    window = module {
      getDisplayCount = function() return 1 end, getMode = function() return 1280, 720, {} end,
      getDesktopDimensions = function() return 1280, 720 end,
      getFullscreenModes = function() return { { width = 1280, height = 720 } } end,
      toPixels = function(x) return x end, isOpen = function() return true end,
    },
    graphics = module {
      getWidth = function() return 1280 end, getHeight = function() return 720 end, isActive = function() return false end,
      newImage = drawable, newCanvas = drawable, newVideo = drawable, newShader = drawable, newQuad = drawable,
      newText = drawable, newFont = function() return font end, setNewFont = function() return font end,
    },
    filesystem = module {
      read = read,
      getInfo = function(path)
        local f = io.open(src .. '/' .. path, 'rb')
        if f then f:close(); return { type = 'file' } end
      end,
      getDirectoryItems = function() return {} end,
    },
    thread = module { newThread = function() return module() end, getChannel = function() return channel end },
    mouse = module { getPosition = function() return 0, 0 end, isVisible = function() return false end },
    joystick = module { getJoysticks = function() return {} end },
    touch = module { getTouches = function() return {} end },
    keyboard = module(), audio = module(), event = module(), data = module(), arg = module(),
    handlers = {},
  }
  return clock
end
