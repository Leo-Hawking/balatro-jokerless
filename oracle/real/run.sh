#!/bin/bash
# 真机抽查。用法：run.sh <winmm.dll（lovely 0.10.0）> <动作和日志目录> <进程数> [最长分钟数] [show]
# 最后写 show 就慢慢打给人看，第一个窗口有声音（见 show.lua）：SPEED 是游戏速度，默认 2，最高 4；FROM 是从第几底注开始看，前面快进。
# FILM 是每秒存几张画面，默认 0 不录；录的话 FFMPEG 要指向 ffmpeg，第一个窗口连声音一起录，别的程序的声音不录。
# 目录里要有 balatro-diff --probe-plan 写的 plan_*.jsonl；日志 log_*.jsonl 也写回这里。
# 只在 Windows 临时目录里的游戏副本上运行：不改 Steam 里的游戏，不碰存档，不连 Steam。
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
game=${BALATRO_DIR:-/mnt/d/SteamLibrary/steamapps/common/Balatro}
power=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
temp=$(cd /mnt/c && "$power" -NoProfile -Command '[IO.Path]::GetTempPath()' | tr -d '\r')
base="$(wslpath "$temp")/balatro-rl-probe"

(cd "$game" && sha256sum -c "$root/vendor/Balatro.exe.sha256")
trap 'if [ -n "${maker:-}" ]; then kill "$maker" 2>/dev/null || true; fi; rm -rf "${base:?}"' EXIT # 里面有游戏副本，出错也要删
rm -rf "${base:?}"
mkdir -p "$base"/{game,save,io/film,mods/probe}
cp "$game/Balatro.exe" "$base/game/BalatroProbe.exe" # 换名字，存档目录也跟着不同
for f in OpenAL32 SDL2 https love lua51 mpg123 msvcp120 msvcr120; do cp "$game/$f.dll" "$base/game/"; done
cp "$1" "$base/game/winmm.dll"
cp "$root"/oracle/real/{probe.lua,show.lua,lovely.toml} "$root"/oracle/lib/{json,game_api}.lua "$base/mods/probe/"
cp "$2"/plan_*.jsonl "$base/io/"
cp "$root"/oracle/real/{run,sound}.ps1 "$base/"

show=0; film=0
if [ "${5:-}" = show ]; then show=1; film=${FILM:-0}; fi
if [ "$film" != 0 ]; then # 边打边拼录像，拼过的画面随手删掉
  python3 "$root/oracle/real/film.py" "$base/io/film" "$2" "$film" "${FFMPEG:?录像要用 ffmpeg}" &
  maker=$!
fi
"$power" -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$base/run.ps1")" \
  -Dir "$(wslpath -w "$base")" -Jobs "$3" -Minutes "${4:-60}" -Show "$show" -Speed "${SPEED:-2}" -Film "$film" -From "${FROM:-0}"
if [ "$film" != 0 ]; then touch "$base/io/film/end"; wait "$maker"; fi
cp "$base"/io/log_*.jsonl "$2/"
if [ "$film" != 0 ]; then cp "$base"/io/sounds_*.txt "$base"/io/sound.json "$2/" || echo "没有录到声音"; fi # 核对声音和画面对不对得上时用
