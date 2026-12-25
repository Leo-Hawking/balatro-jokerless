#!/bin/bash
# 真机抽查。用法：run.sh <winmm.dll（lovely 0.10.0）> <动作和日志目录> <进程数> [最长分钟数]
# 目录里要有 balatro-diff --probe-plan 写的 plan_*.jsonl；日志 log_*.jsonl 也写回这里。
# 只在 Windows 临时目录里的游戏副本上运行：不改 Steam 里的游戏，不碰存档，不连 Steam。
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
game=${BALATRO_DIR:-/mnt/d/SteamLibrary/steamapps/common/Balatro}
power=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
temp=$(cd /mnt/c && "$power" -NoProfile -Command '[IO.Path]::GetTempPath()' | tr -d '\r')
base="$(wslpath "$temp")/balatro-rl-probe"

(cd "$game" && sha256sum -c "$root/vendor/Balatro.exe.sha256")
trap 'rm -rf "${base:?}"' EXIT # 里面有游戏副本，出错也要删
rm -rf "${base:?}"
mkdir -p "$base"/{game,save,io,mods/probe}
cp "$game/Balatro.exe" "$base/game/BalatroProbe.exe" # 换名字，存档目录也跟着不同
for f in OpenAL32 SDL2 https love lua51 mpg123 msvcp120 msvcr120; do cp "$game/$f.dll" "$base/game/"; done
cp "$1" "$base/game/winmm.dll"
cp "$root"/oracle/real/{probe.lua,lovely.toml} "$root"/oracle/lib/{json,game_api}.lua "$base/mods/probe/"
cp "$2"/plan_*.jsonl "$base/io/"
cp "$root/oracle/real/run.ps1" "$base/"

"$power" -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$base/run.ps1")" \
  -Dir "$(wslpath -w "$base")" -Jobs "$3" -Minutes "${4:-60}"
cp "$base"/io/log_*.jsonl "$2/"
