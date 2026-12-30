#!/bin/bash
# Checks in the real game. Usage: run.sh <winmm.dll (lovely 0.10.0)> <folder of plans and logs> <processes> [minutes at most] [show]
# With show at the end it plays slowly for a viewer, and the first window has sound (see show.lua). SPEED is the game speed, 2 by default and 4 at most; FROM is the Ante at which to start watching, everything before it is skipped quickly; GAME_LANGUAGE is the language of the game, en-us by default.
# FILM is the number of pictures saved per second, 0 (no film) by default. FFMPEG must then point to ffmpeg. The first window is recorded with its sound; the sound of other programs is not.
# The folder must hold the plan_*.jsonl files written by balatro-diff --probe-plan; the logs log_*.jsonl are written there too.
# It only runs a copy of the game in the Windows temp folder: the game in Steam, its saves and Steam itself are never touched.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
game=${BALATRO_DIR:-/mnt/d/SteamLibrary/steamapps/common/Balatro}
power=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
temp=$(cd /mnt/c && "$power" -NoProfile -Command '[IO.Path]::GetTempPath()' | tr -d '\r')
base="$(wslpath "$temp")/balatro-jokerless-probe"

(cd "$game" && sha256sum -c "$root/vendor/Balatro.exe.sha256")
trap 'if [ -n "${maker:-}" ]; then kill "$maker" 2>/dev/null || true; fi; rm -rf "${base:?}"' EXIT # it holds a copy of the game, so delete it even after an error
rm -rf "${base:?}"
mkdir -p "$base"/{game,save,io/film,mods/probe}
cp "$game/Balatro.exe" "$base/game/BalatroProbe.exe" # another name also means another save folder
for f in OpenAL32 SDL2 https love lua51 mpg123 msvcp120 msvcr120; do cp "$game/$f.dll" "$base/game/"; done
cp "$1" "$base/game/winmm.dll"
cp "$root"/oracle/real/{probe.lua,show.lua,lovely.toml} "$root"/oracle/lib/{json,game_api}.lua "$base/mods/probe/"
cp "$2"/plan_*.jsonl "$base/io/"
cp "$root"/oracle/real/{run,sound}.ps1 "$base/"

show=0; film=0
if [ "${5:-}" = show ]; then show=1; film=${FILM:-0}; fi
if [ "$film" != 0 ]; then # make the film while playing and delete each picture once it is used
  python3 "$root/oracle/real/film.py" "$base/io/film" "$2" "$film" "${FFMPEG:?filming needs ffmpeg}" &
  maker=$!
fi
"$power" -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$base/run.ps1")" \
  -Dir "$(wslpath -w "$base")" -Jobs "$3" -Minutes "${4:-60}" -Show "$show" -Speed "${SPEED:-2}" -Film "$film" -From "${FROM:-0}" -Language "${GAME_LANGUAGE:-en-us}"
if [ "$film" != 0 ]; then touch "$base/io/film/end"; wait "$maker"; fi
cp "$base"/io/log_*.jsonl "$2/"
if [ "$film" != 0 ]; then cp "$base"/io/sounds_*.txt "$base"/io/sound.json "$2/" || echo "no sound was recorded"; fi # to check whether sound and picture match
