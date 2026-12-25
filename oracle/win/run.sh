#!/bin/bash
# 用法：run.sh <脚本.lua> <输入文件> <输出文件>。需要 WSL2；游戏目录可用 BALATRO_DIR 指定。
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
dir=${BALATRO_DIR:-/mnt/d/SteamLibrary/steamapps/common/Balatro}
: > "$3"
exec /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File "$(wslpath -w "$root/oracle/win/run.ps1")" -Dll "$(wslpath -w "$dir/lua51.dll")" \
  -Script "$(wslpath -w "$1")" -Src "$(wslpath -w "$root/vendor/balatro_src")" \
  -In "$(wslpath -w "$2")" -Out "$(wslpath -w "$3")"
