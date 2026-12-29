# 由 run.sh 调用：用隔离的目录同时启动几份游戏副本，等它们结束。
param($Dir, $Jobs, $Minutes, $Show = "0", $Speed = "2", $Film = "0", $From = "0")
$ErrorActionPreference = 'Stop'
$env:APPDATA = "$Dir\save"        # 存档写在副本自己的目录里
$env:LOVELY_MOD_DIR = "$Dir\mods"
$env:PROBE_DIR = "$Dir\io"
$env:PROBE_SHOW = $Show             # 1 是慢慢打给人看，见 show.lua
$env:PROBE_SPEED = $Speed
$env:PROBE_FILM = $Film
$env:PROBE_FROM = $From
$running = @()
foreach ($job in 0..($Jobs - 1)) {
  $env:PROBE_JOB = "$job"
  $running += Start-Process -FilePath "$Dir\game\BalatroProbe.exe" -WorkingDirectory "$Dir\game" -ArgumentList '--disable-console' -PassThru
  if ($Film -ne "0" -and $job -eq 0) { # 录第一个窗口的声音，游戏退出时自己结束
    $ear = Start-Process powershell -WindowStyle Hidden -PassThru -RedirectStandardError "$Dir\io\sound_error.txt" -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$Dir\sound.ps1`"", '-Id', $running[0].Id, '-Out', "`"$Dir\io\sound.wav`""
  }
  Start-Sleep 2
}
$limit = (Get-Date).AddMinutes([int]$Minutes)
foreach ($p in $running) {
  $left = [int]($limit - (Get-Date)).TotalMilliseconds
  if (-not $p.WaitForExit([Math]::Max($left, 1))) { "timeout, killing own process $($p.Id)"; $p.Kill() }
}
if ($ear) {
  if (-not $ear.WaitForExit(20000)) { "recorder did not stop, killing own process $($ear.Id)"; $ear.Kill() }
  Get-Content "$Dir\io\sound_error.txt" | Select-Object -First 5
}
