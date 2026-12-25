# 由 run.sh 调用：用隔离的目录同时启动几份游戏副本，等它们结束。
param($Dir, $Jobs, $Minutes)
$ErrorActionPreference = 'Stop'
$env:APPDATA = "$Dir\save"        # 存档写在副本自己的目录里
$env:LOVELY_MOD_DIR = "$Dir\mods"
$env:PROBE_DIR = "$Dir\io"
$running = @()
foreach ($job in 0..($Jobs - 1)) {
  $env:PROBE_JOB = "$job"
  $running += Start-Process -FilePath "$Dir\game\BalatroProbe.exe" -WorkingDirectory "$Dir\game" -ArgumentList '--disable-console' -PassThru
  Start-Sleep 2
}
$limit = (Get-Date).AddMinutes([int]$Minutes)
foreach ($p in $running) {
  $left = [int]($limit - (Get-Date)).TotalMilliseconds
  if (-not $p.WaitForExit([Math]::Max($left, 1))) { "timeout, killing own process $($p.Id)"; $p.Kill() }
}
