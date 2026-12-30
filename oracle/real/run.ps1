# Called by run.sh: starts several copies of the game with separate folders at the same time and waits for them to end.
param($Dir, $Jobs, $Minutes, $Show = "0", $Speed = "2", $Film = "0", $From = "0", $Language = "en-us")
$ErrorActionPreference = 'Stop'
$env:APPDATA = "$Dir\save"        # saves go into a folder of the copy
$env:LOVELY_MOD_DIR = "$Dir\mods"
$env:PROBE_DIR = "$Dir\io"
$env:PROBE_SHOW = $Show             # 1 plays slowly for a viewer, see show.lua
$env:PROBE_SPEED = $Speed
$env:PROBE_FILM = $Film
$env:PROBE_FROM = $From
$env:PROBE_LANGUAGE = $Language
$running = @()
foreach ($job in 0..($Jobs - 1)) {
  $env:PROBE_JOB = "$job"
  $running += Start-Process -FilePath "$Dir\game\BalatroProbe.exe" -WorkingDirectory "$Dir\game" -ArgumentList '--disable-console' -PassThru
  if ($Film -ne "0" -and $job -eq 0) { # record the sound of the first window; it ends by itself when the game closes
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
