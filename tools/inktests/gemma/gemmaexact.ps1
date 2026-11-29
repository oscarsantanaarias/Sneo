$tree = "F:\AI Projects\MiMotor"
$here = "$tree\tools\inktests"
$exe = "$tree\build\master_ink.exe"
$models = @(
  @{tag = "26b"; path = "C:\Users\smirna\.ollama\models\blobs\sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"; arms = @("", "", "rows", "gemmaExperts", "gemmaFew")},
  @{tag = "31b"; path = "C:\Users\smirna\.ollama\models\blobs\sha256-cd20f2b3f2e30239023189c04e65754b0cc7c38959665ac727461ee470df16cf"; arms = @("", "", "rows", "gemmaFew")}
)
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { ($_.Path -match '[\/]sneo\.exe$' -and $_.Path -notlike 'F:\Sneo\*') -or ($_.Path -match '[\/]master\.exe$') -or $_.Path -match 'Strata' })
if ($busy) { "no pruebo, esta corriendo: $(($busy | ForEach-Object { $_.Path }) -join ', ')"; exit 1 }
$pool = "$here\logs\poolexact.json"
$cfg = [ordered]@{acceptRequests = $false; vision = $false; secondGpu = $false; helperGpu = -1; context = 16384; speculate = $false; fastRouting = $true; foresee = $false; holdRam = $true; ramWhole = $false; pinShare = 90; pinGb = 0; cpuPlan = "all"; warmShare = 2; copyReach = 0; draftSure = 0.6}
($cfg | ConvertTo-Json -Compress) | Set-Content -Encoding ascii $pool
$port = 8100
foreach ($m in $models) {
  "######## $($m.tag) sin especulacion (1 fila por pasada)"
  foreach ($arm in $m.arms) {
    $log = "$here\logs\exact.log"
    if (Test-Path $log) { Remove-Item $log -Force }
    $env:CUDA_VISIBLE_DEVICES = "GPU-486c00fa-7213-019b-2a6e-6f2dd91f1f4d"
    if ($arm) { $env:SNEO_DUP = $arm }
    $p = Start-Process -FilePath $exe -ArgumentList @("$port", "-", "-", "`"$tree\modelos`"", "`"$($m.path)`"", "--pool", "`"$pool`"") -WorkingDirectory $tree -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
    Remove-Item Env:CUDA_VISIBLE_DEVICES
    if ($arm) { Remove-Item Env:SNEO_DUP }
    $ready = $false
    for ($i = 0; $i -lt 200; $i++) {
      Start-Sleep 2
      if ($p.HasExited) { break }
      try { $state = Invoke-RestMethod -TimeoutSec 5 "http://127.0.0.1:$port/api/models" } catch { continue }
      if ($state.problem) { "  $arm PROBLEMA $($state.problem)"; break }
      if ($state.ready) { $ready = $true; break }
    }
    if ($ready) {
      $out = (& node "$here\sweepask.mjs" $port) -join ' '
      $lines = @(Get-Content $log | Select-String "^generated" | ForEach-Object { $_.Line })
      if ($lines.Count -ge 2) {
        $last = $lines[-1]
        $toks = [double][regex]::Match($last, '\(([\d\.]+) tok/s\)').Groups[1].Value
        "  {0,-14} {1,7:N2} tok/s   {2,6:N3} ms/token   salida {3}" -f $(if ($arm) { $arm } else { "nada" }), $toks, (1000 / $toks), $out
      }
    }
    if (-not $p.HasExited) { Get-Process -Id $p.Id -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force -Confirm:$false }
    Start-Sleep 3
    $port++
  }
}
