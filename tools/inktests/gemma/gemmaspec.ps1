$tree = "F:\AI Projects\MiMotor"
$here = "$tree\tools\inktests"
$exe = "$tree\build\master_ink.exe"
$models = @(
  @{tag = "31b"; path = "C:\Users\smirna\.ollama\models\blobs\sha256-cd20f2b3f2e30239023189c04e65754b0cc7c38959665ac727461ee470df16cf"},
  @{tag = "26b"; path = "C:\Users\smirna\.ollama\models\blobs\sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"}
)
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { ($_.Path -match '[\/]sneo\.exe$' -and $_.Path -notlike 'F:\Sneo\*') -or ($_.Path -match '[\/]master\.exe$') -or $_.Path -match 'Strata' })
if ($busy) { "no pruebo, esta corriendo: $(($busy | ForEach-Object { $_.Path }) -join ', ')"; exit 1 }
$arms = @(
  @{len = 16; sure = 0.6}, @{len = 16; sure = 0.6},
  @{len = 4; sure = 0.6}, @{len = 6; sure = 0.6}, @{len = 3; sure = 0.6}, @{len = 2; sure = 0.6},
  @{len = 16; sure = 0.3}, @{len = 16; sure = 0.45}, @{len = 16; sure = 0.75}, @{len = 16; sure = 0.9},
  @{len = 4; sure = 0.45}, @{len = 4; sure = 0.3}, @{len = 6; sure = 0.45}
)
$pool = "$here\logs\poolspec.json"
$port = 8130
foreach ($m in $models) {
  "######## $($m.tag)"
  foreach ($arm in $arms) {
    $cfg = [ordered]@{acceptRequests = $false; vision = $false; secondGpu = $false; helperGpu = -1; context = 16384; speculate = $true; fastRouting = $true; foresee = $false; holdRam = $true; ramWhole = $false; pinShare = 90; pinGb = 0; cpuPlan = "all"; warmShare = 2; draftLength = $arm.len; copyReach = 32; draftSure = $arm.sure}
    ($cfg | ConvertTo-Json -Compress) | Set-Content -Encoding ascii $pool
    $log = "$here\logs\spec.log"
    if (Test-Path $log) { Remove-Item $log -Force }
    $env:CUDA_VISIBLE_DEVICES = "GPU-486c00fa-7213-019b-2a6e-6f2dd91f1f4d"
    $p = Start-Process -FilePath $exe -ArgumentList @("$port", "-", "-", "`"$tree\modelos`"", "`"$($m.path)`"", "--pool", "`"$pool`"") -WorkingDirectory $tree -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
    Remove-Item Env:CUDA_VISIBLE_DEVICES
    $ready = $false
    for ($i = 0; $i -lt 200; $i++) {
      Start-Sleep 2
      if ($p.HasExited) { break }
      try { $state = Invoke-RestMethod -TimeoutSec 5 "http://127.0.0.1:$port/api/models" } catch { continue }
      if ($state.problem) { "  len $($arm.len) sure $($arm.sure) PROBLEMA $($state.problem)"; break }
      if ($state.ready) { $ready = $true; break }
    }
    if ($ready) {
      & node "$here\sweepask.mjs" $port | Out-Null
      $lines = @(Get-Content $log | Select-String "^generated" | ForEach-Object { $_.Line })
      if ($lines.Count -ge 2) {
        $last = $lines[-1]
        $toks = [double][regex]::Match($last, '\(([\d\.]+) tok/s\)').Groups[1].Value
        $count = [int][regex]::Match($last, '^generated (\d+)').Groups[1].Value
        $kept = [int][regex]::Match($last, 'drafts kept (\d+) of').Groups[1].Value
        $prop = [int][regex]::Match($last, 'drafts kept \d+ of (\d+)').Groups[1].Value
        $passes = [Math]::Max(1, $count - $kept)
        "  len {0,2} sure {1,-5} {2,7:N2} tok/s   {3,4:N2} tokens por pasada   aceptados {4,3:N0}%   ({5} tokens)" -f $arm.len, $arm.sure, $toks, ([double]$count / $passes), $(if ($prop -gt 0) { 100.0 * $kept / $prop } else { 0 }), $count
      }
    }
    if (-not $p.HasExited) { Get-Process -Id $p.Id -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force -Confirm:$false }
    Start-Sleep 3
    $port++
  }
}
