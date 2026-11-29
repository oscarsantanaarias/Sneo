$tree = "F:\AI Projects\MiMotor"
$here = "$tree\tools\inktests"
$exe = "$tree\build\master_ink.exe"
$models = @(
  @{tag = "26b"; path = "C:\Users\smirna\.ollama\models\blobs\sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"},
  @{tag = "31b"; path = "C:\Users\smirna\.ollama\models\blobs\sha256-cd20f2b3f2e30239023189c04e65754b0cc7c38959665ac727461ee470df16cf"}
)
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { ($_.Path -match '[\/]sneo\.exe$' -and $_.Path -notlike 'F:\Sneo\*') -or ($_.Path -match '[\/]master\.exe$') -or $_.Path -match 'Strata' })
if ($busy) { "no pruebo, esta corriendo: $(($busy | ForEach-Object { $_.Path }) -join ', ')"; exit 1 }
$pool = "$here\logs\poolrows.json"
$port = 8070
foreach ($m in $models) {
  "######## $($m.tag)"
  foreach ($draft in @(16, 15, 8, 4)) {
    $row = @{}
    foreach ($dup in @("", "rows")) {
      $cfg = [ordered]@{acceptRequests = $false; vision = $false; secondGpu = $false; helperGpu = -1; context = 16384; speculate = $true; fastRouting = $true; foresee = $false; holdRam = $true; ramWhole = $false; pinShare = 90; pinGb = 0; cpuPlan = "all"; warmShare = 2; draftLength = $draft; copyReach = 32; draftSure = 0.6}
      ($cfg | ConvertTo-Json -Compress) | Set-Content -Encoding ascii $pool
      $log = "$here\logs\rows.log"
      if (Test-Path $log) { Remove-Item $log -Force }
      $env:CUDA_VISIBLE_DEVICES = "GPU-486c00fa-7213-019b-2a6e-6f2dd91f1f4d"
      if ($dup) { $env:SNEO_DUP = $dup }
      $p = Start-Process -FilePath $exe -ArgumentList @("$port", "-", "-", "`"$tree\modelos`"", "`"$($m.path)`"", "--pool", "`"$pool`"") -WorkingDirectory $tree -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
      Remove-Item Env:CUDA_VISIBLE_DEVICES
      if ($dup) { Remove-Item Env:SNEO_DUP }
      $ready = $false
      for ($i = 0; $i -lt 200; $i++) {
        Start-Sleep 2
        if ($p.HasExited) { break }
        try { $state = Invoke-RestMethod -TimeoutSec 5 "http://127.0.0.1:$port/api/models" } catch { continue }
        if ($state.problem) { "  draft $draft dup '$dup' PROBLEMA $($state.problem)"; break }
        if ($state.ready) { $ready = $true; break }
      }
      if ($ready) {
        & node "$here\sweepask.mjs" $port | Out-Null
        $lines = @(Get-Content $log | Select-String "^generated" | ForEach-Object { $_.Line })
        if ($lines.Count -ge 2) {
          $last = $lines[-1]
          $row[$dup] = @{
            toks = [double][regex]::Match($last, '\(([\d\.]+) tok/s\)').Groups[1].Value
            count = [int][regex]::Match($last, '^generated (\d+)').Groups[1].Value
            kept = [int][regex]::Match($last, 'drafts kept (\d+) of').Groups[1].Value
          }
        }
      }
      if (-not $p.HasExited) { Get-Process -Id $p.Id -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force -Confirm:$false }
      Start-Sleep 3
      $port++
    }
    if ($row[""] -and $row["rows"]) {
      $base = $row[""]; $dupd = $row["rows"]
      $msBase = 1000 / $base.toks
      $msDup = 1000 / $dupd.toks
      $cost = $msDup - $msBase
      $passes = [Math]::Max(1, $base.count - $base.kept)
      $perPass = [double]$base.count / $passes
      "  draft {0,2}: base {1,6:N1} tok/s  dup {2,6:N1}  ->  rows {3,5:N2} ms/token   {4,4:N2} filas por pasada   ({5} tokens, {6} borradores)" -f $draft, $base.toks, $dupd.toks, $cost, $perPass, $base.count, $base.kept
    }
  }
}
