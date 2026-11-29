param([string]$Which = "26")
$tree = "F:\AI Projects\MiMotor"
$here = "$tree\tools\inktests"
$exe = "$tree\build\master_ink.exe"
$g26 = "C:\Users\smirna\.ollama\models\blobs\sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"
$g31 = "C:\Users\smirna\.ollama\models\blobs\sha256-cd20f2b3f2e30239023189c04e65754b0cc7c38959665ac727461ee470df16cf"
$model = if ($Which -eq "26") { $g26 } else { $g31 }
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { ($_.Path -match '[\/]sneo\.exe$' -and $_.Path -notlike 'F:\Sneo\*') -or ($_.Path -match '[\/]master\.exe$') -or $_.Path -match 'Strata' })
if ($busy) { "no pruebo, esta corriendo: $(($busy | ForEach-Object { $_.Path }) -join ', ')"; exit 1 }

$arms = @(
  @{name = "base"; cfg = @{}; env = @{}},
  @{name = "base repetida"; cfg = @{}; env = @{}},
  @{name = "draft 15 (16 filas, camino mma)"; cfg = @{draftLength = 15}; env = @{}},
  @{name = "draft 8 (9 filas, camino typed)"; cfg = @{draftLength = 8}; env = @{}},
  @{name = "draft 4"; cfg = @{draftLength = 4}; env = @{}},
  @{name = "draft 2"; cfg = @{draftLength = 2}; env = @{}},
  @{name = "mma desde 2 filas"; cfg = @{}; env = @{SNEO_FEWMMAFROM = "2"}},
  @{name = "mma apagado"; cfg = @{}; env = @{SNEO_FEWMMA = "0"}},
  @{name = "sin pairRows"; cfg = @{}; env = @{SNEO_PAIRROWS = "0"}},
  @{name = "sin padThree"; cfg = @{}; env = @{SNEO_PADTHREE = "0"}},
  @{name = "fewRows 4"; cfg = @{}; env = @{SNEO_FEWROWS = "4"}},
  @{name = "sin gemmaFew"; cfg = @{}; env = @{SNEO_GEMMAFEW = "0"}}
)
if ($Which -eq "26") { $arms += @{name = "sin fastRouting"; cfg = @{fastRouting = $false}; env = @{}} }

$pool = "$here\logs\poolsweep.json"
$port = 8030
foreach ($arm in $arms) {
    $cfg = [ordered]@{acceptRequests = $false; vision = $false; secondGpu = $false; helperGpu = -1; context = 16384; speculate = $true; fastRouting = $true; foresee = $false; holdRam = $true; ramWhole = $false; pinShare = 90; pinGb = 0; cpuPlan = "all"; warmShare = 2; draftLength = 16; copyReach = 32; draftSure = 0.6}
    foreach ($k in $arm.cfg.Keys) { $cfg[$k] = $arm.cfg[$k] }
    ($cfg | ConvertTo-Json -Compress) | Set-Content -Encoding ascii $pool
    $log = "$here\logs\sweep$Which.log"
    if (Test-Path $log) { Remove-Item $log -Force }
    $env:CUDA_VISIBLE_DEVICES = "GPU-486c00fa-7213-019b-2a6e-6f2dd91f1f4d"
    foreach ($k in $arm.env.Keys) { Set-Item -Path "Env:$k" -Value $arm.env[$k] }
    $p = Start-Process -FilePath $exe -ArgumentList @("$port", "-", "-", "`"$tree\modelos`"", "`"$model`"", "--pool", "`"$pool`"") -WorkingDirectory $tree -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
    Remove-Item Env:CUDA_VISIBLE_DEVICES
    foreach ($k in $arm.env.Keys) { Remove-Item -Path "Env:$k" }
    $ready = $false
    for ($i = 0; $i -lt 200; $i++) {
        Start-Sleep 2
        if ($p.HasExited) { break }
        try { $state = Invoke-RestMethod -TimeoutSec 5 "http://127.0.0.1:$port/api/models" } catch { continue }
        if ($state.problem) { "{0,-34} PROBLEMA {1}" -f $arm.name, $state.problem; break }
        if ($state.ready) { $ready = $true; break }
    }
    if ($ready) {
        $out = (& node "$here\sweepask.mjs" $port) -join ' '
        $lines = @(Get-Content $log | Select-String "^generated" | ForEach-Object { $_.Line })
        if ($lines.Count -ge 2) {
            $last = $lines[-1]
            $toks = [regex]::Match($last, '\(([\d\.]+) tok/s\)').Groups[1].Value
            $kept = [regex]::Match($last, 'drafts kept (\d+) of (\d+)')
            "{0,-34} {1,8} tok/s   salida {2}   borradores {3}/{4}" -f $arm.name, $toks, $out, $kept.Groups[1].Value, $kept.Groups[2].Value
        } else { "{0,-34} sin dato" -f $arm.name }
    }
    if (-not $p.HasExited) { Get-Process -Id $p.Id -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force -Confirm:$false }
    Start-Sleep 3
    $port++
}
