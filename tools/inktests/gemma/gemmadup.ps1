param([string]$Which = "26")
$tree = "F:\AI Projects\MiMotor"
$here = "$tree\tools\inktests"
$exe = "$tree\build\master_ink.exe"
$g26 = "C:\Users\smirna\.ollama\models\blobs\sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"
$g31 = "C:\Users\smirna\.ollama\models\blobs\sha256-cd20f2b3f2e30239023189c04e65754b0cc7c38959665ac727461ee470df16cf"
$model = if ($Which -eq "26") { $g26 } else { $g31 }
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { ($_.Path -match '[\/]sneo\.exe$' -and $_.Path -notlike 'F:\Sneo\*') -or ($_.Path -match '[\/]master\.exe$') -or $_.Path -match 'Strata' })
if ($busy) { "no pruebo, esta corriendo: $(($busy | ForEach-Object { $_.Path }) -join ', ')"; exit 1 }

$arms = @("", "", "", "rows", "gemmaFew", "gemmaAttention", "gemmaRmsPack", "gemmaAddRmsPack", "gemmaHeads", "gemmaGelu")
if ($Which -eq "26") { $arms += @("gemmaExperts", "gemmaRouteLogits", "gemmaMoeIn") }

$pool = "$here\logs\pooldup.json"
$cfg = [ordered]@{acceptRequests = $false; vision = $false; secondGpu = $false; helperGpu = -1; context = 16384; speculate = $true; fastRouting = $true; foresee = $false; holdRam = $true; ramWhole = $false; pinShare = 90; pinGb = 0; cpuPlan = "all"; warmShare = 2; draftLength = 16; copyReach = 32; draftSure = 0.6}
($cfg | ConvertTo-Json -Compress) | Set-Content -Encoding ascii $pool
$port = 8050
foreach ($arm in $arms) {
    $log = "$here\logs\dup$Which.log"
    if (Test-Path $log) { Remove-Item $log -Force }
    $env:CUDA_VISIBLE_DEVICES = "GPU-486c00fa-7213-019b-2a6e-6f2dd91f1f4d"
    if ($arm) { $env:SNEO_DUP = $arm }
    $p = Start-Process -FilePath $exe -ArgumentList @("$port", "-", "-", "`"$tree\modelos`"", "`"$model`"", "--pool", "`"$pool`"") -WorkingDirectory $tree -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
    Remove-Item Env:CUDA_VISIBLE_DEVICES
    if ($arm) { Remove-Item Env:SNEO_DUP }
    $ready = $false
    for ($i = 0; $i -lt 200; $i++) {
        Start-Sleep 2
        if ($p.HasExited) { break }
        try { $state = Invoke-RestMethod -TimeoutSec 5 "http://127.0.0.1:$port/api/models" } catch { continue }
        if ($state.problem) { "{0,-18} PROBLEMA {1}" -f $arm, $state.problem; break }
        if ($state.ready) { $ready = $true; break }
    }
    if ($ready) {
        $out = (& node "$here\sweepask.mjs" $port) -join ' '
        $lines = @(Get-Content $log | Select-String "^generated" | ForEach-Object { $_.Line })
        if ($lines.Count -ge 2) {
            $toks = @($lines | ForEach-Object { [double][regex]::Match($_, '\(([\d\.]+) tok/s\)').Groups[1].Value })
            "{0,-18} {1,8:N1} tok/s   (pasadas {2})   salida {3}" -f $(if ($arm) { $arm } else { "nada" }), $toks[-1], ($toks -join ' '), $out
        } else { "{0,-18} sin dato" -f $arm }
    }
    if (-not $p.HasExited) { Get-Process -Id $p.Id -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force -Confirm:$false }
    Start-Sleep 3
    $port++
}
