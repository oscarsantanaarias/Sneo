$tree = "F:\AI Projects\MiMotor"
$here = "$tree\tools\inktests"
$exe = "$tree\build\master_ink.exe"
$flash = "F:\AI Projects\Strata\Models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
$g26 = "C:\Users\smirna\.ollama\models\blobs\sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"
$g31 = "C:\Users\smirna\.ollama\models\blobs\sha256-cd20f2b3f2e30239023189c04e65754b0cc7c38959665ac727461ee470df16cf"
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { ($_.Path -match '[\/]sneo\.exe$' -and $_.Path -notlike 'F:\Sneo\*') -or ($_.Path -match '[\/]master\.exe$') -or $_.Path -match 'Strata' })
if ($busy) { "no pruebo, esta corriendo: $(($busy | ForEach-Object { $_.Path }) -join ', ')"; exit 1 }

$pool = "$here\logs\poolgemma.json"
$cfg = [ordered]@{acceptRequests = $false; vision = $false; secondGpu = $false; helperGpu = -1; context = 65536; speculate = $true; fastRouting = $true; foresee = $false; holdRam = $true; ramWhole = $false; pinShare = 90; pinGb = 0; cpuPlan = "all"; warmShare = 2; draftLength = 16; copyReach = 32; draftSure = 0.6}
($cfg | ConvertTo-Json -Compress) | Set-Content -Encoding ascii $pool

function Start-Engine($port, $model, $tag) {
    $env:CUDA_VISIBLE_DEVICES = "GPU-486c00fa-7213-019b-2a6e-6f2dd91f1f4d"
    $log = "$here\logs\$tag.log"
    $p = Start-Process -FilePath $exe -ArgumentList @("$port", "-", "-", "`"$tree\modelos`"", "`"$model`"", "--pool", "`"$pool`"") -WorkingDirectory $tree -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
    Remove-Item Env:CUDA_VISIBLE_DEVICES
    return $p
}
function Wait-Ready($proc, $port, $label, $limit) {
    $began = Get-Date
    for ($i = 0; $i -lt $limit; $i++) {
        Start-Sleep 3
        if ($proc.HasExited) { "  $label : el motor se murio"; return $false }
        try { $state = Invoke-RestMethod -TimeoutSec 5 "http://127.0.0.1:$port/api/models" } catch { continue }
        if ($state.problem) { "  $label : PROBLEMA -> $($state.problem)"; return $false }
        if ($state.ready) { "  $label : listo en {0:N0} s" -f ((Get-Date) - $began).TotalSeconds; return $true }
    }
    "  $label : no quedo listo"; return $false
}
function Stop-Engine($proc) {
    if (-not $proc.HasExited) { Get-Process -Id $proc.Id -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force -Confirm:$false }
    Start-Sleep 4
}

"######## A) cambio en caliente: Flash Next ya cargado -> gemma4:26b"
$p = Start-Engine 8011 $flash "swA"
try {
    if (Wait-Ready $p 8011 "flash next" 300) {
        "  cambio a gemma4:26b sin reiniciar"
        $answer = Invoke-RestMethod -TimeoutSec 120 -Method Post "http://127.0.0.1:8011/api/models/load" -ContentType 'application/json' -Body (@{path = $g26} | ConvertTo-Json -Compress)
        "  respuesta: success=$($answer.success) capas=$($answer.capas) expertos=$($answer.expertos) error='$($answer.error)'"
        if (Wait-Ready $p 8011 "gemma4:26b tras el cambio" 300) { & node "$here\ask1.mjs" 8011 }
    }
} finally { Stop-Engine $p }
Get-Content "$here\logs\swA.log" | Select-String "model:|generation ready|did not load|problem|cannot |needs |fits only|released|stopped" | ForEach-Object { "  log| $($_.Line)" }

"######## B) gemma4:26b en frio, rendimiento"
$p = Start-Engine 8012 $g26 "perf26"
try { if (Wait-Ready $p 8012 "gemma4:26b" 300) { & node "$here\inklong.mjs" 8012 } } finally { Stop-Engine $p }
Get-Content "$here\logs\perf26.log" | Select-String "generated" | ForEach-Object { "  log| $($_.Line)" }

"######## C) gemma4:31b en frio, rendimiento"
$p = Start-Engine 8013 $g31 "perf31"
try { if (Wait-Ready $p 8013 "gemma4:31b" 300) { & node "$here\inklong.mjs" 8013 } } finally { Stop-Engine $p }
Get-Content "$here\logs\perf31.log" | Select-String "generated" | ForEach-Object { "  log| $($_.Line)" }
"######## fin"
