# baja el convertidor a gguf la primera vez, asi nadie tiene que ir a buscarlo
$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$dest = Join-Path $here "converter"
if(Test-Path (Join-Path $dest "convert_hf_to_gguf.py")){
    Write-Host "The converter is already here."
    exit 0
}
$git = (Get-Command git -ErrorAction SilentlyContinue).Source
if(-not $git){
    Write-Host "Git is needed to fetch the converter and it is not installed."
    exit 1
}
if(Test-Path $dest){ Remove-Item -Recurse -Force $dest }
Write-Host "Fetching the converter (a few MB)..."
# solo los dos pedazos que hacen falta, no el proyecto entero
& $git clone --depth 1 --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp $dest 2>&1 | ForEach-Object { Write-Host $_ }
if($LASTEXITCODE -ne 0){ Write-Host "The download failed."; exit 1 }
& $git -C $dest sparse-checkout set convert_hf_to_gguf.py gguf-py 2>&1 | ForEach-Object { Write-Host $_ }
if(Test-Path (Join-Path $dest "convert_hf_to_gguf.py")){
    Write-Host "Ready."
    exit 0
}
Write-Host "The converter did not arrive."
exit 1
