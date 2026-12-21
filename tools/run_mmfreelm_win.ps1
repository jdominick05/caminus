$ErrorActionPreference = "Stop"

# CRITICAL HARDWARE RULE: pin to RX 7900 XT (GPU 1) only; never touch GPU 0 (RX 7900 XTX).
$env:HIP_VISIBLE_DEVICES = "1"
if (-not $env:HF_HOME) {
    $env:HF_HOME = Join-Path $env:USERPROFILE ".cache\huggingface"
}

$Model = if ($env:MMFREELM_MODEL_DIR) { $env:MMFREELM_MODEL_DIR } else { Join-Path $env:HF_HOME "models\MMfreeLM-2.7B" }
$BindHost = "127.0.0.1"
$Port = "8092"
$ExtraArgs = @()

$i = 0
while ($i -lt $args.Count) {
    $a = [string]$args[$i]
    if (($a -ieq "-Port" -or $a -ieq "--port") -and ($i + 1 -lt $args.Count)) {
        $Port = [string]$args[$i + 1]
        $i += 2
    } elseif (($a -ieq "-Model" -or $a -ieq "--model") -and ($i + 1 -lt $args.Count)) {
        $Model = [string]$args[$i + 1]
        $i += 2
    } elseif (($a -ieq "-Host" -or $a -ieq "-BindHost" -or $a -ieq "--host") -and ($i + 1 -lt $args.Count)) {
        $BindHost = [string]$args[$i + 1]
        $i += 2
    } else {
        $ExtraArgs += $a
        $i += 1
    }
}

$Python = if ($env:CAMINUS_PYTHON) { $env:CAMINUS_PYTHON } else { Join-Path $env:USERPROFILE "miniforge3\envs\resnet_env_rocm\python.exe" }
$Serve = Join-Path $PSScriptRoot "caminus_serve.py"

$HasMaxCtx = ($ExtraArgs | Where-Object { $_ -ieq "--max-ctx" -or $_ -ilike "--max-ctx=*" }).Count -gt 0
$CmdArgs = @(
    "-I", $Serve,
    "--model", $Model,
    "--host", $BindHost,
    "--port", $Port,
    "--no-disk-cache"
)
if (-not $HasMaxCtx) {
    $CmdArgs += @("--max-ctx", "16384")
}
$CmdArgs += $ExtraArgs

& $Python @CmdArgs
exit $LASTEXITCODE
