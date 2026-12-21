# Build gfx1100 code objects (smoke, samp_topk, dec_hgrn_bit, dec_muse_glimmer{,_ver}, dec_mg_dflash, pf_muse_glimmer) on Windows using ROCm 7.2 clang++.
param(
    [string]$RocmPath = "C:\Program Files\AMD\ROCm\7.2",
    [string]$Arch = "gfx1100"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $RepoRoot "build"
$KernelsDir = Join-Path $RepoRoot "kernels"
$Clang = Join-Path $RocmPath "bin\clang++.exe"
$ReadObj = Join-Path $RocmPath "bin\llvm-readobj.exe"

if (-not (Test-Path $Clang)) { throw "clang++ not found at $Clang" }
if (-not (Test-Path $ReadObj)) { throw "llvm-readobj not found at $ReadObj" }

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

function Build-Hsaco {
    param(
        [string]$Name,
        [string]$Source,
        [string]$Std = "c++20",
        [string[]]$ExtraArgs = @()
    )
    $srcPath = Join-Path $KernelsDir $Source
    $outPath = Join-Path $BuildDir "$Name.hsaco"
    $args = @(
        "-x", "hip",
        "--rocm-path=$RocmPath",
        "--offload-arch=$Arch",
        "--offload-device-only",
        "--no-gpu-bundle-output",
        "-mcode-object-version=5",
        "-O3",
        "-std=$Std",
        "-Xclang", "-fno-cuda-host-device-constexpr",
        "-I$KernelsDir"
    ) + $ExtraArgs + @("-o", $outPath, $srcPath)

    Write-Host "Building $Name.hsaco..."
    & $Clang @args
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to compile $Name.hsaco (exit code $LASTEXITCODE)"
    }
    if (-not (Test-Path $outPath)) {
        throw "Expected output $outPath not created"
    }
    $size = (Get-Item $outPath).Length
    Write-Host "  -> $outPath ($size bytes)"
}

Build-Hsaco -Name "smoke" -Source "smoke.hip" -Std "c++20"
Build-Hsaco -Name "samp_topk" -Source "samp_topk.hip" -Std "c++20"
Build-Hsaco -Name "dec_hgrn_bit" -Source "dec_hgrn_bit.hip" -Std "c++17" -ExtraArgs @("-mllvm", "-amdgpu-sched-strategy=max-ilp")
Build-Hsaco -Name "dec_muse_glimmer" -Source "dec_muse_glimmer.hip" -Std "c++17" -ExtraArgs @("-mllvm", "-amdgpu-sched-strategy=max-ilp")
Build-Hsaco -Name "dec_muse_glimmer_ver" -Source "dec_muse_glimmer.hip" -Std "c++17" -ExtraArgs @("-DK3_MG_VER", "-mllvm", "-amdgpu-sched-strategy=max-ilp")
Build-Hsaco -Name "dec_mg_dflash" -Source "dec_mg_dflash.hip" -Std "c++17" -ExtraArgs @("-mllvm", "-amdgpu-sched-strategy=max-ilp")
Build-Hsaco -Name "pf_muse_glimmer" -Source "pf_muse_glimmer.hip" -Std "c++17" -ExtraArgs @("-mllvm", "-amdgpu-sched-strategy=max-ilp")

# Inspect AMDGPU metadata notes for persistent K3 decode modules and enforce register / scratch budgets on k3_run.
foreach ($decName in @("dec_hgrn_bit", "dec_muse_glimmer", "dec_muse_glimmer_ver", "dec_mg_dflash")) {
    $decPath = Join-Path $BuildDir "$decName.hsaco"
    Write-Host "`nInspecting $decPath via llvm-readobj --notes..."
    $notes = & $ReadObj --notes $decPath
    if ($LASTEXITCODE -ne 0) {
        throw "llvm-readobj --notes failed for $decName (exit code $LASTEXITCODE)"
    }

    $vgpr = $null
    $sgpr = $null
    $vgprSpill = $null
    $sgprSpill = $null
    $lds = $null
    $scratch = $null

    $curName = $null
    $curFields = @{}

    function Commit-KernelBlock {
        if ($script:curName -eq "k3_run") {
            $script:vgpr      = $script:curFields[".vgpr_count"]
            $script:sgpr      = $script:curFields[".sgpr_count"]
            $script:vgprSpill = $script:curFields[".vgpr_spill_count"]
            $script:sgprSpill = $script:curFields[".sgpr_spill_count"]
            $script:lds       = $script:curFields[".group_segment_fixed_size"]
            $script:scratch   = $script:curFields[".private_segment_fixed_size"]
        }
    }

    foreach ($line in $notes) {
        if ($line -match '^\s*-\s+\.agpr_count:' -or $line -match '^\s*-\s+\.args:' -or $line -match '^\s*-\s+\.group_segment_fixed_size:' -or $line -match '^\s*-\s+\.name:') {
            Commit-KernelBlock
            $curName = $null
            $curFields = @{}
        }
        if ($line -match '\.name:\s+(\S+)') {
            $curName = $Matches[1]
        }
        if ($line -match '(\.(?:vgpr_count|sgpr_count|vgpr_spill_count|sgpr_spill_count|group_segment_fixed_size|private_segment_fixed_size)):\s+(\d+)') {
            $curFields[$Matches[1]] = [int]$Matches[2]
        }
    }
    Commit-KernelBlock

    if ($null -eq $vgpr -or $null -eq $scratch) {
        Write-Host ($notes -join "`n")
        throw "Failed to parse k3_run metadata for $decName from llvm-readobj --notes"
    }

    Write-Host "$decName k3_run metadata:"
    Write-Host "  VGPRs:        $vgpr (budget <= 144)"
    Write-Host "  SGPRs:        $sgpr"
    Write-Host "  VGPR spills:  $vgprSpill"
    Write-Host "  SGPR spills:  $sgprSpill"
    Write-Host "  LDS bytes:    $lds"
    Write-Host "  ScratchSize:  $scratch (budget == 0)"

    if ($vgpr -gt 144) {
        throw "Budget violation ($decName): k3_run VGPRs = $vgpr > 144"
    }
    if ($vgprSpill -gt 0) {
        throw "Budget violation ($decName): k3_run VGPR spills = $vgprSpill > 0"
    }
    if ($scratch -gt 0) {
        throw "Budget violation ($decName): k3_run ScratchSize = $scratch > 0"
    }
}

# Inspect AMDGPU metadata notes for standalone pf_muse_glimmer prefill kernels (0 VGPR spills, ScratchSize == 0).
$pfPath = Join-Path $BuildDir "pf_muse_glimmer.hsaco"
Write-Host "`nInspecting $pfPath via llvm-readobj --notes..."
$pfNotes = & $ReadObj --notes $pfPath
if ($LASTEXITCODE -ne 0) {
    throw "llvm-readobj --notes failed for pf_muse_glimmer (exit code $LASTEXITCODE)"
}
$pfName = $null
$pfFields = @{}
$pfSeen = 0
function Commit-PfKernelBlock {
    if ($null -ne $script:pfName) {
        $v = $script:pfFields[".vgpr_count"]
        $s = $script:pfFields[".sgpr_count"]
        $vs = $script:pfFields[".vgpr_spill_count"]
        $ss = $script:pfFields[".sgpr_spill_count"]
        $lds = $script:pfFields[".group_segment_fixed_size"]
        $scr = $script:pfFields[".private_segment_fixed_size"]
        Write-Host ("  {0,-26} VGPR={1,3} SGPR={2,3} VSpill={3} SSpill={4} LDS={5,5} Scratch={6}" -f $script:pfName, $v, $s, $vs, $ss, $lds, $scr)
        if ($vs -gt 0) { throw "Budget violation (pf_muse_glimmer::$($script:pfName)): VGPR spills = $vs > 0" }
        if ($scr -gt 0) { throw "Budget violation (pf_muse_glimmer::$($script:pfName)): ScratchSize = $scr > 0" }
        $script:pfSeen++
    }
}
foreach ($line in $pfNotes) {
    if ($line -match '^\s*-\s+\.agpr_count:' -or $line -match '^\s*-\s+\.args:' -or $line -match '^\s*-\s+\.group_segment_fixed_size:' -or $line -match '^\s*-\s+\.name:') {
        Commit-PfKernelBlock
        $pfName = $null
        $pfFields = @{}
    }
    if ($line -match '\.name:\s+(\S+)') { $pfName = $Matches[1] }
    if ($line -match '(\.(?:vgpr_count|sgpr_count|vgpr_spill_count|sgpr_spill_count|group_segment_fixed_size|private_segment_fixed_size)):\s+(\d+)') {
        $pfFields[$Matches[1]] = [int]$Matches[2]
    }
}
Commit-PfKernelBlock
if ($pfSeen -lt 1) { throw "Failed to parse any kernel metadata from pf_muse_glimmer.hsaco" }

Write-Host "`nBUILD PASS"
