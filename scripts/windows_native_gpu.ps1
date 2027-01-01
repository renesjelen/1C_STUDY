[CmdletBinding()]
param(
    [ValidateSet('Diagnose','BuildWheel')][string]$Mode = 'Diagnose',
    [string]$Python, [string]$CudaRoot, [string]$VcVars64,
    [ValidateSet('14.30','14.31','14.32','14.33','14.34','14.35','14.36','14.37','14.38','14.39')]
    [string]$VcToolsVersion = '14.39',
    [string]$CausalSource, [string]$CausalCommit,
    [switch]$ApproveSourceBuild
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (-not $Python) { $Python = Join-Path $Root '.venv-gpu\Scripts\python.exe' }
if (-not $CudaRoot) { $CudaRoot = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA\v12.4' }
if (-not $CausalSource) { $CausalSource = Join-Path $Root '.native-build\causal-conv1d' }
$Nvcc = Join-Path $CudaRoot 'bin\nvcc.exe'
function Assert-SafeCmdPath([string]$Value) {
    if ($Value -match '[%!"&|<>^\r\n]' -or $Value -match '[^\x20-\x7e]') { throw 'Unsafe/non-ASCII command path; use an ASCII checkout for this cmd-based native build.' }
}
function Assert-LocalCheckoutPath([string]$Value, [string]$RequiredParent) {
    $Full = [IO.Path]::GetFullPath($Value)
    $Parent = [IO.Path]::GetFullPath((Join-Path $Root $RequiredParent)).TrimEnd('\') + '\'
    if (-not $Full.StartsWith($Parent,[StringComparison]::OrdinalIgnoreCase)) { throw "Required workspace location: $RequiredParent" }
    $Cursor = $Full
    while ($Cursor -and $Cursor.StartsWith($Root,[StringComparison]::OrdinalIgnoreCase)) {
        if (Test-Path -LiteralPath $Cursor) {
            $Item = Get-Item -LiteralPath $Cursor -Force
            if ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Reparse points are not permitted in build locations.' }
        }
        if ($Cursor -eq $Root) { break }
        $Next = Split-Path -Parent $Cursor
        if ($Next -eq $Cursor) { break }
        $Cursor = $Next
    }
    Assert-SafeCmdPath $Full
    return $Full
}
function Require-Leaf([string]$Value,[string]$Label) {
    if (-not (Test-Path -LiteralPath $Value -PathType Leaf)) { throw "$Label missing." }
    Assert-SafeCmdPath $Value
}
# Default: no GPU, installation, network access, source checkout or output writes.
if ($Mode -eq 'Diagnose') {
    $PythonExists = Test-Path -LiteralPath $Python -PathType Leaf
    $NvccExists = Test-Path -LiteralPath $Nvcc -PathType Leaf
    $VcVarsExists = $false
    if ($VcVars64) { $VcVarsExists = Test-Path -LiteralPath $VcVars64 -PathType Leaf }
    [ordered]@{
        mode='DIAGNOSTICS_ONLY'; python_present=$PythonExists; nvcc_present=$NvccExists;
        vcvars64_present=$VcVarsExists; selected_toolset=$VcToolsVersion;
        historical_causal_commit='UNKNOWN'; source_commit_supplied=($CausalCommit -match '^[0-9a-fA-F]{40}$');
        no_gpu_or_install=$true; readiness='NOT_VERIFIED'; hint='Select VS2022 vcvars64.bat via vswhere and CUDA 12.4 nvcc; see docs/WINDOWS-NATIVE-GPU.md.'
    } | ConvertTo-Json
    if ($PythonExists) {
        $Python = Assert-LocalCheckoutPath $Python '.venv-gpu'
        & $Python -I -B (Join-Path $Root 'scripts\native_gpu_diagnostics.py')
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    exit 0
}

# Precondition failures occur before creating directories or spawning any build.
if (-not $ApproveSourceBuild) { throw 'BuildWheel requires explicit -ApproveSourceBuild.' }
if ($CausalCommit -notmatch '^[0-9a-fA-F]{40}$') { throw 'Supply an exact reviewed 40-hex upstream commit; historical commit is unknown.' }
if (-not $VcVars64) { throw 'Specify VS 2022 vcvars64.bat for a CUDA 12.4 compatible MSVC 19.3x toolset.' }
$Python = Assert-LocalCheckoutPath $Python '.venv-gpu'
$CausalSource = Assert-LocalCheckoutPath $CausalSource '.native-build'
Require-Leaf $Python 'GPU venv Python'
Require-Leaf (Join-Path $Root '.venv-gpu\pyvenv.cfg') 'GPU venv configuration'
Require-Leaf $Nvcc 'CUDA Toolkit nvcc'
Require-Leaf $VcVars64 'VS 2022 vcvars64'
if ([IO.Path]::GetFileName($VcVars64) -ine 'vcvars64.bat') { throw 'Expected vcvars64.bat.' }
if (-not (Test-Path -LiteralPath (Join-Path $CausalSource '.git'))) { throw 'Supply a standalone local Git checkout, reviewed and already detached at the exact commit.' }
$Head = (& git -C $CausalSource rev-parse HEAD 2>$null)
if ($LASTEXITCODE -ne 0 -or "$Head".Trim() -ine $CausalCommit) { throw 'Local causal-conv1d revision does not match the reviewed pin.' }
$Top = (& git -C $CausalSource rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or [IO.Path]::GetFullPath("$Top".Trim()) -ine $CausalSource) { throw 'Source is not a standalone Git checkout.' }
$Dirty = & git -C $CausalSource status --porcelain --untracked-files=normal --ignore-submodules=none --ignored=matching
if ($LASTEXITCODE -ne 0 -or $Dirty) { throw 'Source checkout must be clean; no automatic checkout, cleaning or fetch is performed.' }
$Submodules = & git -C $CausalSource submodule status --recursive
if ($LASTEXITCODE -ne 0 -or @($Submodules | Where-Object { $_ -match '^[-+U]' }).Count -gt 0) { throw 'Submodules must be present at their pinned revisions.' }
$Origin = (& git -C $CausalSource remote get-url origin 2>$null)
if ($LASTEXITCODE -ne 0 -or "$Origin".Trim() -notmatch '^(https://github\.com/Dao-AILab/causal-conv1d(?:\.git)?|git@github\.com:Dao-AILab/causal-conv1d(?:\.git)?)$') { throw 'Source origin must be the reviewed upstream repository.' }

& $Python -I -B (Join-Path $Root 'scripts\native_gpu_diagnostics.py') --require-build-pins
if ($LASTEXITCODE -ne 0) { throw 'GPU build environment pin check failed.' }
$VersionText = (& $Nvcc --version | Out-String)
if ($LASTEXITCODE -ne 0 -or $VersionText -notmatch 'release 12\.4,') { throw 'CUDA 12.4 compiler series required.' }
Write-Host $VersionText
$Out = Join-Path $Root ('.native-build\wheelhouse-' + [Guid]::NewGuid().ToString('N'))
$Out = Assert-LocalCheckoutPath $Out '.native-build'
if (Test-Path -LiteralPath $Out) { throw 'Output already exists.' }
Assert-SafeCmdPath $CudaRoot
Assert-SafeCmdPath $VcVars64
$CmdPath = Join-Path $Out 'build-local.cmd'
New-Item -ItemType Directory -Path $Out | Out-Null
# Environment changes confined to a child process. No global installation.
$BuildScript = @"
@echo off
setlocal
call "$VcVars64" -vcvars_ver=$VcToolsVersion
if errorlevel 1 exit /b 1
where cl >nul 2>nul
if errorlevel 1 exit /b 2
cl 2>&1 | findstr /r /c:"19\.3[0-9]\."
if errorlevel 1 exit /b 3
set "CUDA_PATH=$CudaRoot"
set "CUDA_HOME=$CudaRoot"
set "PATH=$CudaRoot\bin;%PATH%"
set "TORCH_CUDA_ARCH_LIST=8.6"
set "DISTUTILS_USE_SDK=1"
set "CAUSAL_CONV1D_FORCE_BUILD=TRUE"
set "MAX_JOBS=4"
set "PIP_NO_INDEX=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
"$Python" -m pip wheel --no-deps --no-build-isolation --no-index --no-cache-dir --wheel-dir "$Out" "$CausalSource"
exit /b %errorlevel%
"@
[IO.File]::WriteAllText($CmdPath,$BuildScript,[Text.Encoding]::ASCII)
& $env:ComSpec /d /c ('"' + $CmdPath + '"')
if ($LASTEXITCODE -ne 0) { throw 'Build failed; all artifacts retained for diagnosis. Nothing installed.' }
$Wheels = @(Get-ChildItem -LiteralPath $Out -File -Filter '*.whl')
if ($Wheels.Count -ne 1) { throw 'Expected exactly one newly built wheel. Nothing installed.' }
$Wheels | Get-FileHash -Algorithm SHA256 | Select-Object Algorithm,Hash,Path
Write-Host 'Local wheel built; no package installed. Verify and install manually only after review.'
