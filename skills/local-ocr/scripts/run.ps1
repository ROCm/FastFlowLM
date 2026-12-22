# SPDX-License-Identifier: MIT
param([string]$Script)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if (-not [Environment]::Is64BitOperatingSystem -or [Environment]::OSVersion.Version.Build -lt 22000) {
    throw 'Windows 11 x64 is required.'
}
if (-not (Test-Path -LiteralPath $Script -PathType Leaf)) { throw 'Provide the skill script path.' }

function Test-FlmPython([string]$Exe) {
    if (-not $Exe -or -not (Test-Path -LiteralPath $Exe -PathType Leaf)) { return $false }
    try {
        & $Exe -I -S -B -c 'import sys, ssl, msvcrt; sys.exit(sys.version_info < (3,10) or sys.maxsize < 2**32)' 2>$null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function Get-FlmPython {
    $root = Join-Path $env:LOCALAPPDATA 'FastFlowLM\skills'
    $version = '3.14.11'
    $cache = Join-Path $root "python-$version"
    $cached = Join-Path $cache 'python.exe'
    if (Test-FlmPython $cached) { return $cached }
    foreach ($cmd in Get-Command python.exe,python3.exe,py.exe -CommandType Application -All -ErrorAction SilentlyContinue) {
        if ($cmd.Source -like '*\Microsoft\WindowsApps\*' -or $cmd.Path -eq (Join-Path $PWD $cmd.Name)) { continue }
        if (Test-FlmPython $cmd.Source) { return $cmd.Source }
    }

    if (Test-Path -LiteralPath $cache) {
        throw "The cached Python runtime is damaged. Repair $cache or install 64-bit Python 3.10+."
    }
    # Stage the official embeddable runtime without changing PATH or system Python.
    $stage = Join-Path $root ([guid]::NewGuid().ToString('N'))
    $null = New-Item -ItemType Directory -Path $stage -Force
    try {
        $zip = Join-Path $stage 'python.zip'
        $url = "https://www.python.org/ftp/python/$version/python-$version-embed-amd64.zip"
        Invoke-WebRequest -Uri $url -UseBasicParsing -OutFile $zip -TimeoutSec 120
        $sha256 = '52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964'
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $sha256) {
            throw 'Python archive checksum mismatch.'
        }
        $runtime = Join-Path $stage 'runtime'
        Expand-Archive -LiteralPath $zip -DestinationPath $runtime
        if (-not (Test-FlmPython (Join-Path $runtime 'python.exe'))) { throw 'Python validation failed.' }
        try { [IO.Directory]::Move($runtime, $cache) }
        catch { if (-not (Test-FlmPython $cached)) { throw } }
        return $cached
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}

$npu = Get-CimInstance Win32_PnPEntity -Filter "PNPDeviceID LIKE '%VEN_1022&DEV_17F0%' AND ConfigManagerErrorCode = 0"
if (-not $npu) { throw 'No working AMD XDNA2 NPU detected. Check the driver at https://fastflowlm.com/docs/install_win/' }
$python = Get-FlmPython
# Isolated Python needs the skill scripts directory for sibling imports.
$entry = "import os,runpy,sys; sys.argv.pop(0); sys.path.insert(0,os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0],run_name='__main__')"
& $python -I -S -B -c $entry $Script @args
exit $LASTEXITCODE
