<#
.SYNOPSIS
  Puts Visual Studio's own CMake and Ninja first on PATH for the next steps,
  when the CMake already on PATH is too old.

.DESCRIPTION
  The self-hosted Windows runners have CMake 3.14 first on PATH, while
  src/CMakeLists.txt needs 3.22 and .github/windows-deps needs 3.20. Visual
  Studio's C++ workload carries a recent CMake and Ninja under
  Common7\IDE\CommonExtensions\Microsoft\CMake; this finds them with vswhere
  and adds them to $env:GITHUB_PATH.

  Does nothing when the CMake on PATH is new enough.
#>
[CmdletBinding()]
param(
    [version]$MinimumVersion = '3.22'
)

$ErrorActionPreference = 'Stop'

# GitHub reads "::error::" lines as annotations; newlines must be escaped.
function Stop-WithError([string]$message) {
    $escaped = $message.Replace('%', '%25').Replace("`r", '%0D').Replace("`n", '%0A')
    Write-Host "::error title=use_vs_cmake.ps1::$escaped"
    exit 1
}

# An unexpected error ends the script as an annotation too.
trap {
    Stop-WithError "$($_.Exception.Message) (line $($_.InvocationInfo.ScriptLineNumber))"
}

# "cmake version 3.31.6-msvc6" -> 3.31.6
# Read all of cmake's output first: "| Select-Object -First 1" would stop
# cmake early, leaving a non-zero $LASTEXITCODE that fails the step.
function Get-CMakeVersion([string]$cmakeExe) {
    $output = @(& $cmakeExe --version)
    $firstLine = $output[0]
    if ($firstLine -notmatch '(\d+\.\d+\.\d+)') {
        return $null
    }
    return [version]$Matches[1]
}

$onPath = Get-Command cmake -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($onPath) {
    $pathVersion = Get-CMakeVersion $onPath.Source
    Write-Host "CMake on PATH: $($onPath.Source) ($pathVersion)"
    if ($pathVersion -and $pathVersion -ge $MinimumVersion) {
        Write-Host "New enough (>= $MinimumVersion); PATH left as it is."
        exit 0
    }
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) {
    Stop-WithError "CMake on PATH is older than $MinimumVersion and vswhere.exe is missing, so Visual Studio's CMake cannot be found."
}
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) {
    Stop-WithError "No Visual Studio with the C++ x64 tools found."
}

$vsCMakeRoot = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake'
$cmakeBin = Join-Path $vsCMakeRoot 'CMake\bin'
$ninjaDir = Join-Path $vsCMakeRoot 'Ninja'
$cmakeExe = Join-Path $cmakeBin 'cmake.exe'
if (-not (Test-Path $cmakeExe)) {
    Stop-WithError "Visual Studio at $vs has no CMake ($cmakeExe). Install its 'C++ CMake tools for Windows' component."
}

$vsVersion = Get-CMakeVersion $cmakeExe
if (-not $vsVersion -or $vsVersion -lt $MinimumVersion) {
    Stop-WithError "Visual Studio's CMake is $vsVersion; at least $MinimumVersion is needed."
}
if (-not (Test-Path (Join-Path $ninjaDir 'ninja.exe'))) {
    Stop-WithError "Visual Studio at $vs has no Ninja under $ninjaDir."
}

Write-Host "Using Visual Studio's CMake $vsVersion from $cmakeBin, and Ninja from $ninjaDir"
# Each GITHUB_PATH line goes in front of PATH for the later steps.
if ($env:GITHUB_PATH) {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::AppendAllText($env:GITHUB_PATH, "$ninjaDir`n$cmakeBin`n", $utf8)
}
# The runner ends the step with the last program's exit code; say it is done.
exit 0
