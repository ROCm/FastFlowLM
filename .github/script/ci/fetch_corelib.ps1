<#
.SYNOPSIS
  Fetch and verify the ryzenai-corelib Windows SDK that FastFlowLM is pinned to.

.DESCRIPTION
  Works like hrx-integration/fetch-hrx-release.ps1, with one difference: the
  pin is not an .env file. It is the #error version check in
  src/include/core/corelib_api.hpp, so bumping that header is all a corelib
  update needs.

  1. Reads the version (e.g. 0.259.0) from the header.
  2. Looks through the folder pages of the internal Artifactory under
     $repoPath (the plain listing a browser shows). It holds one folder per
     corelib CI build, run-<number>/; the newest run that has a .zip whose
     file name names the version is the one used.
  3. Downloads it (or reuses the copy CI restored from its cache) and checks
     its SHA-256 against the X-Checksum-Sha256 header Artifactory sends.

  It uses only plain downloads: the REST API (api/storage) answers 403 to
  a machine without a login.
  4. Extracts it and checks the headers inside carry the same version, and
     that lib\ryzenai_corelib.lib and bin\ryzenai_corelib.dll are where
     src/CMakeLists.txt looks for them.

  Configure FLM with:

      -DFLM_ENABLE_CORE=ON -DRYZENAI_CORELIB_ROOT=<the root printed below>

  When running in GitHub Actions, also writes `version=<x.y.z>` and
  `root=<sdk root>` to $env:GITHUB_OUTPUT.

  Artifactory is internal: this only works on a machine inside the network.

.PARAMETER OutDir
  Where the zip is kept and extracted (defaults to <repo>\.ci-cache\corelib).

.PARAMETER NameFilter
  A regular expression the archive path must also match. Use it if one
  version has more than one .zip.
#>
[CmdletBinding()]
param(
    [string]$OutDir,
    [string]$NameFilter = ''
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
# Invoke-WebRequest in Windows PowerShell 5.1 is very slow with a progress bar.
$ProgressPreference = 'SilentlyContinue'

# Any error ends the script as a GitHub annotation, which can be read without
# the rights a log download needs. Newlines must be escaped in one.
trap {
    $message = "$($_.Exception.Message)".Replace('%', '%25').Replace("`r", '%0D').Replace("`n", '%0A')
    Write-Host "::error title=fetch_corelib.ps1::$message"
    exit 1
}

$artifactoryUrl = 'https://xcoartifactory.xilinx.com/artifactory'
$repoPath       = 'aie-ipu-prod-local/com/amd/ryzenai-corelib/sdk/windows/main'

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..\..')
$header   = Join-Path $repoRoot 'src\include\core\corelib_api.hpp'
if (-not $OutDir) { $OutDir = Join-Path $repoRoot '.ci-cache\corelib' }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$versionParts = @('MAJOR', 'MINOR', 'PATCH')

# Reads "0.259.0" from "#if RYZENAI_CORELIB_VERSION_MAJOR != 0 || ...".
function Get-PinnedVersion([string]$headerPath) {
    $text = Get-Content -Raw -LiteralPath $headerPath
    $numbers = @()
    foreach ($part in $versionParts) {
        $found = [regex]::Matches($text, "RYZENAI_CORELIB_VERSION_$part\s*!=\s*(\d+)")
        if ($found.Count -ne 1) {
            throw "expected one 'RYZENAI_CORELIB_VERSION_$part != N' in $headerPath, found $($found.Count)"
        }
        $numbers += $found[0].Groups[1].Value
    }
    return ($numbers -join '.')
}

# Reads the version the SDK's own headers #define.
function Get-SdkVersion([string]$includeDir) {
    $headers = Get-ChildItem -LiteralPath $includeDir -Recurse -File -Filter '*.h'
    $numbers = @()
    foreach ($part in $versionParts) {
        $hit = $headers | Select-String -Pattern "#\s*define\s+RYZENAI_CORELIB_VERSION_$part\s+(\d+)" |
            Select-Object -First 1
        if (-not $hit) { throw "no '#define RYZENAI_CORELIB_VERSION_$part' under $includeDir" }
        $numbers += $hit.Matches[0].Groups[1].Value
    }
    return ($numbers -join '.')
}

function Invoke-WithRetry([scriptblock]$action) {
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        try {
            return (& $action)
        } catch {
            if ($attempt -eq 3) { throw }
            Start-Sleep -Seconds 2
        }
    }
}

$baseUrl = "$artifactoryUrl/$repoPath/"

# The entries of one Artifactory folder page. Folder names end in "/".
function Get-FolderEntries([string]$relative) {
    $folderUrl = "$baseUrl$relative"
    Write-Host "list: $folderUrl"
    $page = Invoke-WithRetry { Invoke-WebRequest -Uri $folderUrl -UseBasicParsing }
    $links = [regex]::Matches($page.Content, 'href="([^"?#]+)"') | ForEach-Object { $_.Groups[1].Value }
    # Skip the parent link and links that leave this folder.
    return @($links | Where-Object { $_ -ne '../' -and $_ -notmatch '^(/|[a-z]+:)' } | Select-Object -Unique)
}

# Every .zip in a folder, looking into subfolders up to $depth levels down.
function Find-Zips([string]$relative, [int]$depth) {
    $zips = @()
    foreach ($entry in Get-FolderEntries $relative) {
        if ($entry -like '*.zip') {
            $zips += "$relative$entry"
            continue
        }
        if (-not $entry.EndsWith('/') -or $depth -le 0) { continue }
        $zips += Find-Zips "$relative$entry" ($depth - 1)
    }
    return $zips
}

# Keeps the .zip paths whose file name names the version, minus -NameFilter
# misses. Each run also has a <name>.pdb.zip of debug symbols; skip it.
function Select-VersionZips([string[]]$paths, [string]$versionPattern) {
    $matching = @($paths | Where-Object {
        $_ -and $_ -notlike '*.pdb.zip' -and (Split-Path -Leaf $_) -match $versionPattern
    })
    if ($NameFilter) {
        $matching = @($matching | Where-Object { $_ -match $NameFilter })
    }
    return $matching
}

# The one .zip of the pinned version. $repoPath holds one folder per CI build,
# run-<number>/ (plus latest/), and the version is only in the zip's file
# name, so look through the runs from the newest down and take the newest
# run that has a .zip of this version.
function Find-Archive([string]$version) {
    # Not part of a longer version: 0.259.0 must not match 0.259.01 or 10.259.0.
    $versionPattern = '(?<![\d.])' + [regex]::Escape($version) + '(?!\d)'

    $topEntries = @(Get-FolderEntries '')
    $runFolders = @($topEntries | Where-Object { $_ -match '^run-\d+/$' } |
        Sort-Object { [int]($_ -replace '^run-(\d+)/$', '$1') } -Descending)
    Write-Host "$($runFolders.Count) run folders under $baseUrl, newest $(if ($runFolders) { $runFolders[0] })"
    if ($runFolders.Count -eq 0) {
        $layout = ($topEntries | ForEach-Object { '  ' + $_ }) -join "`n"
        throw "no run-<number>/ folders under $baseUrl; it holds:`n$layout"
    }

    foreach ($run in $runFolders) {
        $candidates = @(Select-VersionZips @(Find-Zips $run 1) $versionPattern)
        if ($candidates.Count -eq 0) { continue }
        if ($candidates.Count -eq 1) {
            Write-Host "newest run with corelib ${version}: $run"
            return $candidates[0]
        }
        $names = ($candidates | ForEach-Object { '  ' + $_ }) -join "`n"
        throw "several .zip files for corelib $version in $run; narrow it with -NameFilter:`n$names"
    }

    # Nothing matched: show what the newest run holds, so the lookup can be fixed.
    $newest = @(Get-FolderEntries $runFolders[0])
    $layout = ($newest | ForEach-Object { '  ' + $_ }) -join "`n"
    throw "no .zip named after corelib $version in any run folder under $baseUrl. The newest, $($runFolders[0]), holds:`n$layout"
}

# Artifactory sends a file's SHA-256 in the X-Checksum-Sha256 header.
function Get-RemoteSha256([string]$url) {
    $response = Invoke-WithRetry { Invoke-WebRequest -Uri $url -Method Head -UseBasicParsing }
    $value = "$($response.Headers['X-Checksum-Sha256'])".Trim().ToLower()
    if (-not $value) {
        throw "Artifactory sent no X-Checksum-Sha256 header for $url"
    }
    return $value
}

$version = Get-PinnedVersion $header
Write-Host "corelib_api.hpp pins ryzenai-corelib $version"

$archiveUri  = Find-Archive $version
$downloadUrl = "$baseUrl$archiveUri"
$sha256      = Get-RemoteSha256 $downloadUrl

$zip = Join-Path $OutDir "ryzenai-corelib-$version.zip"

# An archive already here (CI restores it from its cache) is reused when it
# matches Artifactory's checksum, which is what a download is checked against too.
if ((Test-Path -LiteralPath $zip) -and
    (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLower() -eq $sha256) {
    Write-Host "reuse: $zip (sha256 matches Artifactory)"
} else {
    # Older versions' zips are not needed any more; keep the cache small.
    Get-ChildItem -LiteralPath $OutDir -File -Filter 'ryzenai-corelib-*.zip' | Remove-Item -Force
    Write-Host "download: $downloadUrl"
    Invoke-WithRetry { Invoke-WebRequest -Uri $downloadUrl -OutFile $zip -UseBasicParsing }
}

$actualSha = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLower()
if ($actualSha -ne $sha256) {
    throw "zip sha256 mismatch: Artifactory says $sha256, got $actualSha"
}

$extractDir = Join-Path $OutDir $version
if (Test-Path -LiteralPath $extractDir) {
    Remove-Item -LiteralPath $extractDir -Recurse -Force
}
Expand-Archive -LiteralPath $zip -DestinationPath $extractDir -Force

# The SDK root holds include\ryzenai\corelib.h. The zip may wrap it in a
# top-level folder, so search for it.
$corelibHeaders = @(Get-ChildItem -LiteralPath $extractDir -Recurse -File -Filter 'corelib.h' |
    Where-Object { $_.Directory.Name -eq 'ryzenai' -and $_.Directory.Parent.Name -eq 'include' })
if ($corelibHeaders.Count -ne 1) {
    throw "expected one include\ryzenai\corelib.h in $archiveUri, found $($corelibHeaders.Count)"
}
$root = $corelibHeaders[0].Directory.Parent.Parent.FullName

$sdkVersion = Get-SdkVersion (Join-Path $root 'include')
if ($sdkVersion -ne $version) {
    throw "the SDK's headers say $sdkVersion, corelib_api.hpp wants $version"
}

# src/CMakeLists.txt links lib\ryzenai_corelib.lib and copies bin\*.dll beside flm.exe.
foreach ($needed in @('lib\ryzenai_corelib.lib', 'bin\ryzenai_corelib.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $needed))) {
        throw "the SDK has no $needed (looked under $root)"
    }
}

Write-Host "CORELIB_ARCHIVE=$archiveUri"
Write-Host "CORELIB_VERSION=$version"
Write-Host "CORELIB_ROOT=$root"
Write-Host ""
Write-Host "Configure FLM with: -DFLM_ENABLE_CORE=ON -DRYZENAI_CORELIB_ROOT=`"$root`""
if ($env:GITHUB_OUTPUT) {
    # Append without a BOM: Windows PowerShell 5.1's `Out-File -Encoding utf8`
    # emits one, which would corrupt the output key name.
    [System.IO.File]::AppendAllText(
        $env:GITHUB_OUTPUT,
        "version=$version`nroot=$root`n",
        (New-Object System.Text.UTF8Encoding($false)))
}
# The runner ends the step with the last program's exit code; say it is done.
exit 0
