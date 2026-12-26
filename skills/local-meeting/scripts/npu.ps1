# SPDX-License-Identifier: MIT
# The default path is local and read-only. -Install is a separate, consent-only action.
param([switch]$Install)

$ErrorActionPreference = 'Stop'
$minimum = [version]'32.0.203.311'
$guide = 'https://fastflowlm.com/docs/install_win/'
if (-not [Environment]::Is64BitOperatingSystem -or [Environment]::OSVersion.Version.Build -lt 22000) {
    throw 'Windows 11 x64 is required.'
}
if ($args.Count) { throw 'Unexpected driver setup arguments.' }

function Get-FlmNpu {
    # Include devices with no driver (Device Manager code 28).
    $devices = @(Get-CimInstance Win32_PnPEntity -Filter "PNPDeviceID LIKE '%VEN_1022&DEV_17F0%' AND Present = TRUE")
    if (!$devices.Count) { throw 'No AMD XDNA2 NPU detected. Check the hardware and BIOS settings.' }
    if ($devices.Count -ne 1) { throw 'Multiple AMD NPUs detected. Check the devices manually.' }
    $device = $devices[0]
    $code = $device.ConfigManagerErrorCode
    $version = $null
    if ($code -eq 14) { throw 'Restart Windows to finish NPU setup, then retry.' }
    if ($code -eq 22) { throw 'The AMD NPU is disabled. Enable it in Device Manager and retry.' }
    if ($code -ne 28) {
        $property = Get-PnpDeviceProperty -InstanceId $device.PNPDeviceID -KeyName 'DEVPKEY_Device_DriverVersion'
        $version = $property.Data -as [version]
        if (!$version) { throw "Cannot read the AMD NPU driver version (device code $code). Check Device Manager. $guide" }
        if ($version -ge $minimum -and $code -ne 0) {
            throw "AMD NPU driver $version is not working (device code $code). Check Device Manager. $guide"
        }
    }
    [pscustomobject]@{
        Ready = $version -ge $minimum
        Version = if ($version) { $version.ToString() } else { 'missing' }
        Ids = @($device.HardwareID) + @($device.CompatibleID)
    }
}

function Select-FlmDriver($Updates, $Ids) {
    # WUA exposes the date separately, but the four-part driver version is in the title.
    $best = $null
    $floor = $minimum
    foreach ($update in $Updates) {
        $id = $update.DriverHardwareID
        if ($id -notmatch '^PCI\\VEN_1022&DEV_17F0(&|$)' -or $id -notin $Ids) { continue }
        if ($update.DriverProvider -notmatch '^(AMD|Advanced Micro Devices)(,? Inc\.?)?$') { continue }
        if ($update.DriverModel -notmatch '\b(NPU|IPU|Neural Processing Unit)\b') { continue }
        if ($update.Title -notmatch '\b(\d+\.\d+\.\d+\.\d+)\b') { continue }
        $version = $Matches[1] -as [version]
        if ($version -ge $floor) {
            $best = $update
            $floor = $version
        }
    }
    return $best
}

function Install-FlmDriver($Npu) {
    $session = New-Object -ComObject Microsoft.Update.Session
    $session.ClientApplicationID = 'FastFlowLM NPU driver setup'
    $installer = $session.CreateUpdateInstaller()
    if ($installer.RebootRequiredBeforeInstallation) { return 3010 }
    if ($installer.IsBusy) { throw 'Windows Update is busy. Retry later.' }
    $search = $session.CreateUpdateSearcher().Search("IsInstalled=0 and Type='Driver' and IsHidden=0")
    if ($search.ResultCode -ne 2) { throw 'Windows Update driver search failed.' }
    $driver = Select-FlmDriver $search.Updates $Npu.Ids
    if (!$driver) { return 2 }
    if (!$driver.EulaAccepted -or $driver.InstallationBehavior.CanRequestUserInput) { return 3 }
    $updates = New-Object -ComObject Microsoft.Update.UpdateColl
    [void]$updates.Add($driver)
    if (!$driver.IsDownloaded) {
        $downloader = $session.CreateUpdateDownloader()
        $downloader.Updates = $updates
        if ($downloader.Download().ResultCode -ne 2) { throw 'Driver download failed.' }
    }
    # A parallel update may have completed during the download.
    $current = Get-FlmNpu
    if ($current.Ready) { return 0 }
    if ($driver.DriverHardwareID -notin $current.Ids) { throw 'NPU hardware changed. Retry setup.' }
    $installer.Updates = $updates
    $result = $installer.Install()
    if ($result.RebootRequired) { return 3010 }
    if ($result.ResultCode -ne 2) { throw 'Driver installation failed.' }
    return 0
}

$npu = Get-FlmNpu
if ($npu.Ready) { return }
if (!$Install) {
    throw "NPU_DRIVER_REQUIRED current=$($npu.Version) minimum=$minimum. Ask before installing via Windows Update. $guide"
}
if ($env:CI -or $env:GITHUB_ACTIONS -or ![Environment]::UserInteractive) {
    throw 'Driver installation requires an interactive Windows desktop outside CI.'
}

# Elevate only this helper. Never pass the skill, user files or inference arguments to UAC.
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
Write-Host 'Checking Windows Update for a matching AMD NPU driver. Installation may require a restart.'
if (!$principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $system = [Environment]::SystemDirectory
    $powershell = Join-Path $system 'WindowsPowerShell\v1.0\powershell.exe'
    $options = '-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "' + $PSCommandPath + '" -Install'
    try {
        $process = Start-Process -FilePath $powershell -ArgumentList $options -WorkingDirectory $system -Verb RunAs -WindowStyle Hidden -PassThru -Wait
    } catch { throw "Driver setup cancelled or elevation unavailable. $guide" }
    $status = $process.ExitCode
} else {
    $lock = [Threading.Mutex]::new($false, 'Global\FastFlowLM-NpuDriver')
    try {
        if (!$lock.WaitOne(0)) { throw 'An NPU driver installation is already running.' }
        try {
            $npu = Get-FlmNpu
            if ($npu.Ready) { return }
            $status = Install-FlmDriver $npu
        } finally { $lock.ReleaseMutex() }
    } finally { $lock.Dispose() }
}
switch ($status) {
    0    { if ((Get-FlmNpu).Ready) { Write-Host 'AMD NPU driver is ready.'; return }
           Write-Warning "Driver not active. Restart Windows and check Device Manager. $guide"; exit 3010 }
    3010 { Write-Warning 'Restart Windows before retrying the skill.'; exit 3010 }
    2    { Write-Warning "Windows Update has no matching AMD NPU driver >= $minimum. $guide"; exit 2 }
    3    { Write-Warning "Complete driver setup and review the license in Windows Update. $guide"; exit 3 }
    default { throw "Driver setup failed (exit $status). Check Windows Update and Device Manager. $guide" }
}
