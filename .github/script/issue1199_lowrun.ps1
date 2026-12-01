# Temporary helper for the #1199 probe (branch only). Starts a command line under a non-admin
# version of the runner's token: BUILTIN\Administrators deny-only, privileges stripped, optionally
# Medium integrity. Works even with UAC off, where runas /trustlevel keeps the admin token.
# Usage: . .\issue1199_lowrun.ps1; $h = Start-LowProcess 'cmd /c ...'; Wait-LowProcess $h 1000
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class LowRun {
    [StructLayout(LayoutKind.Sequential)] struct SID_AND_ATTRIBUTES { public IntPtr Sid; public uint Attributes; }
    [StructLayout(LayoutKind.Sequential)] struct TOKEN_MANDATORY_LABEL { public SID_AND_ATTRIBUTES Label; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)] struct STARTUPINFO {
        public int cb; public string lpReserved, lpDesktop, lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2; public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError; }
    [StructLayout(LayoutKind.Sequential)] struct PROCESS_INFORMATION { public IntPtr hProcess, hThread; public int dwProcessId, dwThreadId; }
    [DllImport("advapi32", SetLastError = true)] static extern bool OpenProcessToken(IntPtr p, uint access, out IntPtr t);
    [DllImport("advapi32", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool ConvertStringSidToSid(string s, out IntPtr sid);
    [DllImport("advapi32", SetLastError = true)] static extern int GetLengthSid(IntPtr sid);
    [DllImport("advapi32", SetLastError = true)] static extern bool CreateRestrictedToken(IntPtr t, uint flags,
        uint nDisable, SID_AND_ATTRIBUTES[] disable, uint nPriv, IntPtr priv, uint nRestrict, IntPtr restrict, out IntPtr nt);
    [DllImport("advapi32", SetLastError = true)] static extern bool SetTokenInformation(IntPtr t, int cls, IntPtr info, int len);
    [DllImport("advapi32", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool CreateProcessAsUser(IntPtr t,
        string app, string cmd, IntPtr pa, IntPtr ta, bool inherit, uint flags, IntPtr env, string cwd,
        ref STARTUPINFO si, out PROCESS_INFORMATION pi);
    [DllImport("kernel32")] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32")] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32")] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32")] static extern bool GetExitCodeProcess(IntPtr h, out uint code);
    // Exit code of a process started by Start, 259 (STILL_ACTIVE) while it runs.
    public static uint Wait(long handle, uint ms) {
        uint code; WaitForSingleObject(new IntPtr(handle), ms);
        GetExitCodeProcess(new IntPtr(handle), out code); return code;
    }
    [DllImport("user32")] static extern IntPtr GetProcessWindowStation();
    [DllImport("user32")] static extern IntPtr GetThreadDesktop(uint id);
    [DllImport("kernel32")] static extern uint GetCurrentThreadId();
    [DllImport("advapi32", SetLastError = true)] static extern uint GetSecurityInfo(IntPtr h, int type, uint info,
        IntPtr owner, IntPtr group, out IntPtr dacl, IntPtr sacl, out IntPtr sd);
    [DllImport("advapi32", SetLastError = true)] static extern uint SetSecurityInfo(IntPtr h, int type, uint info,
        IntPtr owner, IntPtr group, IntPtr dacl, IntPtr sacl);
    [DllImport("advapi32", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool ConvertSecurityDescriptorToStringSecurityDescriptor(
        IntPtr sd, uint rev, uint info, out string sddl, IntPtr len);
    [DllImport("advapi32", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool ConvertStringSecurityDescriptorToSecurityDescriptor(
        string sddl, uint rev, out IntPtr sd, IntPtr len);
    [DllImport("advapi32")] static extern bool GetSecurityDescriptorDacl(IntPtr sd, out bool present, out IntPtr dacl, out bool defaulted);
    static IntPtr Desk(int which) { return which == 0 ? GetProcessWindowStation() : GetThreadDesktop(GetCurrentThreadId()); }
    // DACL of this process's window station (0) or desktop (1), as SDDL.
    public static string GetDacl(int which) {
        IntPtr dacl, sd; string sddl;
        uint rc = GetSecurityInfo(Desk(which), 7, 4, IntPtr.Zero, IntPtr.Zero, out dacl, IntPtr.Zero, out sd);
        if (rc != 0) return "GetSecurityInfo error " + rc;
        ConvertSecurityDescriptorToStringSecurityDescriptor(sd, 1, 4, out sddl, IntPtr.Zero);
        return sddl;
    }
    public static uint SetDacl(int which, string sddl) {
        IntPtr sd, dacl; bool present, defaulted;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptor(sddl, 1, out sd, IntPtr.Zero)) return (uint)Marshal.GetLastWin32Error();
        GetSecurityDescriptorDacl(sd, out present, out dacl, out defaulted);
        return SetSecurityInfo(Desk(which), 7, 4, IntPtr.Zero, IntPtr.Zero, dacl, IntPtr.Zero);
    }
    public static long Start(string cmdline, bool medium, uint tokenFlags, uint creationFlags) {
        IntPtr tok, low, admins, mediumSid;
        if (!OpenProcessToken(GetCurrentProcess(), 0x0001 | 0x0002 | 0x0008 | 0x0080, out tok))
            throw new Exception("OpenProcessToken " + Marshal.GetLastWin32Error());
        ConvertStringSidToSid("S-1-5-32-544", out admins);
        ConvertStringSidToSid("S-1-16-8192", out mediumSid);
        var disable = new[] { new SID_AND_ATTRIBUTES { Sid = admins } };
        // tokenFlags: DISABLE_MAX_PRIVILEGE (0x1) | LUA_TOKEN (0x4), or 0 to keep the privileges
        if (!CreateRestrictedToken(tok, tokenFlags, 1, disable, 0, IntPtr.Zero, 0, IntPtr.Zero, out low))
            throw new Exception("CreateRestrictedToken " + Marshal.GetLastWin32Error());
        var tml = new TOKEN_MANDATORY_LABEL { Label = new SID_AND_ATTRIBUTES { Sid = mediumSid, Attributes = 0x20 } };
        int size = Marshal.SizeOf(tml);
        IntPtr buf = Marshal.AllocHGlobal(size);
        Marshal.StructureToPtr(tml, buf, false);
        if (medium && !SetTokenInformation(low, 25, buf, size + GetLengthSid(mediumSid)))
            throw new Exception("SetTokenInformation " + Marshal.GetLastWin32Error());
        // An admin token (UAC off) names Administrators as default owner and in its default DACL; with
        // that group deny-only the child cannot open its own objects (0xC0000142). Use the user SID.
        string user = System.Security.Principal.WindowsIdentity.GetCurrent().User.Value;
        IntPtr userSid; ConvertStringSidToSid(user, out userSid);
        IntPtr ownerBuf = Marshal.AllocHGlobal(IntPtr.Size);
        Marshal.WriteIntPtr(ownerBuf, userSid);
        if (!SetTokenInformation(low, 4, ownerBuf, IntPtr.Size))
            throw new Exception("SetTokenInformation(TokenOwner) " + Marshal.GetLastWin32Error());
        IntPtr ddsd, ddacl; bool present, defaulted;
        ConvertStringSecurityDescriptorToSecurityDescriptor("D:(A;;GA;;;" + user + ")(A;;GA;;;SY)", 1, out ddsd, IntPtr.Zero);
        GetSecurityDescriptorDacl(ddsd, out present, out ddacl, out defaulted);
        IntPtr daclBuf = Marshal.AllocHGlobal(IntPtr.Size);
        Marshal.WriteIntPtr(daclBuf, ddacl);
        if (!SetTokenInformation(low, 6, daclBuf, IntPtr.Size))
            throw new Exception("SetTokenInformation(TokenDefaultDacl) " + Marshal.GetLastWin32Error());
        var si = new STARTUPINFO(); si.cb = Marshal.SizeOf(si);
        PROCESS_INFORMATION pi;
        if (!CreateProcessAsUser(low, null, cmdline, IntPtr.Zero, IntPtr.Zero, false, creationFlags, IntPtr.Zero, null, ref si, out pi))
            throw new Exception("CreateProcessAsUser " + Marshal.GetLastWin32Error());
        CloseHandle(pi.hThread); CloseHandle(low); CloseHandle(tok);
        return pi.hProcess.ToInt64();
    }
}
'@

# -Medium also drops the integrity level to Medium (fails with 0xC0000142 on service runners whose
# desktop is High-labelled); without it the token keeps High IL but is still not an admin.
# -TokenFlags 0x5 strips privileges too; -Creation 0x8 (DETACHED_PROCESS) starts it without a console.
function Start-LowProcess([string]$CommandLine, [switch]$Medium, [uint32]$TokenFlags = $env:LOWRUN_TOKEN_FLAGS,
                          [uint32]$Creation = $env:LOWRUN_CREATION) {
    if (-not $Creation) { $Creation = 0x08000000 }
    [LowRun]::Start($CommandLine, [bool]$Medium, $TokenFlags, $Creation)
}
# The runner service's window station and desktop may admit only admins, so a non-admin console
# process dies in user32 init (0xC0000142). Add the runner user's SID (old DACLs saved to restore).
function Grant-LowDesktop([string]$SaveFile) {
    $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $old = @([LowRun]::GetDacl(0), [LowRun]::GetDacl(1))
    if (-not (Test-Path $SaveFile)) { Set-Content $SaveFile -Value $old }
    Write-Host "winsta DACL: $($old[0])"; Write-Host "desktop DACL: $($old[1])"
    for ($w = 0; $w -lt 2; $w++) {
        if ($old[$w] -like "D:*" -and $old[$w] -notlike "*;;;$sid)*") {
            $rc = [LowRun]::SetDacl($w, $old[$w] + "(A;;GA;;;$sid)"); Write-Host "grant $w -> $rc"
        }
    }
}
function Restore-LowDesktop([string]$SaveFile) {
    if (-not (Test-Path $SaveFile)) { return }
    $old = Get-Content $SaveFile
    for ($w = 0; $w -lt 2; $w++) { if ($old[$w] -like "D:*") { Write-Host "restore $w -> $([LowRun]::SetDacl($w, $old[$w]))" } }
    Remove-Item $SaveFile
}
function Wait-LowProcess([long]$Handle, [uint32]$Ms) { '0x{0:X}' -f [LowRun]::Wait($Handle, $Ms) }
