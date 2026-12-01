# Registers on-demand scheduled tasks "pytweezer-server" and "pytweezer-client"
# that run start_servers.bat / start_client.bat in the logged-on user's desktop
# session. A process started directly from an SSH session lives in session 0
# (no visible window) and dies when the SSH session closes; triggering one of
# these tasks instead, e.g.
#     ssh <pc> schtasks /run /tn pytweezer-server
# starts the GUI on the desktop as if double-clicked.
#
# Run once per lab PC, as the user whose desktop the GUI should appear on:
#     powershell -ExecutionPolicy Bypass -File register_launch_tasks.ps1
# Re-running replaces the tasks. The tasks have no trigger, so they only ever
# run when asked to, and only while that user is logged on.
#
# Registered with schtasks.exe from task XML, not the *-ScheduledTask cmdlets:
# those go through WMI, and a PC whose WMI repository has lost its
# TaskScheduler namespace (ph-bonesaw) refuses them with "Invalid namespace".

$ErrorActionPreference = "Stop"

function ConvertTo-XmlText([string] $text) {
    [System.Security.SecurityElement]::Escape($text)
}

# Not $env:USERDOMAIN: an SSH session doesn't set it to the account's domain.
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

foreach ($launcher in @(
        @{ Name = "pytweezer-server"; Bat = "start_servers.bat" },
        @{ Name = "pytweezer-client"; Bat = "start_client.bat" })) {
    # ExecutionTimeLimit PT0S: the default 72 h limit would kill a long-running GUI.
    $xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Start pytweezer ($(ConvertTo-XmlText $launcher.Bat)) on the desktop; triggered over SSH.</Description>
  </RegistrationInfo>
  <Triggers />
  <Principals>
    <Principal id="Author">
      <UserId>$(ConvertTo-XmlText $user)</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>cmd.exe</Command>
      <Arguments>/c "$(ConvertTo-XmlText "$PSScriptRoot\$($launcher.Bat)")"</Arguments>
      <WorkingDirectory>$(ConvertTo-XmlText $PSScriptRoot)</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@
    $xmlFile = [System.IO.Path]::GetTempFileName()
    try {
        # schtasks reads the file in the encoding its declaration names.
        [System.IO.File]::WriteAllText($xmlFile, $xml, [System.Text.Encoding]::Unicode)
        # Its error goes to the console as it is: redirecting a native command's
        # stderr under "Stop" would throw before the exit code could be read.
        schtasks /create /tn $launcher.Name /xml $xmlFile /f | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "schtasks could not register $($launcher.Name) (exit $LASTEXITCODE)"
        }
    }
    finally {
        Remove-Item -LiteralPath $xmlFile -ErrorAction SilentlyContinue
    }
    Write-Host "Registered $($launcher.Name) -> $PSScriptRoot\$($launcher.Bat)"
}
