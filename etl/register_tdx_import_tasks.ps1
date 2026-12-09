[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$Python = 'D:\tool\easy_tdx\.venv\Scripts\python.exe',
    [string]$Root = 'D:\tool\dataset'
)

$ErrorActionPreference = 'Stop'
$collector = Join-Path $PSScriptRoot 'tdx_data_import.py'
if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Missing Python: $Python" }
if (!(Test-Path -LiteralPath $Root -PathType Container)) { throw "Missing dataset root: $Root" }
if ((Get-TimeZone).BaseUtcOffset.TotalHours -ne 8) { throw 'Task host must use China Standard Time.' }

$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 8) -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 15)
$jobs = @(
    @{ Profile = 'stock-minute'; Time = '16:30'; Days = @('Monday','Tuesday','Wednesday','Thursday','Friday') },
    @{ Profile = 'market'; Time = '16:30'; Days = @('Monday','Tuesday','Wednesday','Thursday','Friday') },
    @{ Profile = 'intraday'; Time = '17:00'; Days = @('Monday','Tuesday','Wednesday','Thursday','Friday') },
    @{ Profile = 'reference'; Time = '18:00'; Days = @('Monday','Tuesday','Wednesday','Thursday','Friday') },
    @{ Profile = 'extended'; Time = '19:00'; Days = @('Monday','Tuesday','Wednesday','Thursday','Friday','Saturday') },
    @{ Profile = 'files'; Time = '20:00'; Days = @('Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday') }
)
foreach ($job in $jobs) {
    $name = "Hermes-TDX-$($job.Profile)"
    $log = Join-Path $Root "logs\tdx_import\$($job.Profile).log"
    $arguments = '"{0}" --profile {1} --root "{2}" --log-file "{3}"' -f $collector, $job.Profile, $Root, $log
    if ($job.Profile -eq 'stock-minute') {
        $minute = Join-Path $PSScriptRoot '2_rt_download_hs_quant_base_from_tdx.py'
        if (!(Test-Path -LiteralPath $minute -PathType Leaf)) { throw "Missing collector: $minute" }
        $arguments = '"{0}" --latest --data-dir "{1}"' -f $minute, (Join-Path $Root 'quant_data')
    }
    $action = New-ScheduledTaskAction -Execute $Python -Argument $arguments -WorkingDirectory $PSScriptRoot
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $job.Days -At $job.Time
    if ($PSCmdlet.ShouldProcess($name, 'Register scheduled task')) {
        Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description "Archive TDX $($job.Profile) datasets under the configured dataset root." | Out-Null
    }
}
