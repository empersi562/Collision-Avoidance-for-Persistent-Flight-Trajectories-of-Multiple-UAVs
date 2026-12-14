# Windows PowerShell version of Simulation.sh.
#   .\Simulation.ps1
#   .\Simulation.ps1 -Intervals 0 -SimRun "1-10"
param([int[]]$Intervals = @(0, 5, 10), [string]$SimRun = "", [int]$Workers = 0)
Set-Location $PSScriptRoot
if ($Workers -lt 1) { $Workers = [Math]::Max(1, [Environment]::ProcessorCount - 1) }

Get-ChildItem "Inputs\sequences\UAVs*_sequences.xlsx" | ForEach-Object {
    if ($_.Name -notmatch '^UAVs(\d+)_GRID(\d+)') { return }
    $n = $Matches[1]; $g = $Matches[2]
    $wp = "Inputs\waypoints\UAVs${n}_GRID${g}_waypoints.xlsx"
    if (-not (Test-Path $wp)) { Write-Host "skip $($_.Name): no $wp"; return }
    foreach ($t in $Intervals) {
        New-Item -ItemType Directory -Force "Results\launch_${t}s" | Out-Null
        Write-Host "=== $n UAVs, $t s takeoff interval ==="
        $runArgs = @("run_simulations.py", "--sequence_files", $_.FullName,
                     "--reward_files", $wp, "--launch_interval", $t,
                     "--workers", $Workers,
                     "--output", "Results\launch_${t}s\${n}_UAV_Results_${t}s_interval.xlsx")
        if ($SimRun) { $runArgs += @("--sim_run", $SimRun) }
        python @runArgs
    }
}
python make_plots.py
