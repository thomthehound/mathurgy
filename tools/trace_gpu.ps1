param([Parameter(Mandatory)][string]$StopFile)
$ErrorActionPreference = 'Stop'
$paths = @(
    '\GPU Engine(*)\Utilization Percentage'
    '\Processor Information(_Total)\% Processor Utility'
    '\Processor Information(_Total)\Processor Frequency'
)
$seen = @{}
while (-not (Test-Path -LiteralPath $StopFile)) {
    # Requery wildcard instances so newly created benchmark processes appear.
    # Individual wildcard instances can disappear or return invalid data.
    # Keep the reported status and error stream; never publish an invalid value.
    $sample = Get-Counter -Counter $paths -SampleInterval 1 -MaxSamples 1 -ErrorAction Continue
    $counters = @(foreach ($counter in $sample.CounterSamples) {
        $value = $null
        if ($counter.Status -in 0, 1 -and -not [double]::IsNaN($counter.CookedValue) -and
            -not [double]::IsInfinity($counter.CookedValue)) {
            $value = $counter.CookedValue
            foreach ($path in $paths) {
                if ($counter.Path -like "*$path") { $seen[$path] = $true }
            }
        }
        @{ path = $counter.Path; value = $value; status = $counter.Status }
    })
    $record = @{
        utc = if ($null -ne $sample) { $sample.Timestamp.ToUniversalTime().ToString('o') }
              else { [DateTime]::UtcNow.ToString('o') }
        counters = $counters
    }
    [Console]::WriteLine((ConvertTo-Json -InputObject $record -Depth 4 -Compress))
    Start-Sleep -Seconds 1
}
foreach ($path in $paths) {
    if (-not $seen.ContainsKey($path)) {
        throw "No valid samples collected for $path"
    }
}
