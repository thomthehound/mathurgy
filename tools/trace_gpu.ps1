param([Parameter(Mandatory)][string]$StopFile)
$ErrorActionPreference = 'Stop'
$paths = @(
    '\GPU Engine(*)\Utilization Percentage'
    '\Processor Information(_Total)\% Processor Utility'
    '\Processor Information(_Total)\Processor Frequency'
)
while (-not (Test-Path -LiteralPath $StopFile)) {
    # Requery wildcard instances so newly created benchmark processes appear.
    $sample = Get-Counter -Counter $paths -SampleInterval 1 -MaxSamples 1
    $record = @{
        utc = $sample.Timestamp.ToUniversalTime().ToString('o')
        counters = @($sample.CounterSamples | ForEach-Object {
            @{ path = $_.Path; value = $_.CookedValue; status = $_.Status }
        })
    }
    [Console]::WriteLine((ConvertTo-Json -InputObject $record -Depth 4 -Compress))
    Start-Sleep -Seconds 1
}
