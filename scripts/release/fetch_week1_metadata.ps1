param(
    [string]$Remote = 'iitm150@100.67.227.31',
    [string]$RemoteRepo = '/home/iitm150/HP-4',
    [string]$RemotePython = ''
)

# One script invocation stops on failure; it never prints a false success line.
$ErrorActionPreference = 'Stop'
try {
    $RimeRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
    Set-Location -LiteralPath $RimeRoot
    if ($RemoteRepo -notmatch '^/[A-Za-z0-9_./-]+$') { throw 'Unexpected remote repository path.' }
    if (-not $RemotePython) { $RemotePython = "$RemoteRepo/notebooks/.venv/bin/python" }
    if ($RemotePython -notmatch '^/[A-Za-z0-9_./-]+$') { throw 'Unexpected remote Python path.' }
    $RimeTransfer = 'week1_small_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + ([Guid]::NewGuid().ToString('N').Substring(0, 8))
    $RimeHelper = Join-Path $PSScriptRoot 'transfer_week1_metadata.py'
    $RimeIncoming = Join-Path $RimeRoot 'evaluation\dev\incoming'
    $RimeArchive = Join-Path $RimeIncoming ($RimeTransfer + '.zip')
    $RimeOutput = Join-Path $RimeRoot ('baselines\week1\recovered_from_ssh\' + $RimeTransfer)
    New-Item -ItemType Directory -Force -Path $RimeIncoming | Out-Null

    & scp $RimeHelper "${Remote}:/tmp/${RimeTransfer}.py"
    if ($LASTEXITCODE -ne 0) { throw 'Helper upload failed.' }

    & ssh $Remote "$RemotePython -B /tmp/${RimeTransfer}.py collect --repo $RemoteRepo --archive /tmp/${RimeTransfer}.zip"
    if ($LASTEXITCODE -ne 0) { throw 'SSH collection failed. Nothing further was downloaded or imported.' }

    & scp "${Remote}:/tmp/${RimeTransfer}.zip" $RimeArchive
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $RimeArchive -PathType Leaf)) { throw 'Archive download failed.' }

    & python -B $RimeHelper import --repo $RimeRoot --archive $RimeArchive --output $RimeOutput
    if ($LASTEXITCODE -ne 0) { throw 'Verification/import failed.' }
    if (-not (Test-Path -LiteralPath (Join-Path $RimeOutput 'inventory.json') -PathType Leaf)) { throw 'Verified evidence inventory is missing.' }

    Write-Output "Evidence ready: $RimeOutput"
} catch {
    [Console]::Error.WriteLine('Transfer stopped: ' + $_.Exception.Message)
    exit 1
}
