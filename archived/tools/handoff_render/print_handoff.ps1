$ErrorActionPreference = 'Stop'
$RimePacketRoot = 'D:\projects\HP-4\week1_baseline_handoff'
$RimeRepoRoot = Split-Path -Parent $RimePacketRoot
$RimeEdgePath = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
if (-not (Test-Path -LiteralPath $RimeEdgePath)) { throw 'Microsoft Edge executable not found at the configured path.' }
$RimeOutputPath = Join-Path $RimeRepoRoot 'output\pdf\Week1_Baselines_IIT_9984.pdf'
$RimeProfilePath = Join-Path $RimeRepoRoot 'tmp\pdfs\week1-handoff-edge'
New-Item -ItemType Directory -Force (Split-Path -Parent $RimeOutputPath), $RimeProfilePath | Out-Null
$RimeHtmlPath = 'D:\projects\HP-4\tmp\handoff_render\Baselines.html'
$RimeHtmlUri = ([System.Uri]$RimeHtmlPath).AbsoluteUri
$RimeArguments = @('--headless', '--disable-gpu', '--no-first-run', '--no-pdf-header-footer', ('--user-data-dir="' + $RimeProfilePath + '"'), ('--print-to-pdf="' + $RimeOutputPath + '"'), ('"' + $RimeHtmlUri + '"'))
$RimeProcess = Start-Process -FilePath $RimeEdgePath -ArgumentList $RimeArguments -WindowStyle Hidden -PassThru
if (-not $RimeProcess.WaitForExit(45000)) { throw 'PDF printing is still running; inspect before retrying.' }
if (-not (Test-Path -LiteralPath $RimeOutputPath)) { throw 'PDF output was not created.' }
Copy-Item -LiteralPath $RimeOutputPath -Destination (Join-Path $RimePacketRoot 'Baselines.pdf') -Force
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime]
function Get-RimeAsyncResult($operation, [Type]$resultType) {
    $method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
    $task = $method.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $task.Wait()
    return $task.Result
}
$RimeStorageFile = Get-RimeAsyncResult ([Windows.Storage.StorageFile]::GetFileFromPathAsync($RimeOutputPath)) ([Windows.Storage.StorageFile])
$RimePdfDocument = Get-RimeAsyncResult ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($RimeStorageFile)) ([Windows.Data.Pdf.PdfDocument])
if ($RimePdfDocument.PageCount -ne 5) { throw ('Expected exactly five PDF pages; got ' + $RimePdfDocument.PageCount) }
Write-Output ('Printed: ' + (Join-Path $RimePacketRoot 'Baselines.pdf'))
Write-Output 'Verified PDF page count: 5'
