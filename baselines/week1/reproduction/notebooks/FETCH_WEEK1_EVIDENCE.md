# Fetch the original Week 1 evidence

Run the following in **Windows PowerShell**, from the local project. The SSH server must be online. No Git pull, model run, dependency installation or GPU is needed.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location 'D:\projects\HP-4'
$RimeRemote = 'iitm150@100.67.227.31'
$RimeExport = 'week1_reference_' + (Get-Date -Format 'yyyyMMdd_HHmmss')

scp .\notebooks\collect_week1_evidence.py "${RimeRemote}:/home/iitm150/HP-4/notebooks/collect_week1_evidence.py"
if ($LASTEXITCODE -ne 0) { throw 'Collector upload failed. Stop here.' }

ssh $RimeRemote "/home/iitm150/HP-4/notebooks/.venv/bin/python -u /home/iitm150/HP-4/notebooks/collect_week1_evidence.py --repo /home/iitm150/HP-4 --output artifacts/$RimeExport"
if ($LASTEXITCODE -ne 0) { throw 'Evidence export failed. Stop here and share the error.' }

scp "${RimeRemote}:/home/iitm150/HP-4/artifacts/${RimeExport}.zip" ".\artifacts\${RimeExport}.zip"
if ($LASTEXITCODE -ne 0) { throw 'ZIP download failed. Retry this scp command with the same RimeExport value.' }

python .\notebooks\collect_week1_evidence.py --verify ".\artifacts\${RimeExport}.zip"
if ($LASTEXITCODE -ne 0) { throw 'Evidence verification failed. Do not import it.' }

Expand-Archive -LiteralPath ".\artifacts\${RimeExport}.zip" -DestinationPath ".\artifacts\${RimeExport}"
Write-Output "Evidence ready: D:\projects\HP-4\artifacts\$RimeExport"
```

The upload/download prompts ask for the SSH account password. The username is already included; do not add `iitm150@` again.

The export includes the Part 1 full manifest, completed precision sheets, existing training-completion/model-hash receipts, five-sentence voice evaluation and per-item ASR outputs; the Part 2 source data, cloning outputs, per-item speaker/CER scores and reviews; and the Part 4 predictions, evaluator protocol (including its recorded weight hash), clips and human ratings. It copies existing files without changing their bytes. Missing files are listed in `remote_evidence_inventory.json`. No Part 3 output exists to fetch.

The extracted folder is **staging evidence**, outside the submitted handoff. Do not extract it over `week1_baseline_handoff`: original server metadata can contain older status fields. After download, use the reported `Evidence ready` path to verify the originals against the handoff and update its attachments, hashes, missing-file statements and five-page PDF. The handoff is not changed by these commands.

Model weights and the full training audio pool are excluded. Back up the trained model separately if you also need to preserve the checkpoint for future work.
