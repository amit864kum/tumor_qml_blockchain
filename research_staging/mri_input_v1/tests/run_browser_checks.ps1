param(
    [Parameter(Mandatory)][string]$StudyPython,
    [Parameter(Mandatory)][string]$MontagePath,
    [Parameter(Mandatory)][string]$EvidenceDir
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$pythonPath = (Resolve-Path -LiteralPath $StudyPython).Path
$montage = (Resolve-Path -LiteralPath $MontagePath).Path
$evidence = (Resolve-Path -LiteralPath $EvidenceDir).Path
$reference = Join-Path $evidence 'development_browser_reference.json'
$referenceRow = (Get-Content -LiteralPath $reference -Raw | ConvertFrom-Json).case
$audit = Get-Content -LiteralPath (Join-Path $evidence 'input_audit.json') -Raw | ConvertFrom-Json
$raw = Join-Path $project 'data/raw/brisc2025/brisc2025'
$sample = Join-Path $raw $referenceRow.path
$other = Join-Path $raw $audit.development_examples.most_rectangular.path
$verifiedTests = Join-Path $project 'output/mri_final_working/tests'

Push-Location $project
try {
    foreach ($app in @(
        @{Name='staging'; Launcher='experiments/launch_mri_input_staging_v1.py'},
        @{Name='frozen'; Launcher='experiments/launch_research_app_20261128.py'}
    )) {
        $name = $app.Name
        $stdout = Join-Path $evidence "$name-server.log"
        $stderr = Join-Path $evidence "$name-server-err.log"
        $child = Start-Process -FilePath $pythonPath -ArgumentList @('-B','-u',$app.Launcher,'--port','0') `
            -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
        try {
            $base = $null
            for ($i = 0; $i -lt 90; $i++) {
                if ($child.HasExited) { throw (Get-Content -LiteralPath $stderr -Raw) }
                $match = Select-String -LiteralPath $stdout -Pattern 'http://127\.0\.0\.1:\d+' | Select-Object -First 1
                if ($match) { $base = $match.Matches[0].Value; break }
                Start-Sleep -Seconds 1
            }
            if (!$base) { throw "Server did not start: $name" }
            $env:MRI_APP_URL = $base
            if ($name -eq 'staging') {
                node (Join-Path $PSScriptRoot 'verify_staging_browser.cjs') $evidence
                if ($LASTEXITCODE -ne 0) { throw 'Staging browser regression failed.' }
            }
            node (Join-Path $verifiedTests 'verify_mri_workflow.cjs') $montage $sample $other (Join-Path $evidence "$name-legacy-workflow.json")
            if ($LASTEXITCODE -ne 0) { throw "Existing browser workflow failed: $name" }
            node (Join-Path $verifiedTests 'verify_medicine_browser.cjs') $sample (Join-Path $evidence "$name-medicine.json") $reference
            if ($LASTEXITCODE -ne 0) { throw "Existing medicine browser regression failed: $name" }
        } finally {
            if (!$child.HasExited) { Stop-Process -Id $child.Id }
        }
    }
} finally {
    Pop-Location
}
