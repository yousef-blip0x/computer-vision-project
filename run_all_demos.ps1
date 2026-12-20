$ErrorActionPreference = "Stop"
$repoRoot = $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Virtual environment not found. From the repository root run: py -m venv .venv"
}

$projects = @(
    "Project_02_Coin_Counter",
    "Project_03_Panorama_Stitcher",
    "Project_04_HDR_Fusion",
    "Project_05_Fruit_Sizer",
    "Project_06_ID_Rectifier",
    "Project_07_ISP_Demo",
    "Project_08_Lane_Detection",
    "Project_09_Sports_Court",
    "Project_10_Bubble_Sheet_Grader"
)

$failed = @()
foreach ($project in $projects) {
    Write-Host "`n========== $project ==========" -ForegroundColor Cyan
    Push-Location (Join-Path $repoRoot $project)
    try {
        & $python "main.py" "--no-display"
        if ($LASTEXITCODE -ne 0) {
            $failed += $project
            Write-Host "FAILED: $project" -ForegroundColor Red
        }
        else {
            Write-Host "PASSED: $project" -ForegroundColor Green
        }
    }
    finally {
        Pop-Location
    }
}

Write-Host "`n========== SUMMARY ==========" -ForegroundColor Cyan
if ($failed.Count -eq 0) {
    Write-Host "All nine demos completed successfully." -ForegroundColor Green
}
else {
    Write-Host "Projects needing attention: $($failed -join ', ')" -ForegroundColor Red
    exit 1
}
