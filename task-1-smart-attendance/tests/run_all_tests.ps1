# Runs all automated tests. Run from the project folder with the virtual environment active.
$modules = @(
    "utils.test_foundation", "utils.test_dataset_module", "utils.test_recognizer_module",
    "utils.test_emotion_module", "utils.test_attendance_manager", "utils.test_attendance_reports",
    "utils.test_session_controller", "utils.test_gui_smoke", "utils.test_end_to_end"
)
$failed = @()
foreach ($m in $modules) {
    Write-Host "=== $m ===" -ForegroundColor Cyan
    python -m $m
    if ($LASTEXITCODE -ne 0) { $failed += $m }
}
Write-Host ""
if ($failed.Count -eq 0) { Write-Host "ALL TESTS PASSED" -ForegroundColor Green }
else { Write-Host "FAILED: $($failed -join ', ')" -ForegroundColor Red; exit 1 }
