Write-Host "Listing C:\Users\VoDanhDay\miniconda3:"
Get-ChildItem "C:\Users\VoDanhDay\miniconda3" -ErrorAction SilentlyContinue | Select-Object -First 10 -Property Name
Write-Host "Testing ndt python:"
$ndtPy = "C:\Users\VoDanhDay\miniconda3\envs\ndt\python.exe"
Write-Host "Test-Path: $(Test-Path $ndtPy)"
if (Test-Path $ndtPy) {
    & $ndtPy --version
}
