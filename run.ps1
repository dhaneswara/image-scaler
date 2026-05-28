# run.ps1 -- one-command setup + launch on Windows.
# Finds a native interpreter for this CPU (ARM64 or x64), builds a venv with the
# matching ONNX Runtime, and starts the local upscaler. Calls the venv's python
# directly and never relies on the bare `python` alias (which may be a
# non-functional Microsoft Store stub).
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)

$wantPlat = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "win-arm64" } else { "win-amd64" }

function Find-Python($wantPlat) {
    $bases = @("$env:LOCALAPPDATA\Programs\Python", "$env:ProgramFiles")
    foreach ($base in $bases) {
        if (-not ($base -and (Test-Path $base))) { continue }
        $dirs = Get-ChildItem $base -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -like "Python3*" } |
            Sort-Object { if ($_.Name -like "*312*") { 0 } else { 1 } }, Name
        foreach ($d in $dirs) {
            $exe = Join-Path $d.FullName "python.exe"
            if (Test-Path $exe) {
                $plat = (& $exe -c "import sysconfig; print(sysconfig.get_platform())" 2>$null)
                if ($plat -eq $wantPlat) { return $exe }
            }
        }
    }
    throw "No native $wantPlat Python found. Install python.org Python 3.12 ($wantPlat)."
}

if (-not (Test-Path ".venv")) {
    $py = Find-Python $wantPlat
    Write-Host "Creating .venv with $py"
    & $py -m venv .venv
}

$venvPy = ".venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip
if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
    & $venvPy -m pip install -r requirements/arm64.txt
} else {
    & $venvPy -m pip install -r requirements/x64.txt
}
& $venvPy main.py
