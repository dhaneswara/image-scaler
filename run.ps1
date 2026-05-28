# Setup + launch on Windows. Detects CPU arch and installs the matching ONNX Runtime.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)

if (-not (Test-Path ".venv")) { python -m venv .venv }
& ".venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip

if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
    pip install -r requirements/arm64.txt
} else {
    pip install -r requirements/x64.txt
}

python main.py
