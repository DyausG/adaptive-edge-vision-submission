param(
    [ValidateRange(1, 65535)]
    [int]$Port = 5050
)

$projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Create the project .venv and install requirements-lock.txt first. See README.md.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $projectPython -B -m edgevision serve --port $Port
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
