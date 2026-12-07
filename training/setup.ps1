$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DoraPython = Join-Path $ProjectRoot '.venv-dora\Scripts\python.exe'
Push-Location -LiteralPath $ProjectRoot
try {
    if (-not (Test-Path -LiteralPath $DoraPython)) {
        python -m venv .venv-dora
        if ($LASTEXITCODE -ne 0) { throw '학습 환경을 만들지 못했습니다.' }
    }
    & $DoraPython -X utf8 -m pip install --disable-pip-version-check torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch를 설치하지 못했습니다.' }
    $Dependencies = 'training/requirements.txt'
    if (Test-Path -LiteralPath 'training/requirements.lock') {
        $Dependencies = 'training/requirements.lock'
    }
    & $DoraPython -X utf8 -m pip install --disable-pip-version-check -r $Dependencies -e .
    if ($LASTEXITCODE -ne 0) { throw 'DoRA 학습 도구를 설치하지 못했습니다.' }
    & $DoraPython -X utf8 -m training.pipeline self-test
    if ($LASTEXITCODE -ne 0) { throw 'GPU DoRA 동작 확인에 실패했습니다.' }
} finally {
    Pop-Location
}
