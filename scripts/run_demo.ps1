$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "[FocusGuard V2] Dang khoi dong Project 1 (FastAPI Backend tai http://127.0.0.1:8000)..." -ForegroundColor Cyan
Start-Process python -ArgumentList "-m", "uvicorn", "src.api.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $root

Write-Host "[FocusGuard V2] Dang cho FastAPI nap xong models_v2b & models_v2c..." -ForegroundColor Yellow
$ready = $false
for ($i = 0; $i -lt 90; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2 -ErrorAction Stop
        if ($resp.status -eq "ok") {
            $ready = $true
            break
        }
    } catch {}
    Start-Sleep -Seconds 1
}
if ($ready) {
    Write-Host "[OK] FastAPI Backend da san sang tai http://127.0.0.1:8000/docs" -ForegroundColor Green
} else {
    Write-Host "[WARN] FastAPI van dang khoi dong, tiep tuc mo Streamlit..." -ForegroundColor DarkYellow
}

Write-Host "[FocusGuard V2] Dang khoi dong Project 2 (Streamlit Frontend tai http://localhost:8501)..." -ForegroundColor Green
Set-Location $root
python -m streamlit run src/frontend/streamlit_app.py --server.headless true --server.port 8501
