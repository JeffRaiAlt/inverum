@echo off
setlocal
cd /d "%~dp0"
set "files=-f compose.yaml"
if /i "%~1"=="gpu" set "files=%files% -f compose.gpu.yaml"
docker compose %files% up -d --build --wait --wait-timeout 1800
if errorlevel 1 (
    echo Check Docker Desktop and run docker compose logs --tail 50
    pause
    exit /b 1
)
for /f "tokens=2 delims=:" %%P in ('docker compose %files% port inverum 8000') do (
    echo http://127.0.0.1:%%P/ui/
    start "" "http://127.0.0.1:%%P/ui/"
)
