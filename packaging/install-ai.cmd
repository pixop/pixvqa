@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
call :install
set "result=%errorlevel%"
if not defined CI pause
exit /b %result%

:install
echo PixVQA - setting up a private Python runtime in the ai directory
for /f "tokens=1 delims==" %%v in ('set UV_ 2^>nul') do set "%%v="
for /f "tokens=1 delims==" %%v in ('set PIP_ 2^>nul') do set "%%v="
set "PYTHONHOME="
set "PYTHONPATH="
set "VIRTUAL_ENV="
set "CONDA_PREFIX="
set "UV_NO_CONFIG=1"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_PYTHON_INSTALL_DIR=%CD%\ai\python"
set "UV_CACHE_DIR=%CD%\ai\cache"

if not exist ai (
    mkdir ai || exit /b 1
    type nul > ai\.pixvqa-setup || exit /b 1
) else if not exist ai\.pixvqa-setup (
    echo Keeping the existing ai directory. Extract the worker to a new folder.
    exit /b 1
)

set "archive=ai\uv-@UV_VERSION@.zip"
if exist "%archive%" (
    call :verify && goto extract
)
curl.exe -q -fsSL --retry 3 --connect-timeout 20 --max-time 300 "https://github.com/astral-sh/uv/releases/download/@UV_VERSION@/uv-@UV_PLATFORM@.zip" -o "%archive%" || exit /b 1
call :verify || (echo The uv download failed verification. Run setup again. & exit /b 1)
:extract
rem Git Bash can put GNU tar first on PATH. The Windows tar supports ZIP.
"%SystemRoot%\System32\tar.exe" -xf "%archive%" -C ai uv.exe || exit /b 1
ai\uv.exe venv --quiet --managed-python --python 3.12 --relocatable --allow-existing ai\env || exit /b 1
ai\env\Scripts\python.exe -I -X utf8 -B -u share\pixvqa\install_ai.py
exit /b %errorlevel%

:verify
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $file=[IO.File]::OpenRead($env:archive); $hash=[Security.Cryptography.SHA256]::Create().ComputeHash($file); if ([BitConverter]::ToString($hash).Replace('-','') -ne '@UV_SHA256@') { exit 1 }"
exit /b %errorlevel%
