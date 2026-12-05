@echo off
rem One-time: installs ffmpeg + the Python env (~/djsorter) in WSL. Asks for your Linux password (apt).
rem WSL distro from "wsl --install -d Ubuntu-22.04"; change if yours has another name (wsl -l -v).
set DISTRO=Ubuntu-22.04
wsl -d %DISTRO% --cd "%~dp0." -- bash setup-wsl.sh
echo.
pause
