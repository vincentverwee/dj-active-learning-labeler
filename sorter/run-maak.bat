@echo off
rem Writes _app/bibliotheek.json + inbox.json for the app (appdata.py maak). Moves nothing.
rem WSL distro from "wsl --install -d Ubuntu-22.04"; change if yours has another name (wsl -l -v).
set DISTRO=Ubuntu-22.04
wsl -d %DISTRO% --cd "%~dp0." -- bash wsl-run.sh maak
echo.
pause
