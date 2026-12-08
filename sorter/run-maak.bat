@echo off
rem Writes _app/bibliotheek.json + inbox.json for the app (appdata.py maak). Moves nothing.
rem Then syncs the Spotify genre playlists from that bibliotheek.json (spotify_sync.py --apply).
rem WSL distro from "wsl --install -d Ubuntu-22.04"; change if yours has another name (wsl -l -v).
set DISTRO=Ubuntu-22.04
set SPOTIFY_SYNC=%USERPROFILE%\Documents\GitHub\dj-active-learning-labeler\spotify\spotify_sync.py
wsl -d %DISTRO% --cd "%~dp0." -- bash wsl-run.sh maak
if errorlevel 1 (
  echo.
  echo maak failed: Spotify sync skipped.
  goto end
)
echo.
echo === Spotify sync ===
python "%SPOTIFY_SYNC%" --apply
:end
echo.
pause
