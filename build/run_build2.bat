@echo off
cd /d "%~dp0"
del /q build.log build.err 2>nul
C:\Python314\python.exe -m PyInstaller --noconfirm --distpath "%~dp0dist" --workpath "%~dp0work" "%~dp0DVRMagicPortable.spec" 1> build.log 2> build.err
if errorlevel 1 (echo EXIT=1>> build.log) else (echo EXIT=0>> build.log)
