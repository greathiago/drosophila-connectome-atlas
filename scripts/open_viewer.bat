@echo off
setlocal
cd /d "%~dp0\.."
echo Launching NeuroAtlas 3D Connectome Explorer at http://127.0.0.1:8765/ ...
where python >nul 2>&1
if %errorlevel%==0 (
    python BrainAtlasViewer\serve.py --port 8765
) else (
    py -3 BrainAtlasViewer\serve.py --port 8765
)
endlocal
