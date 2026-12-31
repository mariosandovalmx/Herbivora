@echo off
REM Install Herbivora with a CUDA PyTorch wheel matched to the NVIDIA driver.
cd /d "%~dp0"
call "%~dp0_install_windows.bat" cuda
exit /b %ERRORLEVEL%
