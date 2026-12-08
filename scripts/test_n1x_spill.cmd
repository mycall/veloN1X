@echo off
setlocal
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq tokens=*" %%i in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath`) do set "vsroot=%%i"
if not defined vsroot exit /b 2
call "%vsroot%\Common7\Tools\VsDevCmd.bat" -arch=arm64 -host_arch=arm64 -no_logo
if errorlevel 1 exit /b 2
pushd "%~dp0.."
if not exist target mkdir target
set "PATH=%CUDA_PATH%\bin\arm64;%PATH%"
cl /nologo /EHsc /O2 /I"%CUDA_PATH%\include" /c native\n1x_budget.cpp /Fotarget\n1x_probe_budget.obj 1>&2
if errorlevel 1 exit /b 2
"%CUDA_PATH%\bin\nvcc.exe" --use-local-env -arch=sm_121 -std=c++17 -O2 -Xcompiler=/Zc:preprocessor native\n1x_spill_probe.cu target\n1x_probe_budget.obj -L"%CUDA_PATH%\lib\arm64" -lcuda -ldxgi -lpsapi -lpdh -o target\n1x_spill_probe.exe 1>&2
if errorlevel 1 exit /b 2
target\n1x_spill_probe.exe %1 %2
set "rc=%errorlevel%"
popd
exit /b %rc%
