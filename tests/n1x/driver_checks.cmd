@echo off
setlocal
if "%~2"=="" exit /b 2
set "n1x_ptx=%~f1"
set "n1x_output=%~f2"
if not exist "%n1x_ptx%\exl3_bench.ptx" exit /b 2
if not exist "%n1x_ptx%\gpu_batch.ptx" exit /b 2
if not defined CUDA_PATH exit /b 2
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq tokens=*" %%i in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath`) do set "n1x_vs=%%i"
if not defined n1x_vs exit /b 1
call "%n1x_vs%\Common7\Tools\VsDevCmd.bat" -arch=arm64 -host_arch=arm64 -no_logo
if errorlevel 1 exit /b 1
if not exist "%n1x_output%\" mkdir "%n1x_output%"
pushd "%n1x_output%" || exit /b 1
for %%t in (dense_keys step_staging) do (
    cl /nologo /EHsc /W4 /O2 /std:c++17 /I"%CUDA_PATH%\include" "%~dp0%%t.cpp" /link /libpath:"%CUDA_PATH%\lib\arm64" cuda.lib /out:%%t.exe
    if errorlevel 1 goto failed
)
dense_keys.exe "%n1x_ptx%\exl3_bench.ptx" "%n1x_ptx%\gpu_batch.ptx"
if errorlevel 1 goto failed
step_staging.exe
if errorlevel 1 goto failed
popd
exit /b 0
:failed
popd
exit /b 1
