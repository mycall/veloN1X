@echo off
setlocal
set "verb=build"
if /I "%~1"=="check" set "verb=check"
if not "%~1"=="" if /I not "%~1"=="check" if /I not "%~1"=="build" exit /b 2
set "image_flags="
if /I "%~2"=="cubin" set "image_flags=--features n1x-cubin"
if not "%~2"=="" if not defined image_flags exit /b 2
if not "%~3"=="" exit /b 2
if not defined CUDA_PATH (
    echo CUDA_PATH must identify the Windows ARM64 CUDA Toolkit. 1>&2
    exit /b 1
)
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq tokens=*" %%i in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath`) do set "vsroot=%%i"
if not defined vsroot (
    echo Visual Studio ARM64 C++ build tools are required. 1>&2
    exit /b 1
)
call "%vsroot%\Common7\Tools\VsDevCmd.bat" -arch=arm64 -host_arch=arm64 -no_logo
if errorlevel 1 exit /b 1
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin\arm64;%PATH%"
pushd "%~dp0.."
cargo --config "build.rustc-wrapper=''" %verb% --locked --release --target aarch64-pc-windows-msvc --bin gb10_inference %image_flags%
set "result=%ERRORLEVEL%"
popd
exit /b %result%
