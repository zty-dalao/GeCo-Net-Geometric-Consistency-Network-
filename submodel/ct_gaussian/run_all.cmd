@echo off
setlocal
pushd "%~dp0..\.."
if not defined VGS_PYTHON set "VGS_PYTHON=%USERPROFILE%\.conda\envs\r2_gaussian_cuda126\python.exe"
if not exist "%VGS_PYTHON%" set "VGS_PYTHON=python"
if not defined VSCMD_VER if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if defined VSCMD_VER set DISTUTILS_USE_SDK=1
"%VGS_PYTHON%" -u -m submodel.ct_gaussian.run %*
set result=%errorlevel%
popd
exit /b %result%
