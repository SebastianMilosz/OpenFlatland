@echo off
rem ---------------------------------------------------------------------------
rem Builds git-crypt.exe (GCC MinGW + CMake), runs the self-test and copies
rem the program into the install folder.
rem
rem Usage: build.bat [install folder]      default: tools\git-crypt\bin
rem
rem git-crypt writes the full path of the program into .git\config of every
rem repository it is used in, keep the install folder where it is.
rem ---------------------------------------------------------------------------
setlocal

set "HERE=%~dp0"
set "BUILD=%HERE%build"
set "INSTALL=%~1"
if "%INSTALL%"=="" set "INSTALL=%HERE%bin"

cmake -S "%HERE%." -B "%BUILD%" -G "MinGW Makefiles" || exit /b 1
cmake --build "%BUILD%" -j 8 || exit /b 1

"%BUILD%\git-crypt-selftest.exe" || exit /b 1

if not exist "%INSTALL%" mkdir "%INSTALL%"
copy /y "%BUILD%\git-crypt.exe" "%INSTALL%\" >nul || exit /b 1

echo.
echo git-crypt.exe installed in %INSTALL%
