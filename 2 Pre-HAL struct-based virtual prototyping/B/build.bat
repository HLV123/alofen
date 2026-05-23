@echo off
REM ============================================
REM  Alofen Framework - Windows Build Script
REM  Usage:
REM    build.bat          - build alofen.dll
REM    build.bat test     - build + run tests
REM    build.bat clean    - clean build files
REM ============================================

if "%1"=="clean" goto clean
if "%1"=="test" goto test

:build
echo.
echo   [Alofen] Building...

if not exist build mkdir build

echo   Compiling tensor.c...
gcc -O2 -Wall -Wextra -std=c11 -Iinclude -c src/tensor.c -o build/tensor.o
if %errorlevel% neq 0 ( echo   FAIL: tensor.c & exit /b 1 )

echo   Compiling device.c...
gcc -O2 -Wall -Wextra -std=c11 -Iinclude -c src/device.c -o build/device.o
if %errorlevel% neq 0 ( echo   FAIL: device.c & exit /b 1 )

echo   Linking alofen.dll...
gcc -shared -o build/alofen.dll build/tensor.o build/device.o -lm
if %errorlevel% neq 0 ( echo   FAIL: linking & exit /b 1 )

copy build\alofen.dll python\alofen\alofen.dll >nul 2>&1

echo.
echo   [OK] Built build\alofen.dll
echo   [OK] Copied to python\alofen\alofen.dll
echo.
goto end

:test
call :build
echo   [Alofen] Building tests...
gcc -O2 -Wall -Wextra -std=c11 -Iinclude -o build/test_alofen.exe tests/test_basic.c -Lbuild -lalofen -lm
if %errorlevel% neq 0 ( echo   FAIL: test build & exit /b 1 )

copy build\alofen.dll build\alofen.dll >nul 2>&1
echo.
echo   [Alofen] Running tests...
echo.
build\test_alofen.exe
goto end

:clean
if exist build rmdir /s /q build
if exist python\alofen\alofen.dll del python\alofen\alofen.dll
echo   [OK] Cleaned
goto end

:end
