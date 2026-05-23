@echo off
echo.
echo   Building Alofen v0.4.0 (MISRA-C Hardened)
echo   ==========================================
echo.

where gcc >nul 2>&1
if %errorlevel% neq 0 (
    echo   [ERROR] gcc not found. Install MinGW-w64.
    exit /b 1
)

if not exist build mkdir build

set SRC=src\tensor.c src\device.c src\conv.c src\onnx.c src\optimizer.c src\crypto.c src\safety.c
set FLAGS=-Wall -Wextra -O2 -Iinclude -lm

echo   [1/3] Compiling shared library...
gcc -shared %FLAGS% -o build\alofen.dll %SRC%
if %errorlevel% neq 0 ( echo   [FAIL] DLL build failed & exit /b 1 )
copy build\alofen.dll python\alofen\alofen.dll >nul

echo   [2/3] Compiling test binary...
gcc %FLAGS% -o build\test_basic.exe tests\test_basic.c %SRC%
if %errorlevel% neq 0 ( echo   [FAIL] test build failed & exit /b 1 )

echo   [3/3] Running tests...
build\test_basic.exe
if %errorlevel% neq 0 ( echo   [FAIL] tests failed & exit /b 1 )

echo.
echo   Build complete!
echo   - build\alofen.dll
echo   - build\test_basic.exe
echo   - python\alofen\alofen.dll
echo.
echo   Run: python examples\demo_conv_inference.py
echo.
