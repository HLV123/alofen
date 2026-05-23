@echo off
echo.
echo   Building Alofen v0.3.2
echo   ======================
echo.

where gcc >nul 2>&1
if %errorlevel% neq 0 (
    echo   [ERROR] gcc not found. Install MinGW-w64.
    exit /b 1
)

if not exist build mkdir build

echo   [1/3] Compiling shared library...
gcc -shared -O2 -o build\alofen.dll src\tensor.c src\device.c src\conv.c src\onnx.c src\optimizer.c src\crypto.c -Iinclude -lm
if %errorlevel% neq 0 ( echo   [FAIL] DLL build failed & exit /b 1 )
copy build\alofen.dll python\alofen\alofen.dll >nul

echo   [2/3] Compiling test binary...
gcc -O2 -o build\test_basic.exe tests\test_basic.c src\tensor.c src\device.c src\conv.c src\onnx.c src\optimizer.c src\crypto.c -Iinclude -lm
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
