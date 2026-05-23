@echo off
REM Alofen v0.2.0 Build Script (Windows)
REM Requires: gcc (MinGW or similar)

echo.
echo   Building Alofen v0.2.0 ...
echo.

REM Clean old builds
if exist alofen.dll del alofen.dll
if exist test_basic.exe del test_basic.exe

REM Compile shared library (DLL)
echo   [1/3] Compiling alofen.dll ...
gcc -shared -O2 -o alofen.dll src\tensor.c src\device.c -Iinclude -lm
if errorlevel 1 (
    echo   [ERROR] DLL build failed
    exit /b 1
)
echo   [OK] alofen.dll

REM Compile test
echo   [2/3] Compiling test_basic.exe ...
gcc -O2 -o test_basic.exe tests\test_basic.c src\tensor.c src\device.c -Iinclude -lm
if errorlevel 1 (
    echo   [ERROR] Test build failed
    exit /b 1
)
echo   [OK] test_basic.exe

REM Run test
echo   [3/3] Running tests ...
echo.
test_basic.exe
echo.
echo   Build complete!
echo.
