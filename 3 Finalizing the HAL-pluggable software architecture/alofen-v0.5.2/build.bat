@echo off
echo.
echo   Building Alofen v0.5.1 (SIMD Accelerated)
echo   ============================================
echo.

where gcc >nul 2>&1
if %errorlevel% neq 0 (
    echo   [ERROR] gcc not found. Install MinGW-w64.
    exit /b 1
)

if not exist build mkdir build

set SRC=src\tensor.c src\device.c src\conv.c src\onnx.c src\optimizer.c src\crypto.c src\safety.c src\simd_kernels.c src\profiler.c
set FLAGS=-Wall -Wextra -O2 -mavx2 -mfma -Iinclude -lm

echo   [1/4] Compiling shared library (AVX2+FMA)...
gcc -shared %FLAGS% -o build\alofen.dll %SRC%
if %errorlevel% neq 0 ( echo   [FAIL] DLL build failed & exit /b 1 )
copy build\alofen.dll python\alofen\alofen.dll >nul

echo   [2/4] Compiling test binary...
gcc %FLAGS% -o build\test_basic.exe tests\test_basic.c %SRC%
if %errorlevel% neq 0 ( echo   [FAIL] test build failed & exit /b 1 )

echo   [3/4] Running tests...
build\test_basic.exe
if %errorlevel% neq 0 ( echo   [FAIL] tests failed & exit /b 1 )

echo   [4/4] Compiling SIMD benchmark...
gcc %FLAGS% -o build\benchmark_simd.exe tests\benchmark_simd.c src\simd_kernels.c
if %errorlevel% neq 0 ( echo   [FAIL] SIMD benchmark build failed & exit /b 1 )

echo.
echo   Build complete!
echo   - build\alofen.dll (AVX2+FMA accelerated)
echo   - build\test_basic.exe
echo   - build\benchmark_simd.exe
echo   - python\alofen\alofen.dll
echo.
echo   Run:
echo     build\benchmark_simd.exe          (SIMD benchmark)
echo     python playground.py              (quick demo)
echo     python run_play_update.py         (full deployment sim)
echo.
