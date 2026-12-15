@echo off
setlocal enabledelayedexpansion
rem 2026-12-13 (Claude, M-041): build Mario's Maya fork (Z:\Maya\maya-fork, upstream v1.2.16 base) for this PC:
rem RTX 4080 SUPER (sm_89) + RTX 3080 20 GB (sm_86), Ryzen 7 9800X3D (AVX-512). Log: Z:\Maya\maya-fork-build.log
set L=Z:\Maya\maya-fork-build.log
set R=Z:\Maya\maya-fork
set CM=Z:\Maya\project-maya-1170\.venv\Scripts\cmake.exe
set PATH=Z:\Maya\project-maya-1170\.venv\Scripts;%PATH%
echo START %date% %time% > %L%
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%
%CM% -S %R% -B %R%\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=86;89" -DSTRATA_BUILD_TESTS=OFF >> %L% 2>&1
echo CONFIGURE EXIT %errorlevel% >> %L%
for %%T in (maya-ds4 maya-hy4 maya) do (
  %CM% --build %R%\build --target %%T -j 16 >> %L% 2>&1
  echo BUILD %%T EXIT !errorlevel! >> %L%
)
echo ALL_DONE %date% %time% >> %L%
