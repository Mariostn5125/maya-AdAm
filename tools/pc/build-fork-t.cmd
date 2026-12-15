@echo off
setlocal enabledelayedexpansion
rem 2026-12-13 (Claude, M-041): build Mario's Maya fork (Z:\Maya\maya-fork, upstream v1.2.16 base) for this PC:
rem RTX 4080 SUPER (sm_89) + RTX 3080 20 GB (sm_86), Ryzen 7 9800X3D (AVX-512). Targets from TARGETS (default maya-ds4). Log: Z:\Maya\maya-fork-build.log
set L=Z:\Maya\maya-fork-build.log
if "%TARGETS%"=="" set TARGETS=maya-ds4
set R=Z:\Maya\maya-fork
set CM=Z:\Maya\project-maya-1170\.venv\Scripts\cmake.exe
set PATH=Z:\Maya\project-maya-1170\.venv\Scripts;%PATH%
echo START %date% %time% > %L%
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%
rem (configured already)

for %%T in (%TARGETS%) do (
  %CM% --build %R%\build --target %%T -j 16 >> %L% 2>&1
  echo BUILD %%T EXIT !errorlevel! >> %L%
)
echo ALL_DONE %date% %time% >> %L%
