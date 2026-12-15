# M-041 (Claude, 13 Dec): bit-identity check of MAYA_DS4_DOWN_EARLY (Codex change), from NOTES-M041.md. Log: Z:\Maya\down-early-check.log
$L = 'Z:\Maya\down-early-check.log'; "START $(Get-Date)" | Out-File $L
$exe = 'Z:\Maya\maya-fork\build\maya-ds4.exe'; $pack = 'Z:\Strata-dsv41-test\packs\ds-abiray-v027'
Set-Location Z:\Maya
$run = @('--pack', $pack, '--ids', '@Z:\Maya\prompt.ids', '--gpus', '0,1', '--tp', '1', '--threads', 'on', '--dspark', 'none', '--suffix-draft', '0',
         '--ssd-cache', 'auto', '--ssd-policy', 'lfu', '--reserve-mib', '1024', '--max-context', '32768')
$env:PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;' + $env:PATH
$env:MAYA_DS4_HC_FUSE = '1'; $env:MAYA_DS4_ROUTE_FUSE = '1'; $env:MAYA_DS4_RAM_SKIP_W = '0'; $env:MAYA_DS4_DOWN_EARLY = '1'; $env:DS4_PROF = '0'
foreach ($g in '0', '1') {
  $env:MAYA_DS4_GRAPHS = $g; "=== GRAPHS=$g" | Out-File $L -Append
  & $exe @run --down-early-check 128 2>&1 | Select-String -Pattern 'check|mismatch|identical|differ|error|tok/s' | % Line | Out-File $L -Append
  "EXIT $LASTEXITCODE" | Out-File $L -Append
}
"DONE $(Get-Date)" | Out-File $L -Append
