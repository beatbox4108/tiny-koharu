# Build tiny_koharu.wasm (<=16KB with embedded 2KB model) and native tiny_koharu.dll
param(
    [string]$Model = "f:\Programs\tiny-koharu\runs\128_v2_int8_2kb\v2_int8_2kb.tkh2",
    [string]$Zig = "W:\tools\zig\zig.exe"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Src = Join-Path $PSScriptRoot "tiny_koharu.c"

& $Py (Join-Path $Root "scripts\export_c_header.py") --model $Model --out (Join-Path $PSScriptRoot "model_weights.h")

& $Zig cc -target wasm32-freestanding -Oz -DTKH_EMBED_MODEL -nostdlib "-Wl,--no-entry" "-Wl,--export-dynamic" "-Wl,--strip-all" -o (Join-Path $PSScriptRoot "tiny_koharu.wasm") $Src
& $Zig cc -target wasm32-freestanding -Oz -nostdlib "-Wl,--no-entry" "-Wl,--export-dynamic" "-Wl,--strip-all" -o (Join-Path $PSScriptRoot "tiny_koharu_engine_only.wasm") $Src
& $Zig cc -target x86_64-windows-gnu -O3 -march=native -DTKH_EMBED_MODEL -shared -o (Join-Path $PSScriptRoot "tiny_koharu.dll") $Src

Get-ChildItem (Join-Path $PSScriptRoot "*.wasm"), (Join-Path $PSScriptRoot "*.dll") |
    Format-Table Name, Length, @{N='KB';E={[math]::Round($_.Length/1024, 2)}}
