# Build all 5 release models (.tkh2, embedded .wasm, engine-only .wasm, and native .dll)
param(
    [string]$Zig = "W:\tools\zig\zig.exe"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py   = Join-Path $Root ".venv\Scripts\python.exe"
$Eng  = Join-Path $Root "engine"
$Src  = Join-Path $Eng "tiny_koharu.c"
$Rel  = Join-Path $Root "release"

$RelModels = Join-Path $Rel "models"
$RelOnnx   = Join-Path $Rel "onnx"
$RelWasm   = Join-Path $Rel "wasm"
$RelNative = Join-Path $Rel "native"
New-Item -ItemType Directory -Force -Path $RelModels, $RelOnnx, $RelWasm, $RelNative | Out-Null

$Specs = @(
    @{ Name = "tiny-koharu-e2k";       Src = "runs\60parts\60p_mixed_3ch_2kb.tkh2";        MaxSize = 128; MaxCh = 16  },
    @{ Name = "tiny-koharu-e2k-comic"; Src = "runs\60parts\60p_comic_yonly_2kb.tkh2";      MaxSize = 128; MaxCh = 16  },
    @{ Name = "tiny-koharu-e8k";       Src = "runs\scaling\scale_8kb.tkh2";                MaxSize = 128; MaxCh = 48  },
    @{ Name = "tiny-koharu-30k";       Src = "runs\scaling_256\scale_32kb_256.tkh2";       MaxSize = 256; MaxCh = 96  },
    @{ Name = "tiny-koharu-120k";      Src = "runs\scaling_256\scale_128kb_256.tkh2";      MaxSize = 256; MaxCh = 224 }
)

$FastFlags = @("-fno-math-errno", "-fno-trapping-math", "-fno-signed-zeros", "-ffp-contract=fast")

foreach ($s in $Specs) {
    $srcPath = Join-Path $Root $s.Src
    $dstTkh  = Join-Path $RelModels "$($s.Name).tkh2"
    Copy-Item -Force $srcPath $dstTkh

    # Export end-to-end ONNX (uint8 RGB [B,H,W,3] -> float32 score [B])
    $outOnnx = Join-Path $RelOnnx "$($s.Name).onnx"
    & $Py (Join-Path $Root "scripts\export_onnx.py") --model $dstTkh --out $outOnnx --img-size $s.MaxSize

    & $Py (Join-Path $Root "scripts\export_c_header.py") --model $dstTkh --out (Join-Path $Eng "model_weights.h")
    $outWasm = Join-Path $RelWasm "$($s.Name).wasm"
    # Use -O2 -msimd128 for 128px models and -O3 -msimd128 for 256px models
    $optFlag = if ($s.MaxSize -le 128) { "-O2" } else { "-O3" }
    & $Zig cc -target wasm32-freestanding $optFlag -msimd128 @FastFlags -DTKH_EMBED_MODEL "-DTKH_MAX_SIZE=$($s.MaxSize)" "-DTKH_MAX_CH=$($s.MaxCh)" -nostdlib "-Wl,--no-entry" "-Wl,--export-dynamic" "-Wl,--strip-all" -o $outWasm $Src
}

# Engine-only Wasm (SIMD128, supports all 5 models up to 256px / 224ch via tkh_score_with_model)
& $Zig cc -target wasm32-freestanding -O2 -msimd128 @FastFlags -DTKH_MAX_SIZE=256 -DTKH_MAX_CH=224 -nostdlib "-Wl,--no-entry" "-Wl,--export-dynamic" "-Wl,--strip-all" -o (Join-Path $RelWasm "tiny-koharu-engine.wasm") $Src

# Native Windows x86_64 DLL (portable x86_64_v3 = AVX2+FMA, supports all 5 models up to 256px / 224ch)
& $Py (Join-Path $Root "scripts\export_c_header.py") --model (Join-Path $RelModels "tiny-koharu-e2k.tkh2") --out (Join-Path $Eng "model_weights.h")
& $Zig cc -target x86_64-windows-gnu -O3 -mcpu=x86_64_v3 @FastFlags -DTKH_EMBED_MODEL -DTKH_MAX_SIZE=256 -DTKH_MAX_CH=224 -shared -o (Join-Path $RelNative "tiny_koharu.dll") $Src
Remove-Item -Force (Join-Path $RelNative "*.pdb"), (Join-Path $RelNative "*.lib") -ErrorAction SilentlyContinue
Copy-Item -Force (Join-Path $RelNative "tiny_koharu.dll") (Join-Path $Eng "tiny_koharu.dll")
Copy-Item -Force (Join-Path $Eng "tiny_koharu.h") (Join-Path $RelNative "tiny_koharu.h")
Copy-Item -Force (Join-Path $Eng "tiny_koharu.c") (Join-Path $RelNative "tiny_koharu.c")
Copy-Item -Force (Join-Path $Eng "tiny_koharu_cuda.cu") (Join-Path $RelNative "tiny_koharu_cuda.cu")

Write-Host "`n=== Release Models (.tkh2) ==="
Get-ChildItem $RelModels | Format-Table Name, Length, @{N='KB';E={[math]::Round($_.Length/1024, 2)}}
Write-Host "=== Release ONNX (.onnx) ==="
Get-ChildItem $RelOnnx | Format-Table Name, Length, @{N='KB';E={[math]::Round($_.Length/1024, 2)}}
Write-Host "=== Release Wasm (.wasm) ==="
Get-ChildItem $RelWasm | Format-Table Name, Length, @{N='KB';E={[math]::Round($_.Length/1024, 2)}}
Write-Host "=== Release Native (.dll / .h) ==="
Get-ChildItem $RelNative | Format-Table Name, Length, @{N='KB';E={[math]::Round($_.Length/1024, 2)}}
