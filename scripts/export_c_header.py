"""Generate engine/model_weights.h embedding a .tkh2 binary as a C byte array."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(r"f:\Programs\tiny-koharu\runs\128_v2_int8_2kb\v2_int8_2kb.tkh2"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"f:\Programs\tiny-koharu\engine\model_weights.h"),
    )
    args = parser.parse_args()

    data = args.model.read_bytes()
    lines = [
        "/* Auto-generated from " + args.model.name + " */",
        "#pragma once",
        "#include <stdint.h>",
        f"#define TKH_EMBEDDED_MODEL_SIZE {len(data)}",
        "static const uint8_t TKH_EMBEDDED_MODEL[TKH_EMBEDDED_MODEL_SIZE] = {",
    ]
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(data):,} bytes embedded)")


if __name__ == "__main__":
    main()
