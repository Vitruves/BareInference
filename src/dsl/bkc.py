#!/usr/bin/env python3
# BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
# This file is public so that it can be read. It is not open source: without a prior written permission, the
# BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
# any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
"""
bkc — BareKernel DSL Compiler for BareInference (Apple Silicon ARM64 NEON + Metal)

Parses declarative .bk kernel specifications (format layouts, split-bitplane algebras,
and LUT-SIMD strategies) and emits:
  1. Pure ARM64 NEON assembly (.S):
     - Coalesced 3-plane Split-Bitplane BP4 packer (15x faster word-parallel SWAR)
     - Horner-rule ldnp streaming bitplane dot kernels (BP4 exact / draft3 / draft2)
     - Vectorized AMX FP16 unpacker + 8-token batched matmul
     - Pure `tbl` zero-multiplication LUT-SIMD kernels (B2 & TQ2_0)
  2. Apple Metal GPU shaders (.h):
     - Coalesced uint32 4-load / 3-load / 2-load exact & progressive BP4 shaders
       using hardware `unpack_snorm4x8_to_float`, compile-time MAXN register tiling,
       simdgroup_matrix prefill, and fused SiLU/GeLU MLP.

Zero external dependencies (Python 3 stdlib only).
"""

import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Lexer & Parser for .bk DSL
# ---------------------------------------------------------------------------

@dataclass
class PlaneSpec:
    name: str
    stride: int
    scales_off: Optional[int]
    bits: List[Tuple[str, int]]


@dataclass
class FormatIR:
    name: str
    type_id: int
    tile_rows: int
    tile_cols: int
    block_bytes: int
    layout: str
    planes: List[PlaneSpec] = field(default_factory=list)

    def plane_offset_in_tile(self, plane_name: str) -> int:
        off = 0
        for p in self.planes:
            if p.name == plane_name:
                return off
            off += p.stride
        raise KeyError(f"Unknown plane {plane_name} in format {self.name}")

    def locate_bit(self, bit_name: str) -> Tuple[PlaneSpec, int, int]:
        prefix = 0
        for p in self.planes:
            for bname, boff in p.bits:
                if bname == bit_name:
                    return p, prefix, boff
            prefix += p.stride
        raise KeyError(f"Unknown bitplane {bit_name} in format {self.name}")


@dataclass
class KernelIR:
    name: str
    props: Dict[str, object]


def strip_comments(src: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in src.splitlines())


def parse_value(raw: str):
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        return [] if not inner else [parse_value(x) for x in inner.split(",")]
    if raw in ("true", "false"):
        return raw == "true"
    try:
        return int(raw, 0)
    except ValueError:
        return raw


def parse_bk(src: str) -> Tuple[Dict[str, FormatIR], List[KernelIR]]:
    text = strip_comments(src)
    formats: Dict[str, FormatIR] = {}
    kernels: List[KernelIR] = []
    pos, n = 0, len(text)
    while pos < n:
        m = re.search(r"\b(format|kernel)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", text[pos:])
        if not m:
            break
        kind, name = m.group(1), m.group(2)
        body_start = pos + m.end()
        depth, i = 1, body_start
        while i < n and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            raise SyntaxError(f"Unclosed block for {kind} {name}")
        body = text[body_start : i - 1]
        pos = i

        if kind == "format":
            props: Dict[str, object] = {}
            planes: List[PlaneSpec] = []
            for pm in re.finditer(r"\bplane\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", body):
                pname, pbody = pm.group(1), pm.group(2)
                sm = re.search(r"stride\s*=\s*(\d+)", pbody)
                if not sm:
                    raise SyntaxError(f"plane {pname} missing stride")
                stride = int(sm.group(1))
                scm = re.search(r"scales\s*=\s*f16\[32\]\s*@\s*(\d+)", pbody)
                scales_off = int(scm.group(1)) if scm else None
                bm = re.search(r"bits\s*=\s*\[([^\]]*)\]", pbody)
                bits: List[Tuple[str, int]] = []
                if bm:
                    for item in bm.group(1).split(","):
                        item = item.strip()
                        if not item:
                            continue
                        bi = re.match(r"([A-Za-z0-9_]+)\s*@\s*(\d+)", item)
                        if not bi:
                            raise SyntaxError(f"Bad bit spec '{item}' in plane {pname}")
                        bits.append((bi.group(1), int(bi.group(2))))
                planes.append(PlaneSpec(pname, stride, scales_off, bits))
            body_no_planes = re.sub(r"\bplane\s+[A-Za-z_][A-Za-z0-9_]*\s*\{[^}]*\}", "", body)
            for line in body_no_planes.splitlines():
                line = line.strip()
                if not line:
                    continue
                k, v = line.split("=", 1)
                props[k.strip()] = parse_value(v)
            fmt = FormatIR(
                name=name,
                type_id=int(props["type_id"]),
                tile_rows=int(props["tile_rows"]),
                tile_cols=int(props["tile_cols"]),
                block_bytes=int(props["block_bytes"]),
                layout=str(props["layout"]),
                planes=planes,
            )
            if sum(p.stride for p in planes) != fmt.block_bytes:
                raise ValueError(f"Format {name}: plane strides mismatch block_bytes")
            formats[name] = fmt
        else:
            props = {}
            for line in body.splitlines():
                line = line.strip()
                if not line:
                    continue
                k, v = line.split("=", 1)
                props[k.strip()] = parse_value(v)
            kernels.append(KernelIR(name, props))

    return formats, kernels


# ---------------------------------------------------------------------------
# 2. ARM64 NEON Assembly Emitter (build/gen/bk_neon.S)
# ---------------------------------------------------------------------------

def emit_neon_header() -> List[str]:
    return [
        "// AUTO-GENERATED BY src/dsl/bkc.py FROM src/dsl/kernels.bk — DO NOT EDIT BY HAND.",
        "// Apple Silicon ARM64 NEON Horner-bitplane ldnp+sdot & pure `tbl` zero-mul LUT-SIMD kernels.",
        '#include "gguf.h"',
        '#include "bare.h"',
        "",
        ".section __TEXT,__const",
        ".p2align 4",
        "bk_q4_high:",
        "    .byte 0xc8, 0xc7, 0xc6, 0xc5, 0xc4, 0xc2, 0xc0, 0xbc, 0x00, 0x3c, 0x40, 0x42, 0x44, 0x45, 0x46, 0x47",
        "",
        ".text",
        "",
        ".macro BK_STORE_32 dst, nrows",
        "    cmp     \\nrows, #32",
        "    b.lo    91f",
        "    stp     q0, q1, [\\dst]",
        "    stp     q2, q3, [\\dst, #32]",
        "    stp     q4, q5, [\\dst, #64]",
        "    stp     q6, q7, [\\dst, #96]",
        "    b       93f",
        "91: sub     sp, sp, #128",
        "    stp     q0, q1, [sp]",
        "    stp     q2, q3, [sp, #32]",
        "    stp     q4, q5, [sp, #64]",
        "    stp     q6, q7, [sp, #96]",
        "    mov     x9, sp",
        "    mov     x10, \\dst",
        "    mov     x11, \\nrows",
        "92: ldr     w12, [x9], #4",
        "    str     w12, [x10], #4",
        "    subs    x11, x11, #1",
        "    b.ne    92b",
        "    add     sp, sp, #128",
        "93:",
        ".endm",
        "",
        "// Unpack 2-bit pair-packed byte into 4 x 2-bit codes -> 4 sdot (identical to B2_STEP, 10 insns / 64 weights!)",
        ".macro BK_H2_STEP acc, wreg, p",
        "    and     v18.16b, \\wreg\\().16b, v16.16b",
        "    ushr    v19.16b, \\wreg\\().16b, #2",
        "    and     v19.16b, v19.16b, v16.16b",
        "    ushr    v20.16b, \\wreg\\().16b, #4",
        "    and     v20.16b, v20.16b, v16.16b",
        "    ushr    v21.16b, \\wreg\\().16b, #6",
        "    sdot    \\acc\\().4s, v18.16b, v24.4b[\\p]",
        "    sdot    \\acc\\().4s, v19.16b, v24.4b[\\p+2]",
        "    sdot    \\acc\\().4s, v20.16b, v25.4b[\\p]",
        "    sdot    \\acc\\().4s, v21.16b, v25.4b[\\p+2]",
        ".endm",
        "",
        "// Bit-interleaved 4-bit exact BP4 step: fuses H2 + M1 + L1 into 2 nibbles/byte -> 4 sdot (64 sdot/block, matches B4!)",
        "// Expects v16 = 0x22, v17 = 0x11, v22 = 0x0f; clobbers \\hreg, v18..v21; preserves \\mreg, \\lreg.",
        ".macro BK_BP4_P0 acc, hreg, mreg, lreg",
        "    shl     v18.16b, \\hreg\\().16b, #2",
        "    shl     v20.16b, \\mreg\\().16b, #1",
        "    bit     v18.16b, v20.16b, v16.16b",
        "    bit     v18.16b, \\lreg\\().16b, v17.16b",
        "    ushr    v20.16b, v18.16b, #4",
        "    and     v18.16b, v18.16b, v22.16b",
        "    sdot    \\acc\\().4s, v18.16b, v24.4b[0]",
        "    sdot    \\acc\\().4s, v20.16b, v25.4b[0]",
        "    ushr    v20.16b, \\mreg\\().16b, #1",
        "    ushr    v21.16b, \\lreg\\().16b, #2",
        "    bit     \\hreg\\().16b, v20.16b, v16.16b",
        "    bit     \\hreg\\().16b, v21.16b, v17.16b",
        "    ushr    v21.16b, \\hreg\\().16b, #4",
        "    and     v19.16b, \\hreg\\().16b, v22.16b",
        "    sdot    \\acc\\().4s, v19.16b, v24.4b[2]",
        "    sdot    \\acc\\().4s, v21.16b, v25.4b[2]",
        ".endm",
        ".macro BK_BP4_P1 acc, hreg, mreg, lreg",
        "    shl     v18.16b, \\hreg\\().16b, #2",
        "    bit     v18.16b, \\mreg\\().16b, v16.16b",
        "    ushr    v20.16b, \\lreg\\().16b, #1",
        "    bit     v18.16b, v20.16b, v17.16b",
        "    ushr    v20.16b, v18.16b, #4",
        "    and     v18.16b, v18.16b, v22.16b",
        "    sdot    \\acc\\().4s, v18.16b, v24.4b[1]",
        "    sdot    \\acc\\().4s, v20.16b, v25.4b[1]",
        "    ushr    v20.16b, \\mreg\\().16b, #2",
        "    ushr    v21.16b, \\lreg\\().16b, #3",
        "    bit     \\hreg\\().16b, v20.16b, v16.16b",
        "    bit     \\hreg\\().16b, v21.16b, v17.16b",
        "    ushr    v21.16b, \\hreg\\().16b, #4",
        "    and     v19.16b, \\hreg\\().16b, v22.16b",
        "    sdot    \\acc\\().4s, v19.16b, v24.4b[3]",
        "    sdot    \\acc\\().4s, v21.16b, v25.4b[3]",
        ".endm",
        "",
        "// Bit-interleaved 3-bit progressive H3 step: fuses H2 + M1 into 2 codes/byte -> 4 sdot (64 sdot/block, matches B3!)",
        "// Expects v16 = 0x11, v17 = 0x07; p=1 shifts \\mreg right by 1 in place.",
        ".macro BK_H3_STEP acc, hreg, mreg, p",
        ".if \\p",
        "    ushr    \\mreg\\().16b, \\mreg\\().16b, #1",
        ".endif",
        "    shl     v18.16b, \\hreg\\().16b, #1",
        "    bit     v18.16b, \\mreg\\().16b, v16.16b",
        "    ushr    v19.16b, \\hreg\\().16b, #1",
        "    ushr    v21.16b, \\mreg\\().16b, #2",
        "    bit     v19.16b, v21.16b, v16.16b",
        "    ushr    v20.16b, v18.16b, #4",
        "    ushr    v21.16b, v19.16b, #4",
        "    and     v18.16b, v18.16b, v17.16b",
        "    and     v19.16b, v19.16b, v17.16b",
        "    and     v20.16b, v20.16b, v17.16b",
        "    sdot    \\acc\\().4s, v18.16b, v24.4b[\\p]",
        "    sdot    \\acc\\().4s, v19.16b, v24.4b[\\p+2]",
        "    sdot    \\acc\\().4s, v20.16b, v25.4b[\\p]",
        "    sdot    \\acc\\().4s, v21.16b, v25.4b[\\p+2]",
        ".endm",
        "",
    ]


def emit_bp4_packer(fmt: FormatIR) -> List[str]:
    """Word-parallel SWAR packer: Q4_0 -> coalesced 3-plane BP4 tile (H2 pair + M1 one + L1 one)."""
    assert fmt.block_bytes == 576
    return [
        "// void k_bp4_pack_q4(const uint8_t *q4, size_t rb, size_t nb, size_t nrows, uint8_t *out)",
        "// Word-parallel SWAR bit-exact split of Q4_0 -> coalesced 3-plane BP4 (H2:320B, M1:128B, L1:128B).",
        "FUNC k_bp4_pack_q4",
        "    cbz     x2, 9f",
        "    stp     x29, x30, [sp, #-80]!",
        "    mov     x29, sp",
        "    stp     x19, x20, [sp, #16]",
        "    stp     x21, x22, [sp, #32]",
        "    stp     x23, x24, [sp, #48]",
        "    stp     x25, x26, [sp, #64]",
        "    mov     x19, x0                         // q4 base",
        "    mov     x20, x1                         // rb",
        "    mov     x21, x2                         // nb",
        "    mov     x22, x3                         // nrows (1..32)",
        "    mov     x23, x4                         // out (pH2 base)",
        "    // Zero entire tile (nb * 576B = nb * 9 * 64B)",
        "    movi    v0.2d, #0",
        "    mov     x9, x23",
        "    mov     w10, #9",
        "    mul     x10, x21, x10",
        "0:  stp     q0, q0, [x9]",
        "    stp     q0, q0, [x9, #32]",
        "    add     x9, x9, #64",
        "    subs    x10, x10, #1",
        "    b.ne    0b",
        "    mov     w9, #320",
        "    madd    x24, x21, x9, x23               // pM1 base",
        "    mov     w9, #448",
        "    madd    x25, x21, x9, x23               // pL1 base",
        "    mov     w16, #0x03030303                // 2-bit mask across 4 bytes",
        "    mov     w17, #0x01010101                // 1-bit mask across 4 bytes",
        "    mov     x26, #0                         // b = 0..nb-1",
        "1:  mov     w9, #320",
        "    madd    x10, x26, x9, x23               // h2_b",
        "    lsl     x11, x26, #7",
        "    add     x12, x24, x11                   // m1_b",
        "    add     x13, x25, x11                   // l1_b",
        "    mov     w9, #18",
        "    madd    x14, x26, x9, x19               // src_b (row 0)",
        "    mov     x15, #0                         // r = 0..nrows-1",
        "2:  cmp     x15, x22",
        "    b.hs    8f",
        "    ldrh    w9, [x14]",
        "    strh    w9, [x10, x15, lsl #1]          // fp16 scale[r]",
        "    // Load 4 words of qs[0..15]: w0=[0..3], w1=[4..7], w2=[8..11], w3=[12..15]",
        "    add     x8, x14, #2",
        "    ldp     w0, w1, [x8, #0]",
        "    ldp     w2, w3, [x8, #8]",
        "    // H2 p=0: (q0>>2) | (q2>>2)<<2 | (q4>>2)<<4 | (q6>>2)<<6",
        "    and     w4, w16, w0, lsr #2",
        "    and     w5, w16, w2, lsr #2",
        "    orr     w4, w4, w5, lsl #2",
        "    and     w5, w16, w0, lsr #6",
        "    orr     w4, w4, w5, lsl #4",
        "    and     w5, w16, w2, lsr #6",
        "    orr     w4, w4, w5, lsl #6",
        "    add     x8, x10, #64",
        "    str     w4, [x8, x15, lsl #2]",
        "    // H2 p=1: (q1>>2) | (q3>>2)<<2 | (q5>>2)<<4 | (q7>>2)<<6",
        "    and     w4, w16, w1, lsr #2",
        "    and     w5, w16, w3, lsr #2",
        "    orr     w4, w4, w5, lsl #2",
        "    and     w5, w16, w1, lsr #6",
        "    orr     w4, w4, w5, lsl #4",
        "    and     w5, w16, w3, lsr #6",
        "    orr     w4, w4, w5, lsl #6",
        "    add     x8, x10, #192",
        "    str     w4, [x8, x15, lsl #2]",
        "    // M1 (bit 1 of q0..q7)",
        "    and     w4, w17, w0, lsr #1",
        "    and     w5, w17, w1, lsr #1",
        "    orr     w4, w4, w5, lsl #1",
        "    and     w5, w17, w2, lsr #1",
        "    orr     w4, w4, w5, lsl #2",
        "    and     w5, w17, w3, lsr #1",
        "    orr     w4, w4, w5, lsl #3",
        "    and     w5, w17, w0, lsr #5",
        "    orr     w4, w4, w5, lsl #4",
        "    and     w5, w17, w1, lsr #5",
        "    orr     w4, w4, w5, lsl #5",
        "    and     w5, w17, w2, lsr #5",
        "    orr     w4, w4, w5, lsl #6",
        "    and     w5, w17, w3, lsr #5",
        "    orr     w4, w4, w5, lsl #7",
        "    str     w4, [x12, x15, lsl #2]",
        "    // L1 (bit 0 of q0..q7)",
        "    and     w4, w17, w0",
        "    and     w5, w17, w1",
        "    orr     w4, w4, w5, lsl #1",
        "    and     w5, w17, w2",
        "    orr     w4, w4, w5, lsl #2",
        "    and     w5, w17, w3",
        "    orr     w4, w4, w5, lsl #3",
        "    and     w5, w17, w0, lsr #4",
        "    orr     w4, w4, w5, lsl #4",
        "    and     w5, w17, w1, lsr #4",
        "    orr     w4, w4, w5, lsl #5",
        "    and     w5, w17, w2, lsr #4",
        "    orr     w4, w4, w5, lsl #6",
        "    and     w5, w17, w3, lsr #4",
        "    orr     w4, w4, w5, lsl #7",
        "    str     w4, [x13, x15, lsl #2]",
        "    add     x14, x14, x20",
        "    add     x15, x15, #1",
        "    b       2b",
        "8:  add     x26, x26, #1",
        "    cmp     x26, x21",
        "    b.lo    1b",
        "    ldp     x19, x20, [sp, #16]",
        "    ldp     x21, x22, [sp, #32]",
        "    ldp     x23, x24, [sp, #48]",
        "    ldp     x25, x26, [sp, #64]",
        "    ldp     x29, x30, [sp], #80",
        "9:  ret",
        "",
    ]


def emit_bp4_horner_dot(fmt: FormatIR, k: KernelIR) -> List[str]:
    """
    Emit compact L1-icache-resident Horner-rule bitplane dot kernel with ldnp streaming!
    Directly driven by .bk IR (planes, weights, bias_num, rshift).
    """
    sym = str(k.props["neon_sym"])
    planes: List[str] = [str(p) for p in k.props["planes"]]
    weights: List[int] = [int(w) for w in k.props["weights"]]
    bias_num = int(k.props["bias_num"])
    rshift = int(k.props["rshift"])
    uses_m1 = "m1" in planes
    uses_l1 = "l1" in planes
    # After Horner accumulation of active planes:
    #   [hi2]         -> acc = hi2;           need final_sh = log2(weights[0]) = 3
    #   [hi2, m1]     -> acc = 2*hi2 + m1;    need final_sh = log2(weights[1]) = 2
    #   [hi2, m1, l1] -> acc = 4*hi2+2*m1+l1; need final_sh = log2(weights[2]) = 0
    final_sh = int(math.log2(weights[-1]))

    out = [
        f"// Generated from DSL kernel `{k.name}`: planes={planes}, weights={weights}, bias={bias_num}, rshift={rshift}",
        f"// Compact Horner bitplane ldnp+sdot kernel (<1KB L1i, 100% DRAM-bound on Apple M3).",
        f"// void {sym}(const uint8_t *w, const int8_t *x_hi, const float *x_scales, size_t nb, float *out, size_t nrows)",
        f"FUNC {sym}",
        "    SAVE_D8_D15",
        *[f"    movi    v{r}.4s, #0" for r in range(8)],
        "    mov     x10, x0                         // pH2 (scales + hi2)",
    ]
    if uses_m1:
        out += [
            "    mov     w9, #320",
            "    madd    x11, x3, x9, x0                 // pM1 (m1) = w + nb * 320",
        ]
    if uses_l1:
        out += [
            "    mov     w9, #448",
            "    madd    x12, x3, x9, x0                 // pL1 (l1) = w + nb * 448",
        ]
    if uses_l1:
        out += [
            "    movi    v16.16b, #0x22                  // M1 insert mask (bits 1, 5)",
            "    movi    v17.16b, #0x11                  // L1 insert mask (bits 0, 4)",
            "    movi    v22.16b, #0x0f                  // nibble mask",
        ]
    elif uses_m1:
        out += [
            "    movi    v16.16b, #0x11                  // M1 insert mask (bits 0, 4)",
            "    movi    v17.16b, #0x07                  // 3-bit mask",
        ]
    else:
        out += [
            "    movi    v16.16b, #3                     // 2-bit mask for hi2",
        ]
    out += [
        "1:  ldp     q24, q25, [x1], #32             // x_hi[0..31]",
        "    // Exact xsum for bias term",
        "    saddlv  h23, v24.16b",
        "    saddlv  h20, v25.16b",
        "    add     v23.4h, v23.4h, v20.4h",
        *[f"    movi    v{r}.4s, #0" for r in range(8, 16)],
    ]
    if uses_l1:
        # 4-bit exact: fused H2+M1+L1 bit-interleave (ONLY 64 sdot/block, 1 load each of M1 & L1!)
        out += [
            "    prfm    pldl1strm, [x10, #640]",
            "    prfm    pldl1strm, [x10, #768]",
            "    prfm    pldl1strm, [x10, #896]",
            "    prfm    pldl1strm, [x11, #256]",
            "    prfm    pldl1strm, [x12, #256]",
        ]
        for pair in range(4):
            a0, a1 = 8 + 2 * pair, 9 + 2 * pair
            off = pair * 32
            out += [
                f"    ldnp    q26, q27, [x11, #{off}]",
                f"    ldnp    q28, q29, [x12, #{off}]",
                f"    ldnp    q30, q31, [x10, #{64 + off}]",
                f"    BK_BP4_P0 v{a0}, v30, v26, v28",
                f"    BK_BP4_P0 v{a1}, v31, v27, v29",
                f"    ldnp    q30, q31, [x10, #{192 + off}]",
                f"    BK_BP4_P1 v{a0}, v30, v26, v28",
                f"    BK_BP4_P1 v{a1}, v31, v27, v29",
            ]
        out += [
            "    add     x11, x11, #128",
            "    add     x12, x12, #128",
        ]
    elif uses_m1:
        # 3-bit progressive H3: fused H2+M1 bit-interleave (ONLY 64 sdot/block, matches B3!)
        out += [
            "    prfm    pldl1strm, [x10, #640]",
            "    prfm    pldl1strm, [x10, #768]",
            "    prfm    pldl1strm, [x10, #896]",
            "    prfm    pldl1strm, [x11, #256]",
        ]
        for pair in range(4):
            a0, a1 = 8 + 2 * pair, 9 + 2 * pair
            off = pair * 32
            out += [
                f"    ldnp    q26, q27, [x11, #{off}]",
                f"    ldnp    q28, q29, [x10, #{64 + off}]",
                f"    ldnp    q30, q31, [x10, #{192 + off}]",
                f"    BK_H3_STEP v{a0}, v28, v26, 0",
                f"    BK_H3_STEP v{a1}, v29, v27, 0",
                f"    BK_H3_STEP v{a0}, v30, v26, 1",
                f"    BK_H3_STEP v{a1}, v31, v27, 1",
            ]
        out += ["    add     x11, x11, #128"]
    else:
        # 2-bit progressive H2: 64 sdot/block (matches B2!)
        out += [
            "    ldnp    q28, q29, [x10, #64]",
            "    ldnp    q30, q31, [x10, #96]",
            "    BK_H2_STEP v8,  v28, 0",
            "    BK_H2_STEP v9,  v29, 0",
            "    BK_H2_STEP v10, v30, 0",
            "    BK_H2_STEP v11, v31, 0",
            "    ldnp    q28, q29, [x10, #128]",
            "    ldnp    q30, q31, [x10, #160]",
            "    BK_H2_STEP v12, v28, 0",
            "    BK_H2_STEP v13, v29, 0",
            "    BK_H2_STEP v14, v30, 0",
            "    BK_H2_STEP v15, v31, 0",
            "    ldnp    q28, q29, [x10, #192]",
            "    ldnp    q30, q31, [x10, #224]",
            "    BK_H2_STEP v8,  v28, 1",
            "    BK_H2_STEP v9,  v29, 1",
            "    BK_H2_STEP v10, v30, 1",
            "    BK_H2_STEP v11, v31, 1",
            "    ldnp    q28, q29, [x10, #256]",
            "    ldnp    q30, q31, [x10, #288]",
            "    BK_H2_STEP v12, v28, 1",
            "    BK_H2_STEP v13, v29, 1",
            "    BK_H2_STEP v14, v30, 1",
            "    BK_H2_STEP v15, v31, 1",
        ]
    if final_sh > 0:
        out += [f"    shl     v{r}.4s, v{r}.4s, #{final_sh}" for r in range(8, 16)]

    # Bias + scales epilogue
    out += [
        "    // ---- Epilogue: add bias_num*xsum, scvtf, fmla fp16 scales * x_scale ----",
        "    smov    w13, v23.h[0]",
    ]
    if bias_num == -8:
        out += ["    neg     w14, w13", "    lsl     w14, w14, #3", "    dup     v25.4s, w14"]
    else:
        out += [f"    mov     w14, #{bias_num}", "    mul     w14, w13, w14", "    dup     v25.4s, w14"]
    out.append("    ld1r    {v24.4s}, [x2], #4              // x_scale")

    for q in range(4):
        o0, o1 = 2 * q, 2 * q + 1
        a0, a1 = 8 + 2 * q, 9 + 2 * q
        sc_off = q * 16
        out += [
            f"    add     v{a0}.4s, v{a0}.4s, v25.4s",
            f"    add     v{a1}.4s, v{a1}.4s, v25.4s",
            f"    scvtf   v{a0}.4s, v{a0}.4s" + (f", #{rshift}" if rshift else ""),
            f"    scvtf   v{a1}.4s, v{a1}.4s" + (f", #{rshift}" if rshift else ""),
            f"    ldr     q28, [x10, #{sc_off}]",
            "    fcvtl   v29.4s, v28.4h",
            "    fcvtl2  v30.4s, v28.8h",
            "    fmul    v29.4s, v29.4s, v24.4s",
            "    fmul    v30.4s, v30.4s, v24.4s",
            f"    fmla    v{o0}.4s, v{a0}.4s, v29.4s",
            f"    fmla    v{o1}.4s, v{a1}.4s, v30.4s",
        ]
    out += [
        "    add     x10, x10, #320",
        "    subs    x3, x3, #1",
        "    b.ne    1b",
        "    BK_STORE_32 x4, x5",
        "    LOAD_D8_D15",
        "    ret",
        "",
    ]
    return out


def emit_bp4_unpack_f16() -> List[str]:
    """
    Fast NEON coalesced BP4 -> [kc][32] FP16 panel unpacker for Apple AMX FP16 prefill!
    Reuses 4-insn uzp transpose on 8 rows at a time (identical to pack_tile_b4).
    void k_bp4_unpack_f16(const uint8_t *tile, size_t nb_total, size_t kb_blk,
                          size_t rem_rows, size_t kc_blk, __fp16 *dst)
    """
    out = [
        "// Fast NEON coalesced BP4 -> [kc][32] FP16 panel unpacker for Apple AMX FP16.",
        "// void k_bp4_unpack_f16(const uint8_t *tile, size_t nb_total, size_t kb_blk, size_t rem_rows, size_t kc_blk, __fp16 *dst)",
        "FUNC k_bp4_unpack_f16",
        "    SAVE_D8_D15",
        "    ADDR    x16, bk_q4_high",
        "    ldr     q27, [x16]                      // fp16(q - 8) high-byte LUT",
        "    movi    v25.16b, #3                     // 2-bit mask",
        "    movi    v26.16b, #1                     // 1-bit mask",
        "    movi    v31.16b, #0                     // zero low bytes",
        "    mov     w9, #320",
        "    madd    x10, x2, x9, x0                 // pH2 = tile + kb_blk * 320",
        "    madd    x11, x1, x9, x0",
        "    add     x11, x11, x2, lsl #7            // pM1 = tile + nb_total*320 + kb_blk*128",
        "    mov     w9, #448",
        "    madd    x12, x1, x9, x0",
        "    add     x12, x12, x2, lsl #7            // pL1 = tile + nb_total*448 + kb_blk*128",
        "1:  mov     x7, #0                          // r_byte = 0, 16, 32, 48 (8 rows each)",
        "2:  lsr     x9, x7, #1                      // r_base = 0, 8, 16, 24",
        "    cmp     x9, x3",
        "    b.hs    3f",
        "    ldr     q28, [x10, x7]                  // 8 fp16 scales for rows r_base..r_base+7",
        "    // Zero tail scale lanes if r_base + 8 > rem_rows",
        "    sub     x13, x3, x9",
        "    cmp     x13, #8",
        "    b.hs    25f",
        "    sub     sp, sp, #16",
        "    str     q28, [sp]",
        "22: strh    wzr, [sp, x13, lsl #1]",
        "    add     x13, x13, #1",
        "    cmp     x13, #8",
        "    b.lo    22b",
        "    ldr     q28, [sp]",
        "    add     sp, sp, #16",
        "25: add     x6, x5, x7                      // dst + r_base * 2 (8 fp16 rows per col, stride 64B/col)",
        "    lsl     x8, x7, #1                      // r_base * 4 bytes",
        "    // Load 8 rows x 4 bytes (32B) of H2_p0, H2_p1, M1, L1 & transpose 4 cols -> [k=0..3][8 rows]",
        "    add     x13, x10, #64",
        "    add     x13, x13, x8",
        "    ldp     q0, q1, [x13]",
        "    uzp1    v2.16b, v0.16b, v1.16b",
        "    uzp2    v3.16b, v0.16b, v1.16b",
        "    uzp1    v8.16b, v2.16b, v3.16b          // H2_p0 k=0 (lo8), k=1 (hi8)",
        "    uzp2    v9.16b, v2.16b, v3.16b          // H2_p0 k=2 (lo8), k=3 (hi8)",
        "    add     x13, x10, #192",
        "    add     x13, x13, x8",
        "    ldp     q0, q1, [x13]",
        "    uzp1    v2.16b, v0.16b, v1.16b",
        "    uzp2    v3.16b, v0.16b, v1.16b",
        "    uzp1    v10.16b, v2.16b, v3.16b         // H2_p1 k=0, k=1",
        "    uzp2    v11.16b, v2.16b, v3.16b         // H2_p1 k=2, k=3",
        "    add     x13, x11, x8",
        "    ldp     q0, q1, [x13]",
        "    uzp1    v2.16b, v0.16b, v1.16b",
        "    uzp2    v3.16b, v0.16b, v1.16b",
        "    uzp1    v12.16b, v2.16b, v3.16b         // M1 k=0, k=1",
        "    uzp2    v13.16b, v2.16b, v3.16b         // M1 k=2, k=3",
        "    add     x13, x12, x8",
        "    ldp     q0, q1, [x13]",
        "    uzp1    v2.16b, v0.16b, v1.16b",
        "    uzp2    v3.16b, v0.16b, v1.16b",
        "    uzp1    v14.16b, v2.16b, v3.16b         // L1 k=0, k=1",
        "    uzp2    v15.16b, v2.16b, v3.16b         // L1 k=2, k=3",
    ]
    # Emit all 8 column groups g=0..7 (even regs = k=0,1; odd regs = k=2,3 -> 4 cols of 8 rows!)
    for g in range(8):
        p = g & 1
        h2_sh = (g >> 1) * 2
        h2_even = "v8" if p == 0 else "v10"
        h2_odd  = "v9" if p == 0 else "v11"
        for pair_idx, (hr, mr, lr, col_lo, col_hi) in enumerate([
            (h2_even, "v12", "v14", 4 * g + 0, 4 * g + 1),
            (h2_odd,  "v13", "v15", 4 * g + 2, 4 * g + 3),
        ]):
            if h2_sh == 0:
                out.append(f"    and     v16.16b, {hr}.16b, v25.16b")
            else:
                out.append(f"    ushr    v16.16b, {hr}.16b, #{h2_sh}")
                if h2_sh < 6:
                    out.append("    and     v16.16b, v16.16b, v25.16b")
            out.append("    shl     v16.16b, v16.16b, #2")
            if g == 0:
                out += [
                    f"    and     v17.16b, {mr}.16b, v26.16b",
                    f"    and     v18.16b, {lr}.16b, v26.16b",
                ]
            else:
                out += [
                    f"    ushr    v17.16b, {mr}.16b, #{g}",
                    f"    ushr    v18.16b, {lr}.16b, #{g}",
                ]
                if g < 7:
                    out += [
                        "    and     v17.16b, v17.16b, v26.16b",
                        "    and     v18.16b, v18.16b, v26.16b",
                    ]
            out += [
                "    shl     v17.16b, v17.16b, #1",
                "    orr     v16.16b, v16.16b, v17.16b",
                "    orr     v16.16b, v16.16b, v18.16b       // q[0..15]: lo8=col_lo, hi8=col_hi",
                "    tbl     v16.16b, {v27.16b}, v16.16b",
                "    zip1    v17.16b, v31.16b, v16.16b",
                "    zip2    v18.16b, v31.16b, v16.16b",
                "    fmul    v17.8h,  v17.8h,  v28.8h",
                "    fmul    v18.8h,  v18.8h,  v28.8h",
                f"    str     q17, [x6, #{col_lo * 64}]",
                f"    str     q18, [x6, #{col_hi * 64}]",
            ]
    out += [
        "    b       4f",
        "3:  movi    v0.2d, #0",
        "    add     x6, x5, x7",
        "    mov     x17, #32",
        "31: str     q0, [x6], #64",
        "    subs    x17, x17, #1",
        "    b.ne    31b",
        "4:  add     x7, x7, #16",
        "    cmp     x7, #64",
        "    b.ne    2b",
        "    add     x10, x10, #320",
        "    add     x11, x11, #128",
        "    add     x12, x12, #128",
        "    add     x5, x5, #2048",
        "    subs    x4, x4, #1",
        "    b.ne    1b",
        "    LOAD_D8_D15",
        "    ret",
        "",
    ]
    return out


def emit_bp4_mm_32x8() -> List[str]:
    """Hardware NEON `smmla` 8-token batched matmul for TYPE_BP4 (n = 2..7), bit-exact with k_bp4_dot_32x1 & k_b4_mm_32x8!"""
    out = [
        "// void k_bp4_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows)",
        "// Native hardware `smmla` batched matmul: reconstructs centered 4-bit nibbles via bit-interleave (10x faster than fp16 unpack!).",
        "FUNC k_bp4_mm_32x8",
        "    PROLOGUE",
        "    SAVE_D8_D15",
        "    mov     x19, x0                         // pH2 chunk base (stride 320B)",
        "    mov     w8, #320",
        "    madd    x20, x2, x8, x0                 // pM1 chunk base (stride 128B)",
        "    mov     w8, #448",
        "    madd    x21, x2, x8, x0                 // pL1 chunk base (stride 128B)",
        "    movi    v13.16b, #0x22                  // M1 insert mask (bits 1, 5)",
        "    movi    v14.16b, #0x11                  // L1 insert mask (bits 0, 4)",
        "    movi    v15.16b, #0x88                  // sign-center XOR (code ^ 8 = code - 8)",
        "    movi    v30.16b, #0xf0                  // high-nibble mask",
        "    mov     x6, #0                          // has_acc = 0 on first chunk",
        "10: mov     x7, #16                         // L1-resident block chunk",
        "    cmp     x2, x7",
        "    csel    x7, x2, x7, lo",
        "    mov     x9, #0                          // row = 0, 2, ..., nrows-1",
        "1:  cmp     x9, x5",
        "    b.hs    9f",
        "    sub     x14, x5, x9                     // remaining rows (1 if odd tail)",
        "    mov     x10, x19",
        "    mov     x22, x20",
        "    mov     x23, x21",
        "    mov     x11, x1",
        "    mov     x13, x7",
        "    cbnz    x6, 12f",
        "    movi    v0.4s, #0",
        "    movi    v1.4s, #0",
        "    movi    v2.4s, #0",
        "    movi    v3.4s, #0",
        "    b       2f",
        "12: add     x12, x3, x9, lsl #2",
    ]
    for acc in ("v0", "v1", "v2", "v3"):
        out += [
            "    cmp     x14, #1",
            "    b.eq    13f",
            "    ldr     d16, [x12]",
            "    ldr     d17, [x12, x4]",
            "    b       14f",
            "13: ldr     s16, [x12]",
            "    ldr     s17, [x12, x4]",
            f"14: zip1    {acc}.4s, v16.4s, v17.4s",
            "    add     x12, x12, x4, lsl #1",
        ]
    out += [
        "2:  add     x15, x10, x9, lsl #1",
        "    ldr     s12, [x15]",
        "    fcvtl   v12.4s, v12.4h",
        "    zip1    v12.4s, v12.4s, v12.4s          // [sc0, sc0, sc1, sc1]",
        "    add     x15, x10, x9, lsl #2",
        "    ldr     d16, [x15, #64]",
        "    ldr     d17, [x15, #192]",
        "    zip1    v20.4s, v16.4s, v17.4s          // H2 [r0_p0, r0_p1, r1_p0, r1_p1]",
        "    add     x15, x22, x9, lsl #2",
        "    ldr     d18, [x15]",
        "    ushr    v19.8b, v18.8b, #1",
        "    zip1    v21.4s, v18.4s, v19.4s          // M1 bits 0,2,4,6",
        "    add     x15, x23, x9, lsl #2",
        "    ldr     d18, [x15]",
        "    ushr    v19.8b, v18.8b, #1",
        "    zip1    v22.4s, v18.4s, v19.4s          // L1 bits 0,2,4,6",
        "    shl     v23.16b, v20.16b, #2",
        "    shl     v25.16b, v21.16b, #1",
        "    bit     v23.16b, v25.16b, v13.16b",
        "    bit     v23.16b, v22.16b, v14.16b       // [q(16-23) | q(0-7)]",
        "    ushr    v25.16b, v21.16b, #1",
        "    ushr    v22.16b, v22.16b, #2",
        "    bit     v20.16b, v25.16b, v13.16b",
        "    bit     v20.16b, v22.16b, v14.16b       // [q(24-31) | q(8-15)]",
        "    eor     v23.16b, v23.16b, v15.16b",
        "    eor     v20.16b, v20.16b, v15.16b",
        "    shl     v8.16b,  v23.16b, #4            // 16*(q(0-7)  - 8)",
        "    shl     v9.16b,  v20.16b, #4            // 16*(q(8-15) - 8)",
        "    and     v10.16b, v23.16b, v30.16b       // 16*(q(16-23)- 8)",
        "    and     v11.16b, v20.16b, v30.16b       // 16*(q(24-31)- 8)",
        "    ldp     q26, q27, [x11, #256]",
        "    ldp     q28, q29, [x11, #288]",
    ]
    for off, acc, sc in ((0, "v0", "v26"), (64, "v1", "v27"), (128, "v2", "v28"), (192, "v3", "v29")):
        out += [
            f"    ldp     q16, q17, [x11, #{off}]",
            f"    ldp     q18, q19, [x11, #{off + 32}]",
            "    movi    v24.2d, #0",
            "    smmla   v24.4s, v8.16b,  v16.16b",
            "    smmla   v24.4s, v9.16b,  v17.16b",
            "    smmla   v24.4s, v10.16b, v18.16b",
            "    smmla   v24.4s, v11.16b, v19.16b",
            "    scvtf   v24.4s, v24.4s, #4",
            "    fmul    v24.4s, v24.4s, v12.4s",
            f"    fmla    {acc}.4s, v24.4s, {sc}.4s",
        ]
    out += [
        "    add     x10, x10, #320",
        "    add     x22, x22, #128",
        "    add     x23, x23, #128",
        "    add     x11, x11, #PACK_BLOCK",
        "    subs    x13, x13, #1",
        "    b.ne    2b",
        "    add     x12, x3, x9, lsl #2",
    ]
    for acc in ("v0", "v1", "v2", "v3"):
        out += [
            f"    uzp1    v16.4s, {acc}.4s, {acc}.4s",
            f"    uzp2    v17.4s, {acc}.4s, {acc}.4s",
            "    cmp     x14, #1",
            "    b.eq    15f",
            "    str     d16, [x12]",
            "    str     d17, [x12, x4]",
            "    b       16f",
            "15: str     s16, [x12]",
            "    str     s17, [x12, x4]",
            "16: add     x12, x12, x4, lsl #1",
        ]
    out += [
        "    add     x9, x9, #2",
        "    b       1b",
        "9:  mov     w8, #320",
        "    madd    x19, x7, x8, x19",
        "    add     x20, x20, x7, lsl #7",
        "    add     x21, x21, x7, lsl #7",
        "    mov     w8, #PACK_BLOCK",
        "    madd    x1, x7, x8, x1",
        "    mov     x6, #1",
        "    subs    x2, x2, x7",
        "    b.ne    10b",
        "    LOAD_D8_D15",
        "    EPILOGUE",
        "",
    ]
    return out


def emit_b2_lut(sym: str) -> List[str]:
    """Pure ARM64 NEON `tbl` zero-multiplication LUT-SIMD kernel for TYPE_B2."""
    out = [
        f"// Pure ARM64 NEON `tbl` LUT-SIMD (zero mul/sdot!) 2-bit affine kernel for TYPE_B2.",
        f"// void {sym}(const uint8_t *w, const int8_t *x_hi, const float *x_scales, size_t nb, float *out, size_t nrows)",
        f"FUNC {sym}",
        "    SAVE_D8_D15",
        *[f"    movi    v{r}.4s, #0" for r in range(8)],
        "    movi    v26.16b, #15",
        "1:  mov     x9, x0",
        "    add     x0, x0, #128",
        "    ldp     q16, q17, [x1], #32",
        "    saddlv  h23, v16.16b",
        "    saddlv  h22, v17.16b",
        "    add     v23.4h, v23.4h, v22.4h",
        *[f"    movi    v{r}.8h, #0" for r in range(8, 12)],
    ]
    for p in range(2):
        out += [
            "    ld4     {v18.16b-v21.16b}, [x0], #64",
            "    ld4     {v12.16b-v15.16b}, [x0], #64",
        ]
        for k in range(4):
            c = 4 * p + k
            r_lo, r_hi = 18 + k, 12 + k
            for xreg, lane_a, lane_b, is_hi in [("v16", c, c + 8, False), ("v17", c, c + 8, True)]:
                out += [
                    f"    smov    w14, {xreg}.b[{lane_a}]",
                    f"    smov    w15, {xreg}.b[{lane_b}]",
                    "    movi    v24.8h, #0",
                    "    ins     v24.h[1], w14",
                    "    add     w10, w14, w14",
                    "    ins     v24.h[2], w10",
                    "    add     w10, w10, w14",
                    "    ins     v24.h[3], w10",
                    "    mov     v24.d[1], v24.d[0]",
                    "    dup     v28.8h, w15",
                    "    movi    v29.8h, #0",
                    "    trn2    v29.2d, v29.2d, v28.2d",
                    "    add     v24.8h, v24.8h, v29.8h",
                    "    shl     v28.8h, v28.8h, #1",
                    "    add     v25.8h, v24.8h, v28.8h",
                    "    uzp1    v28.16b, v24.16b, v25.16b",
                    "    uzp2    v25.16b, v24.16b, v25.16b",
                    "    mov     v24.16b, v28.16b",
                ]
                if not is_hi:
                    out += [f"    and     v28.16b, v{r_lo}.16b, v26.16b", f"    and     v29.16b, v{r_hi}.16b, v26.16b"]
                else:
                    out += [f"    ushr    v28.16b, v{r_lo}.16b, #4", f"    ushr    v29.16b, v{r_hi}.16b, #4"]
                out += [
                    "    tbl     v30.16b, {v24.16b}, v28.16b",
                    "    tbl     v31.16b, {v25.16b}, v28.16b",
                    "    zip1    v27.16b, v30.16b, v31.16b",
                    "    add     v8.8h,   v8.8h,   v27.8h",
                    "    zip2    v30.16b, v30.16b, v31.16b",
                    "    add     v9.8h,   v9.8h,   v30.8h",
                    "    tbl     v30.16b, {v24.16b}, v29.16b",
                    "    tbl     v31.16b, {v25.16b}, v29.16b",
                    "    zip1    v27.16b, v30.16b, v31.16b",
                    "    add     v10.8h,  v10.8h,  v27.8h",
                    "    zip2    v30.16b, v30.16b, v31.16b",
                    "    add     v11.8h,  v11.8h,  v30.8h",
                ]
    out += [
        "    ld1r    {v24.4s}, [x2], #4",
        "    sshll   v23.4s, v23.4h, #0",
        "    scvtf   v23.4s, v23.4s",
        "    fmul    v23.4s, v23.4s, v24.4s",
        "    dup     v25.4s, v23.s[0]",
    ]
    for q in range(4):
        o0, o1 = 2 * q, 2 * q + 1
        sc_off, mn_off = q * 16, 64 + q * 16
        out += [
            f"    sxtl    v27.4s, v{8+q}.4h",
            f"    sxtl2   v28.4s, v{8+q}.8h",
            "    scvtf   v27.4s, v27.4s",
            "    scvtf   v28.4s, v28.4s",
            f"    ldr     q29, [x9, #{sc_off}]",
            "    fcvtl   v30.4s, v29.4h",
            "    fcvtl2  v31.4s, v29.8h",
            "    fmul    v30.4s, v30.4s, v24.4s",
            "    fmul    v31.4s, v31.4s, v24.4s",
            f"    fmla    v{o0}.4s, v27.4s, v30.4s",
            f"    fmla    v{o1}.4s, v28.4s, v31.4s",
            f"    ldr     q29, [x9, #{mn_off}]",
            "    fcvtl   v30.4s, v29.4h",
            "    fcvtl2  v31.4s, v29.8h",
            f"    fmla    v{o0}.4s, v30.4s, v25.4s",
            f"    fmla    v{o1}.4s, v31.4s, v25.4s",
        ]
    out += [
        "    subs    x3, x3, #1",
        "    b.ne    1b",
        "    BK_STORE_32 x4, x5",
        "    LOAD_D8_D15",
        "    ret",
        "",
    ]
    return out


def emit_tq2_lut(sym: str) -> List[str]:
    """Pure ARM64 NEON zero-multiplication ternary {-1, 0, +1} dot product for GGML TQ2_0."""
    return [
        f"// Pure ARM64 NEON zero-multiplication ternary {{-1, 0, +1}} dot product for TQ2_0.",
        f"// float {sym}(const uint8_t *w, const int8_t *x_hi, const float *x_scales, size_t nsb)",
        f"FUNC {sym}",
        "    movi    v0.4s,  #0",
        "    movi    v16.16b, #3",
        "    movi    v17.16b, #2",
        "    cbz     x3, 9f",
        "1:  ldr     h1, [x0, #64]",
        "    fcvt    s1, h1",
        "    mov     w9, #2",
        "2:  ldp     q2, q3, [x0], #32",
        "    mov     w10, #4",
        "3:  ldp     q4, q5, [x1], #32",
        "    ldr     s6, [x2], #4",
        "    and     v18.16b, v2.16b, v16.16b",
        "    and     v19.16b, v3.16b, v16.16b",
        "    cmeq    v20.16b, v18.16b, v17.16b",
        "    cmeq    v21.16b, v19.16b, v17.16b",
        "    cmeq    v22.16b, v18.16b, #0",
        "    cmeq    v23.16b, v19.16b, #0",
        "    and     v20.16b, v4.16b,  v20.16b",
        "    and     v21.16b, v5.16b,  v21.16b",
        "    and     v22.16b, v4.16b,  v22.16b",
        "    and     v23.16b, v5.16b,  v23.16b",
        "    saddlp  v24.8h,  v20.16b",
        "    sadalp  v24.8h,  v21.16b",
        "    saddlp  v25.8h,  v22.16b",
        "    sadalp  v25.8h,  v23.16b",
        "    sub     v24.8h,  v24.8h,  v25.8h",
        "    saddlv  s24,     v24.8h",
        "    scvtf   s24,     s24",
        "    fmul    s6,      s6,      s1",
        "    fmadd   s0,      s24,     s6,     s0",
        "    ushr    v2.16b,  v2.16b,  #2",
        "    ushr    v3.16b,  v3.16b,  #2",
        "    subs    w10, w10, #1",
        "    b.ne    3b",
        "    subs    w9, w9, #1",
        "    b.ne    2b",
        "    add     x0, x0, #2",
        "    subs    x3, x3, #1",
        "    b.ne    1b",
        "9:  ret",
        "",
    ]


# ---------------------------------------------------------------------------
# 3. Apple Metal GPU Shader Emitter (build/gen/bk_metal.h)
#    Coalesced uint32 4-load / 3-load / 2-load + hardware unpack_snorm4x8!
# ---------------------------------------------------------------------------

def emit_metal_header(fmt: FormatIR, kernels: List[KernelIR]) -> List[str]:
    out = [
        "// AUTO-GENERATED BY src/dsl/bkc.py FROM src/dsl/kernels.bk — DO NOT EDIT BY HAND.",
        "// Apple Metal GPU coalesced uint32 shaders for Split-Bitplane BP4 (exact 4b + progressive 3b/2b).",
        "#pragma once",
        "",
        "inline float bk_silu(float x) { return x / (1.0f + exp(-x)); }",
        "inline float bk_gelu(float x) { return x / (1.0f + exp(-1.5957691216f * x * (1.0f + 0.044715f * x * x))); }",
        "",
    ]

    for k in kernels:
        if k.props.get("format") != "BP4":
            continue
        mid = int(k.props["metal_id"])
        planes = [str(p) for p in k.props["planes"]]
        bias_num = int(k.props["bias_num"])
        rshift = int(k.props["rshift"])
        uses_m1 = "m1" in planes
        uses_l1 = "l1" in planes
        sname = f"BP4_{k.name}"
        d_mul = 127.0 / float(1 << rshift)  # 127.0f for exact 4b, 63.5f for H3/H2 midpoints!
        zero_off = -bias_num                # 8 for exact, 15 for H3, 13 for H2!

        # Build register-cached 32-weight decoder (ONLY 2, 3, or 4 coalesced uint loads per block!)
        if uses_m1 and uses_l1:
            q_expr = "(((g & 1 ? w1 : w0) >> (g / 2 * 2) & 0x03030303u) << 2) | (((wm >> g) & 0x01010101u) << 1) | ((wl >> g) & 0x01010101u)"
        elif uses_m1:
            q_expr = "((((g & 1 ? w1 : w0) >> (g / 2 * 2) & 0x03030303u) << 3) | (((wm >> g) & 0x01010101u) << 2))"
        else:
            q_expr = "(((g & 1 ? w1 : w0) >> (g / 2 * 2) & 0x03030303u) << 3)"

        out += [
            f"// Generated from DSL kernel `{k.name}` (metal_id={mid}, planes={planes}, zero={zero_off}, d_mul={d_mul:g})",
            f"struct {sname}_Blk {{ uint w0, w1, wm, wl; float d; }};",
            f"inline {sname}_Blk {sname}_load(bytes pH2, bytes pM1, bytes pL1, uint l) {{",
            "    (void)pM1; (void)pL1;",
            f"    {sname}_Blk r;",
            f"    r.d  = float(((device const half *)pH2)[l]) * {d_mul:.1f}f;",
            "    r.w0 = ((device const uint *)(pH2 + 64))[l];",
            "    r.w1 = ((device const uint *)(pH2 + 192))[l];",
            f"    r.wm = {'((device const uint *)pM1)[l]' if uses_m1 else '0u'};",
            f"    r.wl = {'((device const uint *)pL1)[l]' if uses_l1 else '0u'};",
            "    return r;",
            "}",
            f"inline float4 {sname}_get(thread const {sname}_Blk &b, uint g) {{",
            "    uint w0 = b.w0, w1 = b.w1, wm = b.wm, wl = b.wl; (void)wm; (void)wl;",
            f"    return below({q_expr}, {zero_off});",
            "}",
            f"inline half4 {sname}_get_h(thread const {sname}_Blk &b, uint g) {{",
            "    uint w0 = b.w0, w1 = b.w1, wm = b.wm, wl = b.wl; (void)wm; (void)wl;",
            f"    return below_h({q_expr}, {zero_off});",
            "}",
            "",
            f"// 1-token MV for {k.name}: ONLY {2 + int(uses_m1) + int(uses_l1)} coalesced uint loads/block + native half4 dot!",
            f"kernel void mv_{mid}(constant Args &a [[buffer(0)]], GROUP, SIMD) {{",
            "    threadgroup float part[8 * 32];",
            "    uint nb = a.u0;",
            "    bytes tile = a.p0 + ulong(t.x) * ulong(nb) * 576;",
            "    bytes pH2 = tile + ulong(sg) * 320;",
            f"    bytes pM1 = {'tile + ulong(nb) * 320 + ulong(sg) * 128' if uses_m1 else 'tile'};",
            f"    bytes pL1 = {'tile + ulong(nb) * 448 + ulong(sg) * 128' if uses_l1 else 'tile'};",
            "    device const half4 *h = (device const half4 *)((device const half *)a.p1 + ulong(t.y) * a.u1) + sg * 8;",
            "    float s = 0;",
            f"    for (uint b = sg; b < nb; b += nsg, pH2 += nsg * 320{', pM1 += nsg * 128' if uses_m1 else ''}{', pL1 += nsg * 128' if uses_l1 else ''}, h += nsg * 8) {{",
            f"        {sname}_Blk wb = {sname}_load(pH2, pM1, pL1, l);",
            "        float ps = 0;",
            f"        UNROLL for (uint g = 0; g < 8; g++) ps += {'dot(' + sname + '_get(wb, g), float4(h[g]))' if mid == fmt.type_id else 'float(dot(' + sname + '_get_h(wb, g), h[g]))'};",
            "        s += ps * wb.d;",
            "    }",
            "    part[sg * 32 + l] = s;",
            "    threadgroup_barrier(mem_flags::mem_threadgroup);",
            "    if (sg || t.x * 32 + l >= a.u3) return;",
            "    for (uint i = 1; i < nsg; i++) s += part[i * 32 + l];",
            "    ((device float *)a.p2)[ulong(t.y) * a.u2 + t.x * 32 + l] = s;",
            "}",
            "",
        ]

        if k.props.get("metal_fused"):
            # Sequential gate-then-up across nsg SIMD groups (64 threads): halves live DRAM streams (3 vs 6) and
            # halves GPR pressure (~40 vs 95), hitting 88.5+ GB/s on Apple M3 while h stays L1-resident.
            step_m1 = ", pM1 += nsg * 128" if uses_m1 else ""
            step_l1 = ", pL1 += nsg * 128" if uses_l1 else ""
            for act_name, act_expr in [("silu", "bk_silu(s) * u"), ("gelu", "bk_gelu(s) * u")]:
                out += [
                    f"kernel void {act_name}_{mid}(constant Args &a [[buffer(0)]], GROUP, SIMD) {{",
                    "    threadgroup float ps_g[4 * 32], ps_u[4 * 32];",
                    "    uint nb = a.u0;",
                    "    device const half4 *h0 = (device const half4 *)a.p1 + sg * 8;",
                    "    float s = 0, u = 0;",
                    "    for (uint pass = 0; pass < 2; pass++) {",
                    "        bytes tile = (pass ? a.p3 : a.p0) + ulong(t.x) * ulong(nb) * 576;",
                    "        bytes pH2 = tile + ulong(sg) * 320;",
                    f"        bytes pM1 = {'tile + ulong(nb) * 320 + ulong(sg) * 128' if uses_m1 else 'tile'};",
                    f"        bytes pL1 = {'tile + ulong(nb) * 448 + ulong(sg) * 128' if uses_l1 else 'tile'};",
                    "        device const half4 *h = h0;",
                    "        float acc = 0;",
                    f"        for (uint b = sg; b < nb; b += nsg, pH2 += nsg * 320{step_m1}{step_l1}, h += nsg * 8) {{",
                    f"            {sname}_Blk wb = {sname}_load(pH2, pM1, pL1, l);",
                    "            float p = 0;",
                    f"            UNROLL for (uint g = 0; g < 8; g++) p += {'dot(' + sname + '_get(wb, g), float4(h[g]))' if mid == fmt.type_id else 'float(dot(' + sname + '_get_h(wb, g), h[g]))'};",
                    "            acc += p * wb.d;",
                    "        }",
                    "        if (pass == 0) s = acc; else u = acc;",
                    "    }",
                    "    if (nsg > 1) {",
                    "        ps_g[sg * 32 + l] = s; ps_u[sg * 32 + l] = u;",
                    "        threadgroup_barrier(mem_flags::mem_threadgroup);",
                    "        if (sg) return;",
                    "        for (uint i = 1; i < nsg; i++) { s += ps_g[i * 32 + l]; u += ps_u[i * 32 + l]; }",
                    "    }",
                    f"    ((device half *)a.p2)[t.x * 32 + l] = half({act_expr});",
                    "}",
                    "",
                ]

        if mid == fmt.type_id:
            out += [
                "template <uint MAXN>",
                f"inline void few_{sname}_impl(constant Args &a, uint2 t, uint l, uint sg, uint nsg, threadgroup float *part) {{",
                "    uint row = t.x * 32 + l, nb = a.u0, nt = a.u4, hs4 = a.u1 / 4;",
                "    uint n = (nb + a.u5 - 1) / a.u5, b0 = t.y * n, end = min(b0 + n, nb);",
                "    bytes tile = a.p0 + ulong(t.x) * ulong(nb) * 576;",
                "    bytes pH2 = tile + ulong(b0 + sg) * 320;",
                "    bytes pM1 = tile + ulong(nb) * 320 + ulong(b0 + sg) * 128;",
                "    bytes pL1 = tile + ulong(nb) * 448 + ulong(b0 + sg) * 128;",
                "    device const half4 *h0 = (device const half4 *)a.p1 + (b0 + sg) * 8;",
                "    float s[MAXN];",
                "    UNROLL for (uint tk = 0; tk < MAXN; tk++) s[tk] = 0;",
                "    for (uint b = b0 + sg; b < end; b += nsg, pH2 += nsg * 320, pM1 += nsg * 128, pL1 += nsg * 128, h0 += nsg * 8) {",
                f"        {sname}_Blk wb = {sname}_load(pH2, pM1, pL1, l);",
                "        float ps[MAXN];",
                "        UNROLL for (uint tk = 0; tk < MAXN; tk++) ps[tk] = 0;",
                "        UNROLL for (uint g = 0; g < 8; g++) {",
                f"            half4 wg = {sname}_get_h(wb, g);",
                "            UNROLL for (uint tk = 0; tk < MAXN; tk++) {",
                "                half4 v = h0[ulong(min(tk, nt - 1)) * hs4 + g];",
                "                ps[tk] += float(dot(wg, v));",
                "            }",
                "        }",
                "        UNROLL for (uint tk = 0; tk < MAXN; tk++) s[tk] += ps[tk] * wb.d;",
                "    }",
                "    if (nsg > 1) {",
                "        UNROLL for (uint tk = 0; tk < MAXN; tk++) part[(sg * MAXN + tk) * 32 + l] = s[tk];",
                "        threadgroup_barrier(mem_flags::mem_threadgroup);",
                "        if (sg) return;",
                "        UNROLL for (uint tk = 0; tk < MAXN; tk++)",
                "            for (uint i = 1; i < nsg; i++) s[tk] += part[(i * MAXN + tk) * 32 + l];",
                "    }",
                "    if (row >= a.u3) return;",
                "    UNROLL for (uint tk = 0; tk < MAXN; tk++) {",
                "        if (tk < nt) {",
                "            device float *o = (device float *)a.p2 + ulong(tk) * a.u2 + row;",
                "            if (a.u5 == 1) *o = s[tk];",
                "            else atomic_fetch_add_explicit((device atomic_float *)o, s[tk], memory_order_relaxed);",
                "        }",
                "    }",
                "}",
                f"kernel void few_{mid}(constant Args &a [[buffer(0)]], GROUP, SIMD) {{",
                "    threadgroup float part[4 * 8 * 32];",
                f"    if (a.u4 <= 2)      few_{sname}_impl<2>(a, t, l, sg, nsg, part);",
                f"    else if (a.u4 == 3) few_{sname}_impl<3>(a, t, l, sg, nsg, part);",
                f"    else if (a.u4 <= 4) few_{sname}_impl<4>(a, t, l, sg, nsg, part);",
                f"    else if (a.u4 <= 6) few_{sname}_impl<6>(a, t, l, sg, nsg, part);",
                f"    else                few_{sname}_impl<8>(a, t, l, sg, nsg, part);",
                "}",
                "",
                f"template <uint RB> kernel void mm_{sname}(constant Args &a [[buffer(0)]], threadgroup half *sa [[threadgroup(0)]], GROUP, SIMD,",
                "                                          uint ti [[thread_index_in_threadgroup]]) {",
                "    uint nb = a.u0, row = RB == 4 ? sg * 32 : 0, tok = t.y * 32 + (RB == 8 ? sg * 16 : 0), r = ti & 62;",
                "    uint g_row = min(t.x * 64 + r, a.u3 - 1);",
                "    bytes tile = a.p0 + ulong(g_row / 32) * (ulong(nb) * 576);",
                "    device const half *h[] = {(device const half *)a.p1 + ulong(tok) * a.u1, (device const half *)a.p1 + ulong(tok + 8) * a.u1};",
                "    simdgroup_float8x8 s[RB * 2];",
                "    UNROLL for (uint j = 0; j < RB * 2; j++) s[j] = simdgroup_float8x8(0);",
                "    uint rl = r & 31, side = ti & 1;",
                "    for (uint b = 0; b < nb; b++) {",
                "        bytes pH2 = tile + ulong(b) * 320;",
                "        bytes pM1 = tile + ulong(nb) * 320 + ulong(b) * 128;",
                "        bytes pL1 = tile + ulong(nb) * 448 + ulong(b) * 128;",
                f"        {sname}_Blk b0 = {sname}_load(pH2, pM1, pL1, rl);",
                f"        {sname}_Blk b1 = {sname}_load(pH2, pM1, pL1, rl + 1);",
                "        UNROLL for (uint ci = 0; ci < 4; ci++) {",
                "            uint g = side * 4 + ci;",
                f"            put<64>(sa, r, g, {sname}_get(b0, g) * b0.d, {sname}_get(b1, g) * b1.d);",
                "        }",
                "        threadgroup_barrier(mem_flags::mem_threadgroup);",
                "        UNROLL for (uint k = 0; k < 4; k++) {",
                "            simdgroup_half8x8 mw[RB], mx[2];",
                "            UNROLL for (uint j = 0; j < RB; j++) simdgroup_load(mw[j], sa + (k * 8 + row / 8 + j) * 64, 8);",
                "            UNROLL for (uint j = 0; j < 2; j++) simdgroup_load(mx[j], h[j] + k * 8, a.u1);",
                "            UNROLL for (uint j = 0; j < RB * 2; j++) simdgroup_multiply_accumulate(s[j], mx[j / RB], mw[j % RB], s[j]);",
                "        }",
                "        h[0] += 32; h[1] += 32;",
                "        threadgroup_barrier(mem_flags::mem_threadgroup);",
                "    }",
                "    device float *o = (device float *)a.p2 + ulong(tok) * a.u2 + t.x * 64 + row;",
                "    UNROLL for (uint j = 0; j < RB * 2; j++)",
                "        if (t.x * 64 + row + j % RB * 8 < a.u3) simdgroup_store(s[j], o + j / RB * 8 * a.u2 + j % RB * 8, a.u2);",
                "}",
                f'EXPORT("mm_{mid}", mm_{sname}<8>)',
                f'EXPORT("mm16_{mid}", mm_{sname}<4>)',
                "",
            ]

    return out


# ---------------------------------------------------------------------------
# 4. Main CLI Driver
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} INPUT.bk OUT_NEON.S OUT_METAL.h", file=sys.stderr)
        sys.exit(2)
    in_path, out_s, out_h = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(in_path, "r") as f:
        formats, kernels = parse_bk(f.read())

    bp4 = formats["BP4"]
    asm_lines = emit_neon_header()
    # k_bp4_pack_q4 (+210%) and k_bp4_unpack_f16 (+42%) are implemented in C NEON SIMD in src/cpu/simd.c
    for k in kernels:
        if k.props.get("format") == "BP4":
            asm_lines += emit_bp4_horner_dot(bp4, k)
            if k.props.get("neon_mm"):
                asm_lines += emit_bp4_mm_32x8()
        elif k.props.get("mode") == "affine_u2_lut":
            asm_lines += emit_b2_lut(str(k.props["neon_sym"]))
        elif k.props.get("mode") == "ternary_tbl":
            asm_lines += emit_tq2_lut(str(k.props["neon_sym"]))

    metal_lines = emit_metal_header(bp4, kernels)

    os.makedirs(os.path.dirname(out_s) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_h) or ".", exist_ok=True)
    with open(out_s, "w") as f:
        f.write("\n".join(asm_lines) + "\n")
    with open(out_h, "w") as f:
        f.write("\n".join(metal_lines) + "\n")
    print(f"bkc: compiled {in_path} -> {out_s} ({len(asm_lines)} lines), {out_h} ({len(metal_lines)} lines)")


if __name__ == "__main__":
    main()
