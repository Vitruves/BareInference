// Macros shared by the assembly files.
#pragma once
#include "bare.h"
.arch armv8.6-a+crc+dotprod+i8mm+fp16+fp16fml+sha3

.macro FUNC name                            // exported, C calling convention
.globl _\name
.p2align 5
_\name:
.endm
.macro PROLOGUE                             // saves x19-x30
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
.endm
.macro EPILOGUE
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
.endm
.macro SAVE_D8_D15
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
.endm
.macro LOAD_D8_D15
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    ldp     d8, d9, [sp], #64
.endm
.macro ADDR reg, sym
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
.endm
.macro STR reg, text                        // address of a C string literal
.section __TEXT,__cstring,cstring_literals
Lstr\@: .asciz "\text"
.text
    ADDR    \reg, Lstr\@
.endm
.macro FAIL_IF cond, text                   // message arguments, if any, are already in x1 and x2
    b.\cond Lfail\@
    b       Lpass\@
Lfail\@:
    STR     x0, "\text"
    b       _bare_fail
Lpass\@:
.endm
