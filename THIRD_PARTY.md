# Parts from other projects

The [license](LICENSE) of BareInference does not cover the parts listed here. They keep their own terms.

## ggml and llama.cpp

The grids of the IQ2 and IQ3 formats (`src/format/iq.c`, `src/format/iq2.h`, `src/format/iq3.h`) and the constants of the other GGML formats come from [ggml](https://github.com/ggml-org/ggml) and [llama.cpp](https://github.com/ggml-org/llama.cpp), under this license:

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Some programs in `tests/` are linked with llama.cpp to compare results. It is not part of this repository.

## Unicode

`src/text/unicode.h` is made by `tools/unicode.py` from the categories of the Unicode Character Database, version 15.1.0. Copyright © 1991-2023 Unicode, Inc. Its terms are at <https://www.unicode.org/license.txt>.

## corsix/amx

The numbers of the AMX instructions in `src/cpu/amx.S` and `src/cpu/amx_blas.S` were found in the documentation of [corsix/amx](https://github.com/corsix/amx).
