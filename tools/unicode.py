#!/usr/bin/env python3
# BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
# This file is public so that it can be read. It is not open source: without a prior written permission, the
# BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
# any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
# Writes src/text/unicode.h: the general category of every code point, as ranges.  python3 tools/unicode.py > src/text/unicode.h
import unicodedata as u
NAMES = ['Lu', 'Ll', 'Lt', 'Lm', 'Lo', 'M', 'Nd', 'N', 'P', 'S', 'Z', 'C']


def cat(c):
    g = u.category(chr(c))
    return NAMES.index(g if g in NAMES else g[0])


out, last = [], -1
for c in range(0x110000):
    k = cat(c)
    if k != last:
        out.append(c << 4 | k)
        last = k
print("// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.")
print("// This file is public so that it can be read. It is not open source: without a prior written permission, the")
print("// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,")
print("// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.")
print("// Parts of this file come from another project and keep their own terms: see THIRD_PARTY.md.")
print(f'// General categories of Unicode {u.unidata_version}: where each range starts << 4 | its category. Made by tools/unicode.py.')
print('enum { ' + ', '.join('U_' + n.upper() for n in NAMES) + ' };')
print(f'static const uint32_t unicode_ranges[{len(out)}] = {{')
for i in range(0, len(out), 16):
    print('    ' + ','.join('0x%x' % v for v in out[i:i + 16]) + ',')
print('};')
