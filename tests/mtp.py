# BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
# This file is public so that it can be read. It is not open source: without a prior written permission, the
# BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
# any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
# Small random Qwen4 models with a head that guesses tokens, one file per weight format: python3 tests/mtp.py FOLDER [FORMAT...]
import os, struct, sys
import numpy as np

# format: number in GGUF, weights and bytes of a block, where its 16-bit scales are, what a code of 1 is worth in them
FORMATS = {
    'F32': (0, 1, 4), 'F16': (1, 1, 2), 'BF16': (30, 1, 2),
    'Q4_0': (2, 32, 18, [0], 5), 'Q4_1': (3, 32, 20, [0], 5, [2]), 'Q5_0': (6, 32, 22, [0], 9), 'Q5_1': (7, 32, 24, [0], 9, [2]),
    'Q8_0': (8, 32, 34, [0], 74), 'Q2_K': (10, 256, 84, [80], 12, [82]), 'Q3_K': (11, 256, 110, [108], 70), 'Q4_K': (12, 256, 144, [0], 150, [2]),
    'Q5_K': (13, 256, 176, [0], 300, [2]), 'Q6_K': (14, 256, 210, [208], 1300), 'IQ2_XXS': (16, 256, 66, [0], 300), 'IQ2_XS': (17, 256, 74, [0], 300),
    'IQ3_XXS': (18, 256, 98, [0], 300), 'IQ1_S': None, 'IQ4_NL': (20, 32, 18, [0], 70), 'IQ3_S': (21, 256, 110, [0], 300),
    'IQ2_S': (22, 256, 82, [0], 300), 'IQ4_XS': (23, 256, 136, [0], 1300), 'MXFP4': (39, 32, 17),
}
W, FF, EXP, USED, HEADS, KV, HD, IH, ID, HC, RANK, VOCAB = 512, 256, 16, 4, 4, 2, 64, 4, 32, 4, 256, 2048
G, STATE, INNER = 16, 128, 4096
LAYERS = 5                                  # three linear, one with attention, the head

rng = np.random.default_rng(1)
def f32(shape, scale): return (rng.standard_normal(shape[::-1]) * scale).astype('<f4')
def matrix(kind, cols, rows):               # random weights of about 1 / sqrt(cols)
    s = cols ** -0.5
    if kind in ('F32', 'F16', 'BF16') or cols % FORMATS[kind][1]:
        x = f32((cols, rows), s)
        if kind == 'F16': return 1, x.astype('<f2').tobytes()
        if kind == 'BF16': return 30, (x.view('<u4') >> 16).astype('<u2').tobytes()
        return 0, x.tobytes()
    t = FORMATS[kind]
    n = cols * rows // t[1]
    b = rng.integers(0, 256, (n, t[2]), dtype=np.uint8)
    if kind == 'MXFP4': b[:, 0] = 128 - 6
    else:
        d = np.full(n, s / t[4], '<f2') * rng.choice([1, 1.5, 0.75], n).astype('<f2')
        for at in t[3]: b[:, at:at + 2] = d.astype('<f2').view(np.uint8).reshape(n, 2)
        if len(t) > 5:
            for at in t[5]: b[:, at:at + 2] = (d * {'Q4_1': -7.5, 'Q5_1': -15.5, 'Q2_K': 1.5, 'Q4_K': 7.5, 'Q5_K': 15.5}[kind]).astype('<f2').view(np.uint8).reshape(n, 2)
    return t[0], b.tobytes()

def layers(kind):
    m = lambda c, r: matrix(kind, c, r)
    ones = lambda n: (0, np.ones(n, '<f4').tobytes())
    out = []
    def add(name, shape, data): out.append((name, shape, data))
    def mat(name, c, r, e=1): add(name, (c, r, e) if e > 1 else (c, r), m(c, r * e))
    X = HC * W
    mat('token_embd.weight', W, VOCAB); mat('output.weight', W, VOCAB)
    def mix(p, rows):
        mat(p + ('_down_inject' if rows > RANK else '_down') + '.weight', X, rows); mat(p + '_up.weight', RANK, X); add(p + '_norm.weight', (X,), ones(X))
    mix('output_hc', RANK)
    for i in range(LAYERS):
        b = 'blk.%d.' % i
        add(b + 'ffn_gate_inp.weight', (W, EXP), (0, f32((W, EXP), 3 * W ** -0.5).tobytes()))
        add(b + 'ffn_gate_inp_shexp.weight', (W,), (0, f32((W,), W ** -0.5).tobytes()))
        mix(b + 'hc_attn', RANK + HC); mix(b + 'hc_ffn', RANK + HC)
        mat(b + 'ffn_gate_exps.weight', W, FF, EXP); mat(b + 'ffn_up_exps.weight', W, FF, EXP); mat(b + 'ffn_down_exps.weight', FF, W, EXP)
        mat(b + 'ffn_gate_shexp.weight', W, FF); mat(b + 'ffn_up_shexp.weight', W, FF); mat(b + 'ffn_down_shexp.weight', FF, W)
        if i < LAYERS - 2:
            add(b + 'ssm_a', (32,), (0, (-rng.uniform(1, 16, 32)).astype('<f4').tobytes()))
            add(b + 'ssm_dt.bias', (32,), (0, rng.uniform(-6, -2, 32).astype('<f4').tobytes()))
            mat(b + 'ssm_beta_alpha.weight', W, 64); mat(b + 'attn_qkv_gate.weight', W, 2 * G * STATE + 2 * INNER); mat(b + 'ssm_out.weight', INNER, W)
            add(b + 'ssm_conv1d.weight', (4, 2 * G * STATE + INNER), (0, f32((4, 2 * G * STATE + INNER), 0.5).tobytes()))
            add(b + 'ssm_norm.weight', (INNER // 32,), ones(INNER // 32))
        else:
            mat(b + 'attn_q.weight', W, 2 * HEADS * HD); mat(b + 'attn_k.weight', W, KV * HD); mat(b + 'attn_v.weight', W, KV * HD); mat(b + 'attn_output.weight', HEADS * HD, W)
            add(b + 'attn_q_norm.weight', (HD,), ones(HD)); add(b + 'attn_k_norm.weight', (HD,), ones(HD))
            mat(b + 'indexer.q_proj.weight', W, IH * ID); mat(b + 'indexer.k_proj.weight', W, ID)
            add(b + 'indexer.q_norm.weight', (ID,), ones(ID)); add(b + 'indexer.k_norm.weight', (ID,), ones(ID))
    b = 'blk.%d.nextn.' % (LAYERS - 1)
    mat(b + 'eh_proj.weight', 2 * W, W); add(b + 'enorm.weight', (W,), ones(W)); add(b + 'hnorm.weight', (X,), ones(X)); mix(b + 'hc_head', RANK)
    return out

text = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
class File:                                 # metadata of a small model, then its tensors
    def __init__(o, arch):
        o.arch, o.kv = arch + '.', []
        o.put('general.architecture', 8, text(arch))
        o.put('tokenizer.ggml.model', 8, text('gpt2')); o.put('tokenizer.ggml.pre', 8, text('qwen2'))
        o.strs('tokenizer.ggml.tokens', ['t%d' % i for i in range(VOCAB)]); o.arr('tokenizer.ggml.token_type', 5, 'i', [1] * VOCAB); o.strs('tokenizer.ggml.merges', ['t 1'])
        o.put('tokenizer.ggml.eos_token_id', 4, struct.pack('<I', 1))
    def put(o, k, t, v): o.kv.append(text(k) + struct.pack('<I', t) + v)
    def u(o, k, v): o.put(o.arch + k, 4, struct.pack('<I', v))
    def f(o, k, v): o.put(o.arch + k, 6, struct.pack('<f', v))
    def arr(o, k, t, c, v): o.put(k, 9, struct.pack('<IQ', t, len(v)) + b''.join(struct.pack('<' + c, x) for x in v))
    def strs(o, k, v): o.put(k, 9, struct.pack('<IQ', 8, len(v)) + b''.join(text(x) for x in v))
    def save(o, path, ts):                  # ts: name, shape, (type, data)
        head, at = b'', 0
        for name, shape, (t, data) in ts:
            head += text(name) + struct.pack('<I', len(shape)) + struct.pack('<%dQ' % len(shape), *shape) + struct.pack('<IQ', t, at)
            at += (len(data) + 31) // 32 * 32
        with open(path, 'wb') as out:
            out.write(struct.pack('<IIQQ', 0x46554747, 3, len(ts), len(o.kv)) + b''.join(o.kv) + head)
            out.write(b'\0' * (-out.tell() % 32))
            for _, _, (_, data) in ts: out.write(data); out.write(b'\0' * (-len(data) % 32))

def write(path, kind):
    o = File('qwen4exp')
    for k, v in {'block_count': LAYERS, 'context_length': 4096, 'embedding_length': W, 'attention.head_count': HEADS, 'attention.head_count_kv': KV, 'expert_count': EXP,
                 'expert_used_count': USED, 'attention.key_length': HD, 'attention.value_length': HD, 'expert_feed_forward_length': FF, 'expert_shared_feed_forward_length': FF,
                 'nextn_predict_layers': 1, 'ssm.conv_kernel': 4, 'ssm.state_size': STATE, 'ssm.group_count': G, 'ssm.time_step_rank': 32, 'ssm.inner_size': INNER,
                 'full_attention_interval': 4, 'rope.dimension_count': 32, 'hyper_connection.count': HC, 'hyper_connection.low_rank': RANK,
                 'attention.indexer.head_count': IH, 'attention.indexer.key_length': ID, 'attention.indexer.top_k': 16}.items(): o.u(k, v)
    o.f('rope.freq_base', 1e6); o.f('attention.layer_norm_rms_epsilon', 1e-6)
    o.arr('qwen4exp.rope.dimension_sections', 4, 'I', [6, 5, 5, 0])
    o.arr('qwen4exp.attention.recurrent_layers', 7, '?', [i < LAYERS - 2 for i in range(LAYERS)])
    o.arr('qwen4exp.attention.compress_ratios', 4, 'I', [0 if i < LAYERS - 2 else 4 for i in range(LAYERS)])
    o.save(path, layers(kind))

if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for kind in sys.argv[2:] or [k for k in FORMATS if FORMATS[k]]:
        write(os.path.join(sys.argv[1], 'mtp-%s.gguf' % kind), kind)
