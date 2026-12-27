# BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
# This file is public so that it can be read. It is not open source: without a prior written permission, the
# BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
# any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
# Small random models with experts, for the passes of many tokens: python3 tests/moe.py FOLDER [FORMAT...]
import os, sys
import numpy as np
from mtp import File, FORMATS, VOCAB, f32, matrix, rng

W, FF, EXP, USED, HEADS, KV, HD, LAYERS = 512, 256, 32, 4, 8, 4, 64, 5

def model(arch, kind):
    o, ts = File(arch), []
    add = lambda name, shape, data: ts.append((name, shape, data))
    ones = lambda name, n: add(name, (n,), (0, np.ones(n, '<f4').tobytes()))
    def mat(name, c, r, e=1): add(name + '.weight', (c, r, e) if e > 1 else (c, r), matrix(kind, c, r * e))
    def vec(name, n, s): add(name, (n,), (0, f32((n,), s).tobytes()))
    lead = 1 if arch in ('glm4moe', 'deepseek2') else 0
    shared = arch in ('glm4moe', 'deepseek2', 'qwen35moe')
    for k, v in {'block_count': LAYERS, 'context_length': 4096, 'embedding_length': W, 'attention.head_count': HEADS, 'attention.head_count_kv': KV, 'expert_count': EXP,
                 'expert_used_count': USED, 'attention.key_length': HD, 'attention.value_length': HD, 'expert_feed_forward_length': FF, 'expert_shared_feed_forward_length': FF,
                 'feed_forward_length': FF, 'leading_dense_block_count': lead, 'rope.dimension_count': 32 if arch == 'deepseek2' else HD}.items(): o.u(k, v)
    o.f('rope.freq_base', 1e6); o.f('attention.layer_norm_rms_epsilon', 1e-6)
    if arch == 'glm4moe': o.u('expert_gating_func', 2); o.f('expert_weights_scale', 1.5)
    if arch == 'gpt-oss': o.u('attention.sliding_window', 40)
    if arch == 'qwen35moe':
        for k, v in {'ssm.conv_kernel': 4, 'ssm.state_size': 128, 'ssm.group_count': 16, 'ssm.time_step_rank': 32, 'ssm.inner_size': 4096, 'full_attention_interval': 4}.items(): o.u(k, v)
    if arch == 'deepseek2':
        for k, v in {'attention.kv_lora_rank': 128, 'attention.q_lora_rank': 256, 'attention.key_length_mla': 64, 'attention.value_length_mla': 64}.items(): o.u(k, v)
    mat('token_embd', W, VOCAB); mat('output', W, VOCAB); ones('output_norm.weight', W)
    for i in range(LAYERS):
        b = 'blk.%d.' % i
        ones(b + 'attn_norm.weight', W); ones(b + ('post_attention_norm.weight' if arch in ('qwen35moe', 'gpt-oss', 'glm4moe') else 'ffn_norm.weight'), W)
        if arch == 'qwen35moe' and i % 4 != 3:
            add(b + 'ssm_a', (32,), (0, (-rng.uniform(1, 16, 32)).astype('<f4').tobytes()))
            add(b + 'ssm_dt.bias', (32,), (0, rng.uniform(-6, -2, 32).astype('<f4').tobytes()))
            mat(b + 'ssm_beta_alpha', W, 64); mat(b + 'attn_qkv', W, 2 * 16 * 128 + 4096); mat(b + 'attn_gate', W, 4096); mat(b + 'ssm_out', 4096, W)
            add(b + 'ssm_conv1d.weight', (4, 8192), (0, f32((4, 8192), 0.5).tobytes())); ones(b + 'ssm_norm.weight', 128)
        elif arch == 'deepseek2':
            mat(b + 'attn_q_a', W, 256); ones(b + 'attn_q_a_norm.weight', 256); mat(b + 'attn_q_b', 256, HEADS * 64)
            mat(b + 'attn_kv_a_mqa', W, 128 + 32); ones(b + 'attn_kv_a_norm.weight', 128)
            add(b + 'attn_k_b.weight', (32, 128, HEADS), (0, f32((32, 128 * HEADS), 128 ** -0.5).tobytes())); add(b + 'attn_v_b.weight', (128, 64, HEADS), (0, f32((128, 64 * HEADS), 128 ** -0.5).tobytes()))
            mat(b + 'attn_output', HEADS * 64, W)
        else:
            mat(b + 'attn_q', W, HEADS * HD * (2 if arch == 'qwen35moe' else 1)); mat(b + 'attn_k', W, KV * HD); mat(b + 'attn_v', W, KV * HD); mat(b + 'attn_output', HEADS * HD, W)
            if arch != 'gpt-oss': ones(b + 'attn_q_norm.weight', HD); ones(b + 'attn_k_norm.weight', HD)
        if i < lead: mat(b + 'ffn_gate', W, FF); mat(b + 'ffn_up', W, FF); mat(b + 'ffn_down', FF, W); continue
        add(b + 'ffn_gate_inp.weight', (W, EXP), (0, f32((W, EXP), 3 * W ** -0.5).tobytes()))
        mat(b + 'ffn_gate_exps', W, FF, EXP); mat(b + 'ffn_up_exps', W, FF, EXP); mat(b + 'ffn_down_exps', FF, W, EXP)
        if arch == 'gpt-oss':
            for n, r in ('gate', FF), ('up', FF), ('down', W): add(b + 'ffn_%s_exps.bias' % n, (r, EXP), (0, f32((r, EXP), 0.1).tobytes()))
        if arch == 'glm4moe': vec(b + 'exp_probs_b.bias', EXP, 0.1)
        if shared: mat(b + 'ffn_gate_shexp', W, FF); mat(b + 'ffn_up_shexp', W, FF); mat(b + 'ffn_down_shexp', FF, W)
        if arch == 'qwen35moe': add(b + 'ffn_gate_inp_shexp.weight', (W,), (0, f32((W,), W ** -0.5).tobytes()))
    return o, ts

if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for arch in 'qwen3moe', 'glm4moe', 'gpt-oss', 'qwen35moe', 'deepseek2':
        for kind in sys.argv[2:] or ['Q4_0', 'Q8_0', 'Q4_K']:
            o, ts = model(arch, kind)
            o.save(os.path.join(sys.argv[1], '%s-%s.gguf' % (arch, kind)), ts)
