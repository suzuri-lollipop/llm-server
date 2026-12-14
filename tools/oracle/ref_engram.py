#!/usr/bin/env python3
"""Independent numpy reference of the 'head only + Engram' synthetic Hy4 model.

Reads a GGUF written by verify's synthetic writer, recomputes the logits of
one token for the configuration where attention and FFN outputs are zero and
the hyper-connection mixers are zero (so only the embedding, the stream
gates, the Engram modules and the head matter), following llama.cpp's graph
with explicit (channel, stream) indexing. Usage: ref_engram.py MODEL.gguf TOK
"""
import struct, sys, json
import numpy as np

def read_gguf(path):
    f = open(path, 'rb')
    magic, version, n_tensors, n_kv = struct.unpack('<4sIQQ', f.read(24))
    assert magic == b'GGUF'
    def rd_string():
        (n,) = struct.unpack('<Q', f.read(8)); return f.read(n).decode()
    def rd_value(t):
        if t == 4: return struct.unpack('<I', f.read(4))[0]
        if t == 5: return struct.unpack('<i', f.read(4))[0]
        if t == 6: return struct.unpack('<f', f.read(4))[0]
        if t == 7: return struct.unpack('<?', f.read(1))[0]
        if t == 8: return rd_string()
        if t == 9:
            (et,) = struct.unpack('<I', f.read(4)); (n,) = struct.unpack('<Q', f.read(8))
            return [rd_value(et) for _ in range(n)]
        if t == 0: return struct.unpack('<B', f.read(1))[0]
        if t == 10: return struct.unpack('<Q', f.read(8))[0]
        if t == 12: return struct.unpack('<d', f.read(8))[0]
        raise Exception(f'type {t}')
    kv = {}
    for _ in range(n_kv):
        k = rd_string(); (t,) = struct.unpack('<I', f.read(4)); kv[k] = rd_value(t)
    tensors = {}
    for _ in range(n_tensors):
        name = rd_string(); (nd,) = struct.unpack('<I', f.read(4))
        dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
        ty, off = struct.unpack('<IQ', f.read(12))
        tensors[name] = [dims, ty, off]
    align = kv.get('general.alignment', 32)
    pos = (f.tell() + align - 1) // align * align
    data = {}
    for name, (dims, ty, off) in tensors.items():
        n = int(np.prod(dims))
        f.seek(pos + off)
        if ty == 0:
            data[name] = np.frombuffer(f.read(4 * n), dtype='<f4').reshape(dims[::-1]).astype(np.float64)
    return kv, data

def rms(x, eps, axis=-1):
    return x / np.sqrt(np.mean(x * x, axis=axis, keepdims=True) + eps)

def main():
    kv, d = read_gguf(sys.argv[1]); tok = int(sys.argv[2])
    n = kv['hy_v4_flash.embedding_length']; hc = kv['hy_v4_flash.hyper_connection.count']
    layers = kv['hy_v4_flash.block_count']; eps = kv['hy_v4_flash.attention.layer_norm_rms_epsilon']
    hc_eps = kv['hy_v4_flash.hyper_connection.epsilon']; mag = kv['hy_v4_flash.hyper_connection.magnitude']
    EEPS = 1.1920929e-07
    ple_layers = kv.get('hy_v4_flash.ple.layers', [])
    # embedding: ggml [n_embd, vocab] -> row-major [vocab, n]
    x = np.tile(d['token_embd.weight'][tok][None, :], (hc, 1))  # [s, c]
    def hc_reduce(x, pre):  # sum_s x[s,:] * pre[s]
        return np.einsum('sc,s->c', x, pre)
    for l in range(layers):
        p = f'blk.{l}.'
        if l in ple_layers:
            # rows: identity token map, token 26 at position 0 -> padded history;
            # with engram_kv = 0 the rows do not matter; otherwise hash
            mult = kv['hy_v4_flash.ple.layer_multipliers']; off = kv['hy_v4_flash.ple.head_offsets']
            sizes = kv['hy_v4_flash.ple.head_vocab_sizes']; nhead = kv['hy_v4_flash.ple.heads_per_ngram']
            m = ple_layers.index(l)
            cols = 2 * nhead
            pad = 0
            toks = [tok, pad, pad]
            rows = []
            rolling = toks[0] * mult[m * 3]
            for o in (1, 2):
                rolling ^= toks[o] * mult[m * 3 + o]
                for h in range(nhead):
                    col = (o - 1) * nhead + h
                    rows.append(rolling % sizes[m * cols + col] + off[m * cols + col])
            table = d['per_layer_token_embd.weight']  # ggml [16, rows] -> [rows, 16]
            r_rows = table[rows]  # [cols, 16] (row-major: rows x head_dim)
            r = r_rows
            r = rms(r, EEPS, axis=-1) * d[p + 'engram_lookup_norm.weight']  # row-major [cols, 16]
            r = r.reshape(-1)
            kvv = d[p + 'engram_kv.weight'] @ r + d[p + 'engram_kv_b.weight'].reshape(-1)  # [n*(hc+1)], j = c + n*s
            kvv = kvv.reshape(hc + 1, n)  # [s, c]
            key, value = kvv[:hc], kvv[hc]
            xn = rms(x, EEPS, axis=-1) * d[p + 'engram_gate.weight']  # row-major [hc, n]
            keyn = rms(key, EEPS, axis=-1)
            dot = np.sum(xn * keyn, axis=-1) / np.sqrt(n)
            gate = 1 / (1 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
            signal = rms(value, EEPS) * d[p + 'engram_pre_gamma.weight']  # [c]
            scale = gate[:, None] + d[p + 'engram_hc_scale.weight']  # [s, c]
            delta = signal[None, :] * scale
            if '--debug' in sys.argv:
                def db(name, a):
                    a = np.asarray(a).reshape(-1); print(f"  engram L{l} {name}: shape {np.asarray(a).shape} norm {np.linalg.norm(a):.6f} first {a[:6].round(5).tolist()}")
                db('rows', r_rows); db('r', r); db('kv', kvv); db('key', key); db('value', value); db('xn', xn); db('keyn', keyn); db('gate', gate); db('signal', signal); db('scale', scale); db('delta', delta)
            x = x + delta
        for which in ('attn', 'ffn'):
            flat = rms(x.reshape(-1), eps)
            mixes = d[p + f'hc_{which}_fn.weight'].reshape(-1, flat.size) @ flat  # ggml [hc*n, 2hc] -> [2hc, hc*n]
            scale = d[p + f'hc_{which}_scale.weight']; base = d[p + f'hc_{which}_base.weight']
            pre = 1 / (1 + np.exp(-(mixes[:hc] * scale[0] + base[:hc]))) + hc_eps
            post = mag / (1 + np.exp(-(mixes[hc:] * scale[1] + base[hc:]))) + hc_eps
            cur = hc_reduce(x, pre)
            # the block output is zero in this configuration (attn_output / ffn outputs zeroed)
            x = x  # + 0 * post[:, None]
    flat = rms(x.reshape(-1), eps)
    mixes = d['output_hc_fn.weight'].reshape(-1, flat.size) @ flat
    pre = 1 / (1 + np.exp(-(mixes * d['output_hc_scale.weight'][0] + d['output_hc_base.weight']))) + hc_eps
    cur = hc_reduce(x, pre)
    cur = rms(cur, eps) * d['output_norm.weight']
    logits = d['output.weight'] @ cur  # ggml [n, vocab] -> [vocab, n] @ [n]
    top = np.argsort(-logits)[:5]
    print(json.dumps({'top': [(int(i), float(logits[i])) for i in top], 'norm': float(np.linalg.norm(logits)), 'first3': [float(v) for v in logits[:3]]}))

main()
