# 06. MXFP4 / IQ1–IQ4 / MXFP8 / STQ-Trellis (`PAIR1`) クリーンルーム仕様書 (IR)

参照仕様（コードのコピーは含まない）: `refs/llama.cpp/ggml`（`ggml.h` / `ggml-common.h` / `ggml-quants.c`）、`refs/basalt`（`tools/convert/stq.py` / `src/kernels/cpu/stq_pair_cpu.cpp` / `src/kernels/cpu/expert_layout.cpp`）。すべての多バイト整数・浮動小数点は little-endian。

---

## 1. GGML 量子化フォーマット一覧

| 名称 | ggml ID | `qk` | `block_size` (B) | bpw | 主な用途 |
| :--- | --: | --: | --: | --: | :--- |
| `IQ2_XXS` | 16 | 256 | 66 | 2.0625 | `jesdga` / `unsloth` / `AtomicChat` |
| `IQ2_XS` | 17 | 256 | 74 | 2.3125 | `unsloth` / `AtomicChat` |
| `IQ3_XXS` | 18 | 256 | 98 | 3.0625 | `unsloth` |
| `IQ1_S` | 19 | 256 | 50 | 1.5625 | `jesdga` / `unsloth` / `AtomicChat` |
| `IQ4_NL` | 20 | 32 | 18 | 4.5000 | Engram テーブル (`jesdga` / `unsloth` / `AtomicChat`) |
| `IQ3_S` | 21 | 256 | 110 | 3.4375 | `unsloth` `UD-Q2_K_XL` / `UD-IQ3_S` |
| `IQ2_S` | 22 | 256 | 82 | 2.5625 | `unsloth` / `jesdga` |
| `IQ1_M` | 29 | 256 | 56 | 1.7500 | `AtomicChat` AD / GSQ-RCO |
| `MXFP4` | 39 | 32 | 17 | 4.2500 | 公式 1214 / `AtomicChat AD-Q2_K,Q3_K` / `unsloth` / DSpark |
| `MXFP8` (Basalt Engram) | 43 (engram) | 32 | 33 | 8.2500 | `jesdga` Native 1214 Engram (1B UE8M0 + 32B E4M3) |

### 1.1 共通プリミティブ
- `e8m0_to_fp32_half(u8 e)` (`MXFP4`): `e < 2` なら `f32::from_bits(0x0020_0000 << e)`、それ以外は `f32::from_bits(((e - 1) as u32) << 23)`（`e = 255` も NaN ではなく `2^127`）。
- `kvalues_fp4[16]`: `[0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]`。
- `kvalues_iq4nl[16]`: `[-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]`。
- `ksigns_iq2xs(s: u8)` (`s ∈ 0..127`): `s | ((s.count_ones() as u8 & 1) << 7)`（偶パリティ 8 bit 符号マスク、bit `j == 1` で `-1.0`）。
- 6 種の格子コードブック（`KGRID_IQ2_XXS[256]`, `KGRID_IQ2_XS[512]`, `KGRID_IQ2_S[1024]`, `KGRID_IQ3_XXS[256]`, `KGRID_IQ3_S[512]`, `KGRID_IQ1_S[2048]`）は `crates/gguf/src/iq_grids.rs` に 16-bit パック定数として保持（SHA-256 検証済み）。

### 1.2 ブロック逆量子化ルール
- **`MXFP4` (17 B / 32)**: `b[0] = e`, `qs = b[1..17]`。`d = e8m0_to_fp32_half(e)`、`y[j] = fp4[qs[j] & 15] * d`, `y[j+16] = fp4[qs[j] >> 4] * d`。
- **`IQ4_NL` (18 B / 32)**: `d = f16(b[0..2])`, `qs = b[2..18]`。`y[j] = d * iq4nl[qs[j] & 15]`, `y[j+16] = d * iq4nl[qs[j] >> 4]`。
- **`IQ2_XXS` (66 B / 256)**: `d = f16(b[0..2])`。8 サブブロック各 8 B (`gidx[0..4]`, `u32 aux1`)、`db = d * (0.5 + (aux1 >> 28)) * 0.25`、各 `l=0..3` で `signs = ksigns((aux1 >> (7*l)) & 0x7f)`、`grid = iq2xxs_grid[gidx[l]]`（値 `{8, 25, 43}`）。
- **`IQ2_XS` (74 B / 256)**: `d = f16(b[0..2])`, `u16 qs[32]` (`b[2..66]`), `scales[8]` (`b[66..74]`)。`db[0/1] = d * (0.5 + sc4) * 0.25`、`gidx = q16 & 0x1ff`、`signs = ksigns(q16 >> 9)`。
- **`IQ2_S` (82 B / 256)**: `d = f16(b[0..2])`, `qs[32]` (`b[2..34]`), `signs[32]` (`b[34..66]`, 生符号), `qh[8]` (`b[66..74]`), `scales[8]` (`b[74..82]`)。`gidx = qs[4*ib+l] | (((qh[ib] >> (2*l)) & 3) << 8)`。
- **`IQ3_XXS` (98 B / 256)**: `d = f16(b[0..2])`, `qs[64]` (`b[2..66]`), `u32 aux[8]` (`b[66..98]`)。`db = d * (0.5 + (aux >> 28)) * 0.5`、`signs = ksigns((aux >> (7*l)) & 0x7f)`、4 値格子 `iq3xxs_grid`（`{4,12,20,28,36,44,52,62}`）を 2 個組で 8 値。
- **`IQ3_S` (110 B / 256)**: `d = f16(b[0..2])`, `qs[64]` (`b[2..66]`), `qh[8]` (`b[66..74]`), `signs[32]` (`b[74..106]`), `scales[4]` (`b[106..110]`)。`db = d * (1 + 2 * sc4)`、`gidx1/2` は `qh[ib]` の各 1 bit を bit 8 に結合、`iq3s_grid`（`2*sym + 1`）。
- **`IQ1_S` (50 B / 256)**: `d = f16(b[0..2])`, `qs[32]` (`b[2..34]`), `u16 qh[8]` (`b[34..50]`)。`dl = d * (2 * ((q >> 12) & 7) + 1)`、`delta = (q & 0x8000 != 0) ? -0.125 : 0.125`、`gidx = qs[4*ib+l] | (((q >> (3*l)) & 7) << 8)`、`y = dl * (grid_i8[j] + delta)`。
- **`IQ1_M` (56 B / 256)**: `qs[32]` (`b[0..32]`), `qh[16]` (`b[32..48]`), `u16 sc[4]` (`b[48..56]`)。`d_u16 = (sc[0]>>12) | ((sc[1]>>8)&0xf0) | ((sc[2]>>4)&0xf00) | (sc[3]&0xf000)`、16 値毎の 3 bit スケール `sc3 = (sc[sb>>2] >> (3*(sb&3))) & 7`、`dl = d * (2*sc3 + 1)`、8 値毎の nibble `(qh[g>>1] >> (4*(g&1))) & 0xf`（下位 3 bit が `gidx` 上位、bit 3 が `delta` 符号）。

---

## 2. STQ-Trellis (`PAIR1`, Basalt `experts.layout` v8)

- **Type ID**: `192..=212`（21 段階、`n = 24 + 2*(type_id - 192) ∈ {24, 26, ..., 64}`、1.500〜4.000 bpw）。次元は `n_in, n_out` とも `128` の倍数。
- **タイル配置**: 16×16 タイル（`2*n` バイト = `nw = n/2` 個の LE `u32`）をペア優先 `[OT/2][IT][2][n]` で格納：
  `tile_byte_offset(kt, nt) = ((nt / 2) * IT + kt) * (4 * n) + (nt % 2) * (2 * n)`。
- **エキスパートブロブ**: `[gate_trellis | up_trellis | down_trellis | suh_g (F16[D]) | svh_g (F16[d_ff]) | suh_u (F16[D]) | svh_u (F16[d_ff]) | suh_d (F16[d_ff]) | svh_d (F16[D])]`。
- **16-bit テールバイティングコードワード抽出**（ペア `j = 0..127`）:
  `e = ((2*j + 2) * n) >> 4`, `hi = (e - 1) / 32`, `lo = (hi + nw - 1) % nw`, `v64 = (w32[lo] << 32) | w32[hi]`, `cw = (v64 >> ((hi + 1)*32 - e)) & 0xFFFF`。
- **座標写像 (`tensorCorePerm`)**:
  `in = 2 * ((j / 4) % 4) + 8 * (j % 2)`, `out = (j / 16) + 8 * ((j % 4) / 2)` へ `(w0, w1)` を `(in, out)` と `(in + 1, out)` に配置。
- **コードワード復号 (`pair1-w16-v1`, SHA-256 `c089b4eb`)**:
  `prod = cw.wrapping_mul(mult)`, `rprod = prod.rotate_left(rot)`。
  - **FP16 参照**: `half_sum_scaled(prod & mask0)` と `half_sum_scaled(rprod & mask1)`（2 つの FP16 半語を F32 加算 → FP16 丸め → ×4096 → FP16 丸め）。
  - **純整数高速 GEMV (`decode_tile_i32`)**: 各半語 `x = raw16 & (mask16 & 0x0FFF)`, `u = x + max(x - 2048, 0)`, `mag = u + max(u - 4096, 0)`、符号適用後に 2 半語を加算（`×4096` スケールの厳密整数、`|wq| ≤ 15464`）。
- **Hadamard-128 変換と全体射影**:
  正規化 Sylvester-Hadamard-128（蝶形サイズ 1, 2, 4, 8, 16, 32, 64 後に `/ sqrt(128)`）を用い、`y = svh ⊙ (H_n @ (inner @ (H_k @ (suh ⊙ x))))`。CPU 側は入力を `q15`（`amax / 16384`）へ量子化して `i32` 4-lane 累積（オーバーフロー無し、スカラー/AVX2 ビット一致）する。
