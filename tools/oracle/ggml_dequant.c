// Reference dequantizer: reads raw block bytes on stdin and writes the
// dequantized f32 row produced by ggml's own dequantize_row_* to stdout.
//
// usage: ggml_dequant <ggml-type-number>
#include "ggml.h"
#include "ggml-cpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <ggml-type>\n", argv[0]); return 2; }
    const enum ggml_type t = (enum ggml_type)atoi(argv[1]);
    const int bs = ggml_blck_size(t);
    const size_t bpb = ggml_type_size(t);
    if (bs <= 0 || bpb == 0) { fprintf(stderr, "bad type\n"); return 2; }
    static uint8_t buf[1 << 20];
    size_t n = fread(buf, 1, sizeof(buf), stdin);
    if (n % bpb != 0) { fprintf(stderr, "input not a multiple of block size\n"); return 3; }
    const size_t nb = n / bpb;
    float * out = malloc(sizeof(float) * nb * bs);
    const struct ggml_type_traits * tc = ggml_get_type_traits(t);
    if (!tc || !tc->to_float) { fprintf(stderr, "no to_float for type %d\n", (int)t); return 4; }
    tc->to_float(buf, out, (int64_t)(nb * bs));
    fwrite(out, sizeof(float), nb * bs, stdout);
    free(out);
    return 0;
}
