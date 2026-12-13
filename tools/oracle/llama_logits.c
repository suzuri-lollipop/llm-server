// Reference oracle: dumps the logits of llama.cpp for a token sequence.
//
// usage: llama_logits <model.gguf> <out.bin> <n_steps> <tok> [<tok> ...]
//
// Step 0 feeds the whole prompt and writes the logits of its last position
// (n_vocab float32). Each further step appends the greedy token and writes
// the next logits row. The generated token ids go to stdout.
#define _GNU_SOURCE
#include "llama.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void quiet(enum ggml_log_level level, const char * text, void * user) {
    (void)level; (void)text; (void)user;
}

static int argmax(const float * logits, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model.gguf> <out.bin> <n_steps> <tok> [<tok> ...]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * out_path = argv[2];
    const int n_steps = atoi(argv[3]);
    const int n_prompt = argc - 4;
    llama_token * toks = malloc(sizeof(llama_token) * n_prompt);
    for (int i = 0; i < n_prompt; ++i) toks[i] = (llama_token)strtoul(argv[4 + i], NULL, 10);

    if (!getenv("LLAMA_ORACLE_VERBOSE")) llama_log_set(quiet, NULL);
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", model_path); return 3; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.no_perf = true;
    // exact reference: no flash attention (its CPU path fuses/rounds differently)
    if (!getenv("LLAMA_ORACLE_FA")) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // FP32 KV cache: the oracle must be the exact FP32 reference, not the f16 default.
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 3; }

    FILE * out = fopen(out_path, "wb");
    if (!out) { perror(out_path); return 4; }
    struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_token next = 0;
    for (int step = 0; step < n_steps; ++step) {
        llama_batch_ext_clear(batch);
        int32_t idx = -1;
        if (step == 0) {
            for (int i = 0; i < n_prompt; ++i) {
                idx = llama_batch_ext_add_token(batch, 0, toks[i]);
                llama_pos pos = i;
                llama_batch_ext_set_pos(batch, idx, &pos);
            }
        } else {
            idx = llama_batch_ext_add_token(batch, 0, next);
            llama_pos pos = n_prompt - 1 + step;
            llama_batch_ext_set_pos(batch, idx, &pos);
        }
        if (idx < 0 || !llama_batch_ext_set_output_logits(batch, idx, true)) { fprintf(stderr, "batch setup failed\n"); return 5; }
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) { fprintf(stderr, "decode failed at step %d: rc=%d\n", step, rc); return 6; }
        const float * logits = llama_get_logits_ith(ctx, idx);
        if (!logits) { fprintf(stderr, "no logits\n"); return 7; }
        if (fwrite(logits, sizeof(float), n_vocab, out) != (size_t)n_vocab) { return 8; }
        next = (llama_token)argmax(logits, n_vocab);
        // optional fixed continuation: compare conditional logits step by step
        const char * force = getenv("LLAMA_ORACLE_FORCE");
        if (force && step + 1 < n_steps) {
            int tok = -1, off = 0;
            for (int i = 0; i <= step; ++i) {
                int n = 0;
                if (sscanf(force + off, "%d%n", &tok, &n) != 1) { tok = -1; break; }
                off += n;
                if (force[off] == ',') off++;
            }
            if (tok >= 0) next = (llama_token)tok;
        }
        printf("%d ", next);
        fflush(stdout);
    }
    printf("\n");
    fclose(out);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    free(toks);
    return 0;
}
