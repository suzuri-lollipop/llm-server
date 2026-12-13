// Tokenizer oracle: tokenize each line of stdin with llama.cpp's vocab.
//
// usage: llama_tokenize <model.gguf> < in.txt
//
// Prints one line per input line: the token ids without BOS, separated by
// spaces. A trailing "\n" of the input line is removed before tokenizing so
// that the ids describe the text only.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama.h"

static void quiet(enum ggml_log_level level, const char * text, void * user) {
    (void) level; (void) text; (void) user;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet, NULL);
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[1]); return 3; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    char * line = NULL;
    size_t cap = 0;
    ssize_t len;
    llama_token * ids = malloc(sizeof(llama_token) * (n_vocab + 16));
    while ((len = getline(&line, &cap, stdin)) > 0) {
        while (len > 0 && line[len - 1] == '\n') line[--len] = 0;
        bool parse_special = getenv("LLAMA_ORACLE_SPECIAL") != NULL;
        int n = llama_tokenize(vocab, line, len, ids, n_vocab + 16, false, parse_special);
        if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 4; }
        for (int i = 0; i < n; ++i) printf(i ? " %d" : "%d", ids[i]);
        printf("\n");
    }
    free(line);
    free(ids);
    llama_model_free(model);
    return 0;
}
