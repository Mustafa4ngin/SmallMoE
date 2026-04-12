/*
 * tokenizer.h — Qwen3-8B-BitNet C inference engine
 *
 * BPE tokenizer. Loads from tokenizer.json (HuggingFace format).
 */

#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdint.h>
#include <stddef.h>

/* ============================================================================
 * BPE Tokenizer
 * ============================================================================
 * Qwen3 tokenizer: BPE with byte-level encoding.
 * - Vocab: ~151936 tokens
 * - Merges: learned BPE merge rules
 * - Pre-tokenizer: whitespace + punctuation split, then byte-level
 * - Special tokens: <|im_start|>, <|im_end|>, etc.
 */

#define MAX_TOKEN_LEN 256
#define MAX_VOCAB_SIZE 200000

typedef struct {
    char token[MAX_TOKEN_LEN];
    int  id;
} VocabEntry;

typedef struct {
    char pair[2][MAX_TOKEN_LEN];
} MergeRule;

typedef struct {
    /* Vocab: token string -> id */
    VocabEntry *vocab;      /* array, size = vocab_size */
    int         vocab_size;

    /* Reverse: id -> token string */
    char **id_to_token;     /* array of strings, size = vocab_size */

    /* Merges: ordered list of (token1, token2) -> new_token */
    MergeRule *merges;
    int        num_merges;

    /* Special tokens */
    int bos_token_id;       /* 151643 */
    int eos_token_id;       /* 151645 */
    int pad_token_id;       /* 151643 (same as bos for Qwen) */
    int unk_token_id;       /* -1 (no unk in Qwen) */

    /* Byte-level encoding table */
    char byte_to_char[256][4];  /* UTF-8 char for each byte */
    int  byte_to_char_len[256];
} Tokenizer;

/* ============================================================================
 * Load / Free
 * ============================================================================ */

int  tokenizer_load(Tokenizer *tok, const char *json_path);
void tokenizer_free(Tokenizer *tok);

/* ============================================================================
 * Encode / Decode
 * ============================================================================ */

/* Encode text to token IDs.
 * tokens: output buffer (pre-allocated, max_tokens capacity)
 * Returns: number of tokens written, or -1 on error
 */
int tokenizer_encode(Tokenizer *tok,
                     const char *text,
                     int        *tokens,
                     int         max_tokens);

/* Decode token IDs to text.
 * text: output buffer (pre-allocated, max_bytes capacity)
 * Returns: bytes written (null-terminated), or -1 on error
 */
int tokenizer_decode(Tokenizer *tok,
                     const int  *tokens,
                     int         num_tokens,
                     char       *text,
                     int         max_bytes);

/* ============================================================================
 * Special token helpers
 * ============================================================================ */

int tokenizer_is_special(Tokenizer *tok, int token_id);
const char* tokenizer_get_special(Tokenizer *tok, const char *name);

#endif /* TOKENIZER_H */
