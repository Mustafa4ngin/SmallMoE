/*
 * tokenizer.h -- Qwen3.5-2B GwenBitNet C inference engine
 *
 * BPE tokenizer. Loads from tokenizer.bin (pre-converted binary).
 * GPT2-style byte-level BPE with regex pre-tokenization.
 */

#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdint.h>
#include <stddef.h>

#define TOK_MAX_TOKEN_LEN 512

/* ============================================================================
 * Merge rule: (a_id, b_id) -> merged_id
 * ============================================================================ */

typedef struct {
    int a_id;
    int b_id;
    int merged_id;
} MergeRule;

/* ============================================================================
 * Hash table for vocab lookup: token_string -> id
 * ============================================================================ */

#define TOK_HASH_SIZE (1 << 18)  /* 262144 buckets */

typedef struct TokHashEntry {
    char *key;                   /* token string (UTF-8) */
    int   value;                 /* token id */
    struct TokHashEntry *next;
} TokHashEntry;

/* ============================================================================
 * Merge lookup hash: (a_id, b_id) -> merge_rank
 * ============================================================================ */

#define MERGE_HASH_SIZE (1 << 18)

typedef struct MergeHashEntry {
    uint64_t key;                /* (a_id << 32) | b_id */
    int      rank;               /* merge priority (lower = higher priority) */
    int      merged_id;
    struct MergeHashEntry *next;
} MergeHashEntry;

/* ============================================================================
 * Tokenizer
 * ============================================================================ */

typedef struct {
    /* Vocab: id -> token string */
    char **id_to_token;          /* array of strings, size = vocab_size */
    int   *token_lengths;        /* byte length of each token string */
    int    vocab_size;

    /* Vocab lookup: string -> id */
    TokHashEntry *vocab_hash[TOK_HASH_SIZE];

    /* Merges */
    MergeRule *merges;
    int        num_merges;

    /* Merge lookup: (a_id, b_id) -> {rank, merged_id} */
    MergeHashEntry *merge_hash[MERGE_HASH_SIZE];

    /* Special tokens */
    int bos_token_id;
    int eos_token_id;
    int pad_token_id;

    /* GPT2 byte-level tables */
    /* byte_to_chars[b] = UTF-8 string for byte b */
    char byte_to_chars[256][4];
    int  byte_to_chars_len[256];
    /* char_to_byte: reverse mapping (stored in vocab_hash implicitly) */
    int  unicode_to_byte[512];   /* unicode codepoint -> byte value, for first 512 codepoints */
} Tokenizer;

/* ============================================================================
 * Load / Free
 * ============================================================================ */

int  tokenizer_load(Tokenizer *tok, const char *bin_path);
void tokenizer_free(Tokenizer *tok);

/* ============================================================================
 * Encode / Decode
 * ============================================================================ */

int tokenizer_encode(Tokenizer *tok,
                     const char *text,
                     int        *tokens,
                     int         max_tokens);

int tokenizer_decode(Tokenizer *tok,
                     const int  *tokens,
                     int         num_tokens,
                     char       *text,
                     int         max_bytes);

/* ============================================================================
 * Helpers
 * ============================================================================ */

int  tokenizer_is_special(Tokenizer *tok, int token_id);
int  tokenizer_vocab_lookup(Tokenizer *tok, const char *str, int len);

#endif /* TOKENIZER_H */
