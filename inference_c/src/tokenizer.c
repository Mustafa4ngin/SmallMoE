/*
 * tokenizer.c -- UmAI C inference engine
 *
 * Full BPE tokenizer: loads from tokenizer.bin, GPT2-style byte-level BPE.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "tokenizer.h"

/* ============================================================================
 * Hash helpers
 * ============================================================================ */

static uint32_t fnv1a(const char *data, int len) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= (uint8_t)data[i];
        h *= 16777619u;
    }
    return h;
}

static uint32_t hash_pair(int a, int b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    /* mix64 */
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return (uint32_t)(key & (MERGE_HASH_SIZE - 1));
}

static void vocab_hash_insert(Tokenizer *tok, const char *key, int key_len, int value) {
    uint32_t h = fnv1a(key, key_len) & (TOK_HASH_SIZE - 1);
    TokHashEntry *e = (TokHashEntry *)malloc(sizeof(TokHashEntry));
    e->key = (char *)malloc(key_len + 1);
    memcpy(e->key, key, key_len);
    e->key[key_len] = '\0';
    e->value = value;
    e->next = tok->vocab_hash[h];
    tok->vocab_hash[h] = e;
}

static int vocab_hash_lookup(Tokenizer *tok, const char *key, int key_len) {
    uint32_t h = fnv1a(key, key_len) & (TOK_HASH_SIZE - 1);
    for (TokHashEntry *e = tok->vocab_hash[h]; e; e = e->next) {
        if (strlen(e->key) == (size_t)key_len && memcmp(e->key, key, key_len) == 0)
            return e->value;
    }
    return -1;
}

static void merge_hash_insert(Tokenizer *tok, int a_id, int b_id, int rank, int merged_id) {
    uint32_t h = hash_pair(a_id, b_id);
    MergeHashEntry *e = (MergeHashEntry *)malloc(sizeof(MergeHashEntry));
    e->key = ((uint64_t)(uint32_t)a_id << 32) | (uint32_t)b_id;
    e->rank = rank;
    e->merged_id = merged_id;
    e->next = tok->merge_hash[h];
    tok->merge_hash[h] = e;
}

/* Returns rank (0-based, lower=higher priority), or -1 if not found */
static int merge_hash_lookup(Tokenizer *tok, int a_id, int b_id, int *out_merged_id) {
    uint32_t h = hash_pair(a_id, b_id);
    uint64_t key = ((uint64_t)(uint32_t)a_id << 32) | (uint32_t)b_id;
    for (MergeHashEntry *e = tok->merge_hash[h]; e; e = e->next) {
        if (e->key == key) {
            if (out_merged_id) *out_merged_id = e->merged_id;
            return e->rank;
        }
    }
    return -1;
}

/* ============================================================================
 * GPT2 byte-level encoding table
 * ============================================================================ */

static void init_byte_tables(Tokenizer *tok) {
    /*
     * GPT2 byte-to-char mapping:
     * - Printable ASCII (33-126) and some Latin-1 (161-172, 174-255) map to themselves
     * - Remaining bytes (0-32, 127-160, 173) map to U+0100..U+0143
     */
    int bs[256], cs[256];
    int n_direct = 0;

    /* Direct-mapped bytes */
    for (int b = '!'; b <= '~'; b++) { bs[n_direct] = b; cs[n_direct] = b; n_direct++; }
    for (int b = 0xa1; b <= 0xac; b++) { bs[n_direct] = b; cs[n_direct] = b; n_direct++; }
    for (int b = 0xae; b <= 0xff; b++) { bs[n_direct] = b; cs[n_direct] = b; n_direct++; }

    /* Mark which bytes are direct-mapped */
    int is_direct[256] = {0};
    for (int i = 0; i < n_direct; i++) is_direct[bs[i]] = 1;

    /* Remaining bytes map to U+0100+ */
    int unicode_offset = 256;
    int total = n_direct;
    for (int b = 0; b < 256; b++) {
        if (!is_direct[b]) {
            bs[total] = b;
            cs[total] = unicode_offset++;
            total++;
        }
    }

    /* Initialize reverse table */
    memset(tok->unicode_to_byte, -1, sizeof(tok->unicode_to_byte));

    /* Build byte_to_chars (UTF-8 encoding of the unicode char) */
    for (int i = 0; i < 256; i++) {
        int byte_val = bs[i];
        int cp = cs[i];  /* unicode codepoint */

        /* Encode codepoint to UTF-8 */
        if (cp < 0x80) {
            tok->byte_to_chars[byte_val][0] = (char)cp;
            tok->byte_to_chars_len[byte_val] = 1;
        } else if (cp < 0x800) {
            tok->byte_to_chars[byte_val][0] = (char)(0xC0 | (cp >> 6));
            tok->byte_to_chars[byte_val][1] = (char)(0x80 | (cp & 0x3F));
            tok->byte_to_chars_len[byte_val] = 2;
        } else {
            tok->byte_to_chars[byte_val][0] = (char)(0xE0 | (cp >> 12));
            tok->byte_to_chars[byte_val][1] = (char)(0x80 | ((cp >> 6) & 0x3F));
            tok->byte_to_chars[byte_val][2] = (char)(0x80 | (cp & 0x3F));
            tok->byte_to_chars_len[byte_val] = 3;
        }

        /* Reverse mapping */
        if (cp < 512) {
            tok->unicode_to_byte[cp] = byte_val;
        }
    }
}

/* Decode a UTF-8 codepoint from string, return bytes consumed */
static int utf8_decode(const char *s, int *cp_out) {
    uint8_t c = (uint8_t)s[0];
    if (c < 0x80) { *cp_out = c; return 1; }
    if ((c & 0xE0) == 0xC0) { *cp_out = ((c & 0x1F) << 6) | (s[1] & 0x3F); return 2; }
    if ((c & 0xF0) == 0xE0) { *cp_out = ((c & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F); return 3; }
    if ((c & 0xF8) == 0xF0) { *cp_out = ((c & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F); return 4; }
    *cp_out = c; return 1;
}

/* ============================================================================
 * Load from tokenizer.bin
 * ============================================================================ */

int tokenizer_load(Tokenizer *tok, const char *bin_path) {
    memset(tok, 0, sizeof(*tok));
    init_byte_tables(tok);

    FILE *fp = fopen(bin_path, "rb");
    if (!fp) {
        fprintf(stderr, "tokenizer_load: cannot open %s\n", bin_path);
        return -1;
    }

    /* Checked fread: jump to fail on truncated file */
    #define RD(ptr, sz, n) do { if (fread(ptr, sz, n, fp) != (size_t)(n)) goto fail; } while(0)

    /* Read header */
    char magic[4];
    uint32_t version, vocab_size, num_merges, num_specials;
    int32_t bos_id, eos_id, pad_id;

    RD(magic, 1, 4);
    if (memcmp(magic, "GWTK", 4) != 0) {
        fprintf(stderr, "tokenizer_load: bad magic\n");
        fclose(fp);
        return -1;
    }
    RD(&version, 4, 1);
    RD(&vocab_size, 4, 1);
    RD(&num_merges, 4, 1);
    RD(&num_specials, 4, 1);
    RD(&bos_id, 4, 1);
    RD(&eos_id, 4, 1);
    RD(&pad_id, 4, 1);

    tok->vocab_size = (int)vocab_size;
    tok->bos_token_id = bos_id;
    tok->eos_token_id = eos_id;
    tok->pad_token_id = pad_id;

    printf("  Tokenizer: vocab=%d, merges=%d, specials=%d\n",
           tok->vocab_size, (int)num_merges, (int)num_specials);

    /* Allocate vocab arrays */
    tok->id_to_token = (char **)calloc(vocab_size, sizeof(char *));
    tok->token_lengths = (int *)calloc(vocab_size, sizeof(int));

    /* Read vocab section */
    for (uint32_t i = 0; i < vocab_size; i++) {
        uint16_t token_len;
        RD(&token_len, 2, 1);
        char *s = (char *)malloc(token_len + 1);
        if (token_len > 0) RD(s, 1, token_len);
        s[token_len] = '\0';
        tok->id_to_token[i] = s;
        tok->token_lengths[i] = token_len;

        /* Insert into vocab hash */
        if (token_len > 0) {
            vocab_hash_insert(tok, s, token_len, (int)i);
        }
    }

    /* Read merges section */
    tok->num_merges = (int)num_merges;
    tok->merges = (MergeRule *)malloc(num_merges * sizeof(MergeRule));
    for (uint32_t i = 0; i < num_merges; i++) {
        uint32_t a_id, b_id, merged_id;
        RD(&a_id, 4, 1);
        RD(&b_id, 4, 1);
        RD(&merged_id, 4, 1);
        tok->merges[i].a_id = (int)a_id;
        tok->merges[i].b_id = (int)b_id;
        tok->merges[i].merged_id = (int)merged_id;

        /* Insert into merge hash */
        merge_hash_insert(tok, (int)a_id, (int)b_id, (int)i, (int)merged_id);
    }

    /* Skip special tokens section (already have IDs from header) */
    /* Just read past it */
    for (uint32_t i = 0; i < num_specials; i++) {
        uint32_t tok_id;
        uint16_t content_len;
        uint8_t is_special;
        RD(&tok_id, 4, 1);
        RD(&content_len, 2, 1);
        fseek(fp, content_len, SEEK_CUR);
        RD(&is_special, 1, 1);
    }

    fclose(fp);
    #undef RD
    return 0;

fail:
    fprintf(stderr, "tokenizer_load: truncated file %s\n", bin_path);
    fclose(fp);
    tokenizer_free(tok);
    #undef RD
    return -1;
}

void tokenizer_free(Tokenizer *tok) {
    if (tok->id_to_token) {
        for (int i = 0; i < tok->vocab_size; i++)
            free(tok->id_to_token[i]);
        free(tok->id_to_token);
    }
    free(tok->token_lengths);
    free(tok->merges);

    /* Free vocab hash */
    for (int i = 0; i < TOK_HASH_SIZE; i++) {
        TokHashEntry *e = tok->vocab_hash[i];
        while (e) {
            TokHashEntry *next = e->next;
            free(e->key);
            free(e);
            e = next;
        }
    }

    /* Free merge hash */
    for (int i = 0; i < MERGE_HASH_SIZE; i++) {
        MergeHashEntry *e = tok->merge_hash[i];
        while (e) {
            MergeHashEntry *next = e->next;
            free(e);
            e = next;
        }
    }

    memset(tok, 0, sizeof(*tok));
}

/* ============================================================================
 * Vocab lookup
 * ============================================================================ */

int tokenizer_vocab_lookup(Tokenizer *tok, const char *str, int len) {
    return vocab_hash_lookup(tok, str, len);
}

/* ============================================================================
 * Pre-tokenization: simplified GPT2/Qwen3 regex
 * ============================================================================
 * Splits text into "words" that BPE operates on independently.
 * Qwen3 regex: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *
 * Simplified version that handles the main cases:
 * - Letter sequences (optionally preceded by space/punct)
 * - Digit sequences
 * - Whitespace sequences
 * - Punctuation sequences
 */

/* Check if byte is start of a UTF-8 letter (simplified: ASCII alpha or multi-byte) */
static int is_letter_start(const char *s) {
    uint8_t c = (uint8_t)*s;
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 1;
    if (c >= 0xC0) return 1;  /* multi-byte UTF-8 = likely a letter */
    return 0;
}

static int is_digit(char c) {
    return c >= '0' && c <= '9';
}

static int is_whitespace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/* Get length of a UTF-8 character */
static int utf8_len(uint8_t c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

/* Check for contraction suffixes: 's 't 're 've 'm 'll 'd (case-insensitive) */
static int match_contraction(const char *s, int remaining) {
    if (remaining < 2 || s[0] != '\'') return 0;
    char c = s[1] | 0x20;  /* lowercase */
    if (c == 's' || c == 't' || c == 'm' || c == 'd') return 2;
    if (remaining >= 3) {
        char c2 = s[2] | 0x20;
        if (c == 'r' && c2 == 'e') return 3;
        if (c == 'v' && c2 == 'e') return 3;
        if (c == 'l' && c2 == 'l') return 3;
    }
    return 0;
}

/*
 * pre_tokenize: split text into pre-tokens.
 * Returns array of (start, len) pairs. Caller must free.
 *
 * Implements GPT2/Qwen3 regex pattern:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   | [^\r\n\p{L}\p{N}]?\p{L}+
 *   | \p{N}
 *   | ?[^\s\p{L}\p{N}]+[\r\n]*
 *   | \s*[\r\n]+
 *   | \s+(?!\S)
 *   | \s+
 */
typedef struct { int start; int len; } PreToken;

static PreToken *pre_tokenize(const char *text, int text_len, int *out_count) {
    int cap = 256;
    PreToken *tokens = (PreToken *)malloc(cap * sizeof(PreToken));
    int count = 0;
    int i = 0;

    #define EMIT(s, l) do { \
        if ((l) > 0) { \
            if (count >= cap) { \
                cap *= 2; \
                PreToken *new_tokens = (PreToken *)realloc(tokens, cap * sizeof(PreToken)); \
                if (new_tokens == NULL) { free(tokens); return NULL; } \
                tokens = new_tokens; \
            } \
            tokens[count].start = (s); tokens[count].len = (l); count++; \
        } \
    } while(0)

    while (i < text_len) {
        int start = i;
        int remaining = text_len - i;

        /* 1. Contractions: 's 't 're 've 'm 'll 'd */
        int clen = match_contraction(text + i, remaining);
        if (clen > 0) {
            EMIT(start, clen);
            i += clen;
            continue;
        }

        /* 2. Optional non-letter/non-digit/non-newline + letters */
        if (is_letter_start(text + i)) {
            while (i < text_len && is_letter_start(text + i))
                i += utf8_len((uint8_t)text[i]);
            EMIT(start, i - start);
            continue;
        }

        /* 3. Single digit */
        if (is_digit(text[i])) {
            i++;
            EMIT(start, 1);
            continue;
        }

        /* 4. Space/non-letter-digit prefix + letters or digits */
        if (text[i] == ' ' && i + 1 < text_len) {
            if (is_letter_start(text + i + 1)) {
                i++;  /* consume space */
                while (i < text_len && is_letter_start(text + i))
                    i += utf8_len((uint8_t)text[i]);
                EMIT(start, i - start);
                continue;
            }
            if (is_digit(text[i + 1])) {
                i += 2;  /* space + digit */
                EMIT(start, i - start);
                continue;
            }
        }

        /* 5. Newlines: \s*[\r\n]+ */
        if (text[i] == '\n' || text[i] == '\r') {
            while (i < text_len && (text[i] == '\n' || text[i] == '\r')) i++;
            EMIT(start, i - start);
            continue;
        }

        /* 6. Whitespace: \s+
         * GPT2 regex: \s+(?!\S) | \s+
         * The last space before a non-space char is consumed by the next
         * pre-token (as prefix). So whitespace-only runs keep all spaces.
         * But if followed by a letter/digit, the last space belongs to next token.
         */
        if (is_whitespace(text[i])) {
            while (i < text_len && is_whitespace(text[i])) i++;
            /* If followed by letter/digit, leave last whitespace for next token
             * (only when there's at least one whitespace char to emit before it) */
            if (i < text_len && (is_letter_start(text + i) || is_digit(text[i])) && i - 1 > start) {
                i--;  /* give back last whitespace */
            }
            if (i > start) {
                EMIT(start, i - start);
            }
            continue;
        }

        /* 7. Non-letter/non-digit/non-space: optional space prefix + punct sequence */
        {
            if (text[i] == ' ') i++;
            while (i < text_len && !is_whitespace(text[i]) &&
                   !is_letter_start(text + i) && !is_digit(text[i]) &&
                   match_contraction(text + i, text_len - i) == 0) {
                i += utf8_len((uint8_t)text[i]);
            }
            if (i > start) {
                EMIT(start, i - start);
                continue;
            }
            /* Fallback: consume one char */
            i += utf8_len((uint8_t)text[i]);
            EMIT(start, i - start);
        }
    }

    #undef EMIT
    *out_count = count;
    return tokens;
}

/* ============================================================================
 * BPE encoding of a single pre-token
 * ============================================================================ */

/*
 * Byte-encode a pre-token: convert raw bytes to GPT2 byte-level chars,
 * then look up each byte-char in vocab to get initial token IDs.
 */
static int byte_encode_pretoken(Tokenizer *tok, const char *text, int text_len,
                                 int *ids, int max_ids) {
    int n = 0;
    for (int i = 0; i < text_len && n < max_ids; i++) {
        uint8_t byte_val = (uint8_t)text[i];
        int char_len = tok->byte_to_chars_len[byte_val];
        int id = vocab_hash_lookup(tok, tok->byte_to_chars[byte_val], char_len);
        if (id >= 0) {
            ids[n++] = id;
        }
        /* If byte char not in vocab, skip (shouldn't happen for valid tokenizer) */
    }
    return n;
}

/*
 * Apply BPE merges to a sequence of token IDs.
 * Modifies ids[] in place, returns new length.
 */
static int apply_bpe_merges(Tokenizer *tok, int *ids, int len) {
    if (len <= 1) return len;

    /* Iterative: find best merge, apply, repeat */
    while (len > 1) {
        /* Find the merge with lowest rank (highest priority) */
        int best_rank = tok->num_merges;  /* sentinel: worse than any valid rank */
        int best_pos = -1;
        int best_merged_id = -1;

        for (int i = 0; i < len - 1; i++) {
            int merged_id;
            int rank = merge_hash_lookup(tok, ids[i], ids[i + 1], &merged_id);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_pos = i;
                best_merged_id = merged_id;
            }
        }

        if (best_pos < 0) break;  /* no more merges applicable */

        /* Apply merge at best_pos: replace ids[best_pos], ids[best_pos+1] with best_merged_id */
        ids[best_pos] = best_merged_id;
        /* Shift remaining elements left by 1 */
        for (int i = best_pos + 1; i < len - 1; i++) {
            ids[i] = ids[i + 1];
        }
        len--;
    }

    return len;
}

/* ============================================================================
 * Encode (text -> tokens)
 * ============================================================================ */

/* Known special token patterns to scan for before pre-tokenization */
static const char *SPECIAL_PATTERNS[] = {
    "<|im_start|>", "<|im_end|>", "<|endoftext|>",
    "<|object_ref_start|>", "<|object_ref_end|>",
    "<|box_start|>", "<|box_end|>",
    "<|quad_start|>", "<|quad_end|>",
    "<|vision_start|>", "<|vision_end|>",
    "<|vision_pad|>", "<|image_pad|>",
    "<|file_sep|>",
    "<tool_response>", "</tool_response>",
    "<think>", "</think>",
    NULL
};

/*
 * Split text into segments: alternating between special tokens and normal text.
 * Returns array of {start, len, is_special} triples.
 */
typedef struct { int start; int len; int token_id; } Segment;

static Segment *split_special_tokens(Tokenizer *tok, const char *text, int text_len,
                                      int *out_count) {
    int cap = 64;
    Segment *segs = (Segment *)malloc(cap * sizeof(Segment));
    int count = 0;
    int pos = 0;

    while (pos < text_len) {
        /* Try to match a special token at current position */
        int matched = 0;
        for (int s = 0; SPECIAL_PATTERNS[s]; s++) {
            int slen = strlen(SPECIAL_PATTERNS[s]);
            if (pos + slen <= text_len && memcmp(text + pos, SPECIAL_PATTERNS[s], slen) == 0) {
                int sid = vocab_hash_lookup(tok, SPECIAL_PATTERNS[s], slen);
                if (sid >= 0) {
                    if (count >= cap) { \
                        cap *= 2; \
                        Segment *new_segs = (Segment *)realloc(segs, cap * sizeof(Segment)); \
                        if (new_segs == NULL) { free(segs); return NULL; } \
                        segs = new_segs; \
                    }
                    segs[count].start = pos;
                    segs[count].len = slen;
                    segs[count].token_id = sid;
                    count++;
                    pos += slen;
                    matched = 1;
                    break;
                }
            }
        }
        if (matched) continue;

        /* Normal text: consume until next special token (that IS in vocab) or end */
        int seg_start = pos;
        while (pos < text_len) {
            int found = 0;
            for (int s = 0; SPECIAL_PATTERNS[s]; s++) {
                int slen = strlen(SPECIAL_PATTERNS[s]);
                if (pos + slen <= text_len && memcmp(text + pos, SPECIAL_PATTERNS[s], slen) == 0) {
                    int sid = vocab_hash_lookup(tok, SPECIAL_PATTERNS[s], slen);
                    if (sid >= 0) { found = 1; break; }
                }
            }
            if (found) break;
            pos++;
        }
        if (pos > seg_start) {
            if (count >= cap) {
                cap *= 2;
                Segment *new_segs = (Segment *)realloc(segs, cap * sizeof(Segment));
                if (new_segs == NULL) { free(segs); *out_count = 0; return NULL; }
                segs = new_segs;
            }
            segs[count].start = seg_start;
            segs[count].len = pos - seg_start;
            segs[count].token_id = -1;  /* normal text */
            count++;
        }
    }

    *out_count = count;
    return segs;
}

/* Encode a segment of normal (non-special) text using BPE */
static int encode_normal_text(Tokenizer *tok, const char *text, int text_len,
                               int *tokens, int max_tokens) {
    int num_pretokens;
    PreToken *pretokens = pre_tokenize(text, text_len, &num_pretokens);

    int total = 0;
    int temp_ids[TOK_MAX_TOKEN_LEN];

    for (int p = 0; p < num_pretokens && total < max_tokens; p++) {
        const char *pt_text = text + pretokens[p].start;
        int pt_len = pretokens[p].len;

        int n_ids = byte_encode_pretoken(tok, pt_text, pt_len, temp_ids, TOK_MAX_TOKEN_LEN);
        n_ids = apply_bpe_merges(tok, temp_ids, n_ids);

        for (int i = 0; i < n_ids && total < max_tokens; i++) {
            tokens[total++] = temp_ids[i];
        }
    }

    free(pretokens);
    return total;
}

int tokenizer_encode(Tokenizer *tok,
                     const char *text,
                     int        *tokens,
                     int         max_tokens) {
    if (!tok || !text || !tokens || max_tokens <= 0) return -1;

    int text_len = (int)strlen(text);
    if (text_len == 0) return 0;

    /* Split text into special token segments and normal text segments */
    int num_segs;
    Segment *segs = split_special_tokens(tok, text, text_len, &num_segs);

    int total = 0;
    for (int s = 0; s < num_segs && total < max_tokens; s++) {
        if (segs[s].token_id >= 0) {
            /* Special token: emit directly */
            tokens[total++] = segs[s].token_id;
        } else {
            /* Normal text: BPE encode */
            total += encode_normal_text(tok, text + segs[s].start, segs[s].len,
                                         tokens + total, max_tokens - total);
        }
    }

    free(segs);
    return total;
}

/* ============================================================================
 * Decode (tokens -> text)
 * ============================================================================ */

int tokenizer_decode(Tokenizer *tok,
                     const int  *tokens,
                     int         num_tokens,
                     char       *text,
                     int         max_bytes) {
    if (!tok || !tokens || num_tokens <= 0 || !text || max_bytes <= 0) return -1;

    int pos = 0;

    for (int t = 0; t < num_tokens; t++) {
        int id = tokens[t];
        if (id < 0 || id >= tok->vocab_size) continue;

        const char *tok_str = tok->id_to_token[id];
        int tok_len = tok->token_lengths[id];
        if (!tok_str || tok_len == 0) continue;

        /* Convert byte-level chars back to raw bytes */
        int i = 0;
        while (i < tok_len && pos < max_bytes - 1) {
            int cp;
            int char_bytes = utf8_decode(tok_str + i, &cp);

            /* Look up unicode codepoint in reverse table */
            int byte_val = -1;
            if (cp < 512) {
                byte_val = tok->unicode_to_byte[cp];
            }

            if (byte_val >= 0) {
                text[pos++] = (char)byte_val;
            } else {
                /* Not a byte-level char, copy UTF-8 directly */
                /* (happens for special tokens like <|im_start|>) */
                for (int j = 0; j < char_bytes && pos < max_bytes - 1; j++) {
                    text[pos++] = tok_str[i + j];
                }
            }
            i += char_bytes;
        }
    }

    text[pos] = '\0';
    return pos;
}

/* ============================================================================
 * Special tokens
 * ============================================================================ */

int tokenizer_is_special(Tokenizer *tok, int token_id) {
    /* Qwen3.5: special tokens start at 248044 (<|endoftext|>) */
    if (token_id >= 248044 && token_id < tok->vocab_size) return 1;
    return 0;
}
