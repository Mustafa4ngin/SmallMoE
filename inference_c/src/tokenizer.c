/*
 * tokenizer.c — Qwen3-8B-BitNet C inference engine
 *
 * BPE tokenizer implementation.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tokenizer.h"

/* ============================================================================
 * Minimal JSON extraction helpers
 * ============================================================================
 * We don't need full JSON parser — just extract vocab and merges.
 * tokenizer.json format:
 *   {"version": "1.0", "model": {"vocab": {...}, "merges": [...]}, ...}
 */

static char* json_extract_string(const char *json, const char *key, char *out, int max_len) {
    /* Find "key": "value" */
    char search[256];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char *p = strstr(json, search);
    if (!p) return NULL;
    p = strstr(p + strlen(search), ":");
    if (!p) return NULL;
    p = strstr(p, "\"");
    if (!p) return NULL;
    p++;
    int i = 0;
    while (*p && *p != '"' && i < max_len - 1) {
        if (*p == '\\' && p[1]) p++;  /* skip escape */
        out[i++] = *p++;
    }
    out[i] = '\0';
    return out;
}

static int json_count_array_items(const char *json, const char *key) {
    char search[256];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char *p = strstr(json, search);
    if (!p) return 0;
    p = strstr(p, "[");
    if (!p) return 0;
    int count = 0, depth = 1;
    p++;
    while (*p && depth > 0) {
        if (*p == '[') depth++;
        if (*p == ']') depth--;
        if (*p == ',' && depth == 1) count++;
        p++;
    }
    return count + 1;  /* items = commas + 1 */
}

/* ============================================================================
 * Byte-level encoding table
 * ============================================================================
 * Qwen3 uses GPT2-style byte-level BPE.
 * Bytes 0-255 are mapped to printable Unicode characters.
 */

static void init_byte_table(Tokenizer *tok) {
    /* GPT2 byte->char mapping (reversible) */
    static const char *b2c[] = {
        /* 0-31: control chars -> special unicode */
        "Ā", "ā", "Ă", "ă", "Ą", "ą", "Ć", "ć", "Ĉ", "ĉ", "Ċ", "ċ", "Č", "č", "Ď", "ď",
        "Đ", "đ", "Ē", "ē", "Ĕ", "ĕ", "Ė", "ė", "Ę", "ę", "Ě", "ě", "Ĝ", "ĝ", "Ğ", "ğ",
        /* 32-126: ASCII printable (same) */
        " ", "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "<", "=", ">", "?",
        "@", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
        "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "\\", "]", "^", "_",
        "`", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o",
        "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "{", "|", "}", "~",
        /* 127-160: control + latin1 -> unicode */
        "Ġ", "ġ", "Ģ", "ģ", "Ĥ", "ĥ", "Ħ", "ħ", "Ĩ", "ĩ", "Ī", "ī", "Ĭ", "ĭ", "Į", "į",
        "İ", "ı", "Ĳ", "ĳ", "Ĵ", "ĵ", "Ķ", "ķ", "ĸ", "Ĺ", "ĺ", "Ļ", "ļ", "Ľ", "ľ", "Ŀ",
        "ŀ", "Ł", "ł", "Ń", "ń", "Ņ", "ņ", "Ň", "ň", "ŉ", "Ŋ", "ŋ", "Ō", "ō", "Ŏ", "ŏ",
        "Ő", "ő", "Œ", "œ", "Ŕ", "ŕ", "Ŗ", "ŗ", "Ř", "ř", "Ś", "ś", "Ŝ", "ŝ", "Ş", "ş",
        /* 192-255: more latin1 -> unicode */
        "Š", "š", "Ţ", "ţ", "Ť", "ť", "Ŧ", "ŧ", "Ũ", "ũ", "Ū", "ū", "Ŭ", "ŭ", "Ů", "ů",
        "Ű", "ű", "Ų", "ų", "Ŵ", "ŵ", "Ŷ", "ŷ", "Ÿ", "Ź", "ź", "Ż", "ż", "Ž", "ž", "ſ",
        "ƀ", "Ɓ", "Ƃ", "ƃ", "Ƅ", "ƅ", "Ɔ", "Ƈ", "ƈ", "Ɖ", "Ɗ", "Ƌ", "ƌ", "ƍ", "Ǝ", "Ə",
        /* 240-255: fill missing latin1 -> unicode */
        "À", "Á", "Â", "Ã", "Ä", "Å", "Æ", "Ç", "È", "É", "Ê", "Ë", "Ì", "Í", "Î", "Ï",
    };
    int b2c_len = sizeof(b2c) / sizeof(b2c[0]);
    for (int i = 0; i < 256; i++) {
        if (i < b2c_len) {
            strncpy(tok->byte_to_char[i], b2c[i], 4);
            tok->byte_to_char_len[i] = strlen(b2c[i]);
        } else {
            tok->byte_to_char[i][0] = (char)i;  /* fallback: raw byte */
            tok->byte_to_char[i][1] = 0;
            tok->byte_to_char_len[i] = 1;
        }
    }
}

/* ============================================================================
 * Load from tokenizer.json
 * ============================================================================ */

int tokenizer_load(Tokenizer *tok, const char *json_path) {
    memset(tok, 0, sizeof(*tok));
    init_byte_table(tok);

    /* Hardcode Qwen3 special tokens (tokenizer.json is too large for naive parse) */
    tok->vocab_size = 151936;
    tok->bos_token_id = 151643;
    tok->eos_token_id = 151645;
    tok->pad_token_id = 151643;
    tok->unk_token_id = -1;
    tok->num_merges = 0;

    /* Allocate minimal vocab (special tokens only for now) */
    tok->vocab = (VocabEntry *)calloc(tok->vocab_size, sizeof(VocabEntry));
    tok->id_to_token = (char **)calloc(tok->vocab_size, sizeof(char *));
    if (!tok->vocab || !tok->id_to_token) return -1;

    /* Add special tokens */
    strncpy(tok->vocab[tok->bos_token_id].token, "<|endoftext|>", MAX_TOKEN_LEN);
    tok->vocab[tok->bos_token_id].id = tok->bos_token_id;
    tok->id_to_token[tok->bos_token_id] = tok->vocab[tok->bos_token_id].token;

    strncpy(tok->vocab[tok->eos_token_id].token, "<|im_end|>", MAX_TOKEN_LEN);
    tok->vocab[tok->eos_token_id].id = tok->eos_token_id;
    tok->id_to_token[tok->eos_token_id] = tok->vocab[tok->eos_token_id].token;

    /* TODO: For full vocab/merges, pre-process tokenizer.json to binary format */

    return 0;
}

void tokenizer_free(Tokenizer *tok) {
    free(tok->vocab);
    if (tok->id_to_token) {
        /* Strings are owned by vocab entries, just free array */
        free(tok->id_to_token);
    }
    free(tok->merges);
    memset(tok, 0, sizeof(*tok));
}

/* ============================================================================
 * Encode (text -> tokens)
 * ============================================================================ */

static int bpe_encode_word(Tokenizer *tok, const char *word, int *out, int max_out) {
    /* Simplified: just lookup word in vocab if exists, else byte-level */
    /* Full BPE would apply merges iteratively. For MVP, we do byte fallback. */

    /* Try direct vocab lookup */
    for (int i = 0; i < tok->vocab_size; i++) {
        if (tok->vocab[i].token[0] && strcmp(tok->vocab[i].token, word) == 0) {
            out[0] = i;
            return 1;
        }
    }

    /* Byte-level fallback */
    int n = 0;
    for (int i = 0; i < (int)strlen(word) && n < max_out; i++) {
        unsigned char b = (unsigned char)word[i];
        /* Map byte to char, then lookup */
        char mapped[8];
        int len = tok->byte_to_char_len[b];
        memcpy(mapped, tok->byte_to_char[b], len);
        mapped[len] = '\0';

        for (int j = 0; j < tok->vocab_size && n < max_out; j++) {
            if (tok->vocab[j].token[0] && strcmp(tok->vocab[j].token, mapped) == 0) {
                out[n++] = j;
                break;
            }
        }
    }
    return n;
}

int tokenizer_encode(Tokenizer *tok,
                     const char *text,
                     int        *tokens,
                     int         max_tokens) {
    if (!tok || !text || !tokens || max_tokens <= 0) return -1;

    int n = 0;
    int len = strlen(text);

    /* Simple pre-tokenization: split on whitespace */
    int i = 0;
    while (i < len && n < max_tokens) {
        /* Skip whitespace */
        while (i < len && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) i++;
        if (i >= len) break;

        /* Find word end */
        int j = i;
        while (j < len && text[j] != ' ' && text[j] != '\t' && text[j] != '\n') j++;

        /* Extract word */
        char word[MAX_TOKEN_LEN];
        int wl = j - i;
        if (wl >= MAX_TOKEN_LEN) wl = MAX_TOKEN_LEN - 1;
        memcpy(word, text + i, wl);
        word[wl] = '\0';

        /* Encode word */
        n += bpe_encode_word(tok, word, tokens + n, max_tokens - n);
        i = j;
    }

    return n;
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
    for (int t = 0; t < num_tokens && pos < max_bytes - 1; t++) {
        int id = tokens[t];
        if (id < 0 || id >= tok->vocab_size) continue;

        const char *s = tok->id_to_token[id];
        if (!s) continue;

        int len = strlen(s);
        if (pos + len >= max_bytes) len = max_bytes - pos - 1;
        memcpy(text + pos, s, len);
        pos += len;
    }
    text[pos] = '\0';
    return pos;
}

/* ============================================================================
 * Special tokens
 * ============================================================================ */

int tokenizer_is_special(Tokenizer *tok, int token_id) {
    return token_id == tok->bos_token_id ||
           token_id == tok->eos_token_id ||
           token_id == tok->pad_token_id;
}

const char* tokenizer_get_special(Tokenizer *tok, const char *name) {
    if (strcmp(name, "bos") == 0 || strcmp(name, "<|endoftext|>") == 0)
        return "<|endoftext|>";
    if (strcmp(name, "eos") == 0 || strcmp(name, "<|im_end|>") == 0)
        return "<|im_end|>";
    return NULL;
}
