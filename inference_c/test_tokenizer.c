/*
 * test_tokenizer.c -- Test the BPE tokenizer against Python's transformers.
 *
 * Build: gcc -Wall -O2 -I. -o test_tok test_tokenizer.c src/tokenizer.c -lm
 * Run:   ./test_tok /path/to/tokenizer.bin
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "src/tokenizer.h"

static void test_encode(Tokenizer *tok, const char *text, const int *expected, int expected_len) {
    int tokens[1024];
    int n = tokenizer_encode(tok, text, tokens, 1024);

    printf("  encode(\"%s\")\n", text);
    printf("    got:      [");
    for (int i = 0; i < n; i++) printf("%s%d", i ? ", " : "", tokens[i]);
    printf("] (%d tokens)\n", n);

    if (expected) {
        printf("    expected: [");
        for (int i = 0; i < expected_len; i++) printf("%s%d", i ? ", " : "", expected[i]);
        printf("] (%d tokens)\n", expected_len);

        int match = (n == expected_len);
        if (match) {
            for (int i = 0; i < n; i++) {
                if (tokens[i] != expected[i]) { match = 0; break; }
            }
        }
        printf("    %s\n", match ? "PASS" : "FAIL");
    }

    /* Decode back */
    char decoded[4096];
    tokenizer_decode(tok, tokens, n, decoded, sizeof(decoded));
    printf("    decoded:  \"%s\"\n", decoded);
    printf("    roundtrip: %s\n\n", strcmp(text, decoded) == 0 ? "PASS" : "FAIL");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s /path/to/tokenizer.bin\n", argv[0]);
        return 1;
    }

    setbuf(stdout, NULL);

    Tokenizer tok;
    printf("Loading tokenizer from %s...\n", argv[1]);
    if (tokenizer_load(&tok, argv[1]) != 0) {
        fprintf(stderr, "Failed to load tokenizer\n");
        return 1;
    }
    printf("Loaded: vocab=%d, merges=%d\n\n", tok.vocab_size, tok.num_merges);

    /* Test cases verified against tokenizer.bin (vocab=248044) */
    int exp1[] = {9419};
    test_encode(&tok, "Hello", exp1, 1);

    int exp2[] = {9419, 1814, 0};
    test_encode(&tok, "Hello world!", exp2, 3);

    int exp3[] = {3710, 369, 220, 17, 10, 17, 30};
    test_encode(&tok, "What is 2+2?", exp3, 7);

    int exp4[] = {40, 628, 914, 4267, 424};
    test_encode(&tok, "I can't believe it", exp4, 5);

    int exp5[] = {25863, 10259, 64, 215888};
    test_encode(&tok, "Merhaba d\xc3\xbcnya", exp5, 4);

    int exp6[] = {9419, 198, 9833};
    test_encode(&tok, "Hello\nWorld", exp6, 3);

    int exp7[] = {256, 12258, 262};
    test_encode(&tok, "   spaces   ", exp7, 3);

    int exp8[] = {16, 10, 17, 28, 18};
    test_encode(&tok, "1+2=3", exp8, 5);

    /* Chat template with special tokens (Qwen3.5-2B IDs) */
    /* Note: requires tokenizer.bin built with special tokens included */
    test_encode(&tok, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", NULL, 0);

    tokenizer_free(&tok);
    printf("Done.\n");
    return 0;
}
