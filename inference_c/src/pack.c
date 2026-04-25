/*
 * pack.c -- Qwen3.5-2B GwenBitNet C inference engine
 *
 * Ternary pack/unpack implementation.
 */

#include "pack.h"

/* Unpack one uint8 byte into 4 ternary int8 values.
 *
 * Mapping (matches Python convert_qwen3_bitnet_to_gguf.py):
 *   bits 0b00 → -1
 *   bits 0b01 →  0
 *   bits 0b10 → +1
 *   bits 0b11 → +2 (invalid, shouldn't appear)
 */
void unpack_ternary_byte(uint8_t byte, int8_t out[4]) {
    out[0] = ((byte >> 0) & 0x03) - 1;
    out[1] = ((byte >> 2) & 0x03) - 1;
    out[2] = ((byte >> 4) & 0x03) - 1;
    out[3] = ((byte >> 6) & 0x03) - 1;
}

/* Pack 4 ternary values {-1, 0, +1} into one uint8 byte.
 *
 * Inverse of unpack: add 1, then shift into position.
 *   -1 → 0b00
 *    0 → 0b01
 *   +1 → 0b10
 */
uint8_t pack_ternary_byte(const int8_t in[4]) {
    uint8_t b = 0;
    b |= ((uint8_t)(in[0] + 1) & 0x03) << 0;
    b |= ((uint8_t)(in[1] + 1) & 0x03) << 2;
    b |= ((uint8_t)(in[2] + 1) & 0x03) << 4;
    b |= ((uint8_t)(in[3] + 1) & 0x03) << 6;
    return b;
}

/* ============================================================================
 * Base-5 LUT
 * ============================================================================ */

int8_t BASE5_LUT[243][5];

void base5_init_lut(void) {
    for (int b = 0; b < 243; b++) {
        int r = b;
        for (int i = 0; i < 5; i++) {
            BASE5_LUT[b][i] = (int8_t)(r % 3) - 1;
            r /= 3;
        }
    }
}
