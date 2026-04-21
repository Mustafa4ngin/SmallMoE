/*
 * pack.h — Qwen3.5-2B GwenBitNet C inference engine
 *
 * Ternary packing/unpacking utilities.
 * 4 ternary values {-1, 0, +1} per uint8 byte (2 bits each).
 */

#ifndef PACK_H
#define PACK_H

#include <stdint.h>

/* ============================================================================
 * Unpack one byte → 4 ternary values
 * ============================================================================
 * Byte layout: [v3 v2 v1 v0] (MSB to LSB pairs)
 *   bits 7-6 → v3, bits 5-4 → v2, bits 3-2 → v1, bits 1-0 → v0
 *
 * Mapping: 0→-1, 1→0, 2→+1
 */

void unpack_ternary_byte(uint8_t byte, int8_t out[4]);

/* Inline fast unpack (for hot loops) */
static inline void unpack_ternary_byte_inline(uint8_t byte, int8_t out[4]) {
    out[0] = ((byte >> 0) & 0x03) - 1;
    out[1] = ((byte >> 2) & 0x03) - 1;
    out[2] = ((byte >> 4) & 0x03) - 1;
    out[3] = ((byte >> 6) & 0x03) - 1;
}

/* ============================================================================
 * Pack 4 ternary values → one byte (for converter)
 * ============================================================================
 * Inverse of unpack: values in {-1, 0, +1} → packed uint8
 */

uint8_t pack_ternary_byte(const int8_t in[4]);

#endif /* PACK_H */
