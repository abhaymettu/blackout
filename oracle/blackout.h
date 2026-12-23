#ifndef BLACKOUT_H
#define BLACKOUT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Returns 0 on success, 1 for invalid input, 2 for a Wasmtime error,
 * 3 for an internal panic. On error the output buffer is unchanged.
 * spec and patch each hold n rows of 8 interleaved (op, k) byte pairs.
 * op=0,1,2,3 for add,sub,xor,mul and k=10..99. bits=1..27.
 * results is a separate, aligned n x 4 array, each row holds
 * [matches, least_failing_x, expected, actual] or [1u<<bits, UINT32_MAX, 0, 0].
 * n=0 permits NULL buffers. */
int bo_check(uint32_t n, uint32_t bits, const uint8_t *spec,
             const uint8_t *patch, uint32_t *results);

/* Extract one 16-byte row from a canonical mix module. */
int bo_validate(const uint8_t *wasm, size_t len, uint8_t *row_out);

#ifdef __cplusplus
}
#endif
#endif
