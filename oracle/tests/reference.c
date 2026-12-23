// Independent unsigned C model and end-to-end C ABI benchmark.
#define _POSIX_C_SOURCE 200809L
#include "../blackout.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ROWS = 1024 };
typedef uint8_t row[16];
typedef uint32_t result[4];

static uint32_t scalar(const uint8_t *r, uint32_t x) {
    const unsigned shift[8] = {5, 11, 17, 7, 13, 3, 19, 23};
    for (int i = 0; i < 8; i++, r += 2) {
        switch (r[0]) {
        case 0: x += r[1]; break;
        case 1: x -= r[1]; break;
        case 2: x ^= r[1]; break;
        case 3: x *= r[1]; break;
        default: abort();
        }
        x = (x << shift[i]) | (x >> (32 - shift[i]));
    }
    return x;
}

static void verify(unsigned n, unsigned bits, row *spec, row *patch, result *out) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (unsigned i = 0; i < n; i++) {
        const uint8_t *a = spec[i], *b = patch[i];
        const uint32_t *got = out[i];
        result want = {0, UINT32_MAX, 0, 0};
        for (uint32_t x = 0; x < (1u << bits); x++) {
            uint32_t y = scalar(a, x), z = scalar(b, x);
            if (y == z) {
                ++want[0];
            } else if (want[1] == UINT32_MAX) {
                want[1] = x;
                want[2] = y;
                want[3] = z;
            }
        }
        if (memcmp(got, want, sizeof want)) {
            fprintf(stderr, "row %u bits %u got [%u,%u,%u,%u] want [%u,%u,%u,%u]\n",
                    i, bits, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
            exit(1);
        }
    }
}

static void edge_cases(void) {
    // The first seven rotations sum to 75, or 11 mod 32. Their XOR
    // constants add mask 0x52d07ad0. Bit 5 of the final operand is input
    // bit 26. ADD 32 and XOR 32 agree until that bit is set.
    row base = {2,10, 2,10, 2,10, 2,10, 2,10, 2,10, 2,10, 2,32};
    row other;
    memcpy(other, base, sizeof base);
    other[14] = 0;
    result wide;
    for (unsigned w = 24; w <= 27; ++w) {
        assert(!bo_check(1, w, base, other, wide));
        verify(1, w, &base, &other, &wide);
        assert(wide[0] == (1u << (w < 27 ? w : 26)));
        assert(wide[1] == (w == 27 ? (1u << 26) : UINT32_MAX));
        printf("boundary bits=%u matches=%u first=%u want=%u got=%u\n", w, wide[0], wide[1], wide[2], wide[3]);
    }

    row a[] = {
        {2,10, 2,11, 2,32, 2,10, 2,18, 2,20, 2,35, 2,99},
        {2,10, 2,12, 1,99, 0,59, 3,88, 0,33, 1,63, 3,91},
        {1,99, 3,97, 1,92, 3,81, 0,11, 3,77, 0,64, 1,10},
    };
    row b[3];
    result out[3];
    memcpy(b, a, sizeof a);
    // A bit-5 carry at step 2 occurs first at x = 2^21 after ROTL 5+11.
    b[0][4] = 0;
    // Different bytecode, identical function. Cancel one flipped bit.
    b[1][1] ^= 1;
    b[1][3] ^= 32;
    b[2][14] = 0;
    unsigned widths[] = {1, 8, 21, 22, 24};
    for (size_t i = 0; i < sizeof widths / sizeof *widths; ++i) {
        unsigned bits = widths[i];
        assert(!bo_check(3, bits, *a, *b, *out));
        verify(3, bits, a, b, out);
        assert(out[0][1] == (bits > 21 ? 1u << 21 : UINT32_MAX));
        assert(out[1][0] == 1u << bits && out[1][1] == UINT32_MAX);
        assert(out[2][0] == 0 && out[2][1] == 0);
        printf("verified bits=%u late=[%u,%u,%u,%u] equivalent=%u always_wrong=%u\n",
               bits, out[0][0], out[0][1], out[0][2], out[0][3], out[1][0], out[2][0]);
    }
}

static uint32_t draw(void) {
    static uint32_t s = 0x14a7f03b;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void read_rows(const char *path, row *rows) {
    FILE *in = fopen(path, "rb");
    if (!in || fread(rows, sizeof(row), ROWS, in) != ROWS || fgetc(in) != EOF || ferror(in)) {
        fprintf(stderr, "expected %d packed rows in %s\n", ROWS, path);
        exit(1);
    }
    fclose(in);
}

int main(int argc, char **argv) {
    row a[ROWS], b[ROWS];
    result out[ROWS];
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < 16; j += 2) {
            a[i][j] = draw() % 4;
            a[i][j + 1] = 10 + draw() % 90;
        }
        memcpy(b[i], a[i], 16);
        // 1/8 identical, otherwise 1..3 independently proposed slot edits.
        unsigned edits = i % 8 ? 1 + draw() % 3 : 0;
        for (unsigned j = 0; j < edits; ++j) {
            int k = 2 * (draw() % 8);
            if (draw() & 1) b[i][k] = (b[i][k] + 1 + draw() % 3) % 4;
            else b[i][k + 1] = 10 + (b[i][k + 1] - 10 + 1 + draw() % 89) % 90;
        }
    }
    if (argc == 3) {
        read_rows(argv[1], a);
        read_rows(argv[2], b);
    } else if (argc != 1) {
        fprintf(stderr, "usage: reference [SPEC.bin PATCH.bin]\n");
        return 2;
    }
    // Include JIT, instantiation, all inputs and output collection. Verify
    // outside the timed region. Also report repeat calls in the same process.
    unsigned widths[] = {16, 1, 12, 16, 20, 24};
    for (size_t i = 0; i < sizeof widths / sizeof *widths; ++i) {
        unsigned bits = widths[i];
        double start = seconds();
        int rc = bo_check(ROWS, bits, *a, *b, *out);
        double elapsed = seconds() - start;
        assert(rc == 0);
        unsigned passed = 0, partial = 0;
        for (int j = 0; j < ROWS; ++j) {
            passed += out[j][1] == UINT32_MAX;
            partial += out[j][0] > 0 && out[j][1] != UINT32_MAX;
        }
        verify(ROWS, bits, a, b, out);
        printf("verified rows=%d bits=%u call=%zu seconds=%.6f Minputs/s=%.3f passed=%u partial=%u\n",
               ROWS, bits, i, elapsed, (double)(1u << bits) * ROWS / elapsed / 1e6, passed, partial);
        fflush(stdout);
    }
    edge_cases();
    // The first three rotations sum to 33. At step 3, bit 4 comes
    // from bit 3 of x + (24 - i). The first set bit occurs at x = i.
    for (int i = 0; i < 4; ++i) {
        row v = {0,24-i, 2,11, 2,11, 2,16, 2,14, 2,18, 2,23, 2,32};
        memcpy(a[i], v, sizeof v);
        memcpy(b[i], v, sizeof v);
        b[i][6] = 0;
    }
    for (unsigned bits = 8; bits <= 24; bits += 16) {
        assert(!bo_check(4, bits, *a, *b, *out));
        verify(4, bits, a, b, out);
        for (unsigned i = 0; i < 4; ++i) assert(out[i][1] == i);
        printf("verified first failures 0,1,2,3 at bits=%u\n", bits);
    }
    return 0;
}
