#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qristal.h"

int main(void) {
    const char* payload = "https://github.com/yongsk0066/qristal?abi=c99";

    QristalEncodeResult* enc = qristal_encode_utf8(payload, QRISTAL_EC_Q, 0, -1);
    if (enc == NULL || enc->modules == NULL || enc->size < 21) {
        fprintf(stderr, "qristal_encode_utf8 failed\n");
        return 1;
    }

    const size_t pitch = 6;
    const size_t quiet = 4;
    const size_t side = (enc->size + quiet * 2) * pitch;
    uint8_t* gray = (uint8_t*)malloc(side * side);
    if (gray == NULL) {
        qristal_encode_result_free(enc);
        return 1;
    }
    memset(gray, 245, side * side);

    for (size_t r = 0; r < enc->size; ++r) {
        for (size_t c = 0; c < enc->size; ++c) {
            if (enc->modules[r * enc->size + c] != 0) {
                const size_t y0 = (r + quiet) * pitch;
                const size_t x0 = (c + quiet) * pitch;
                for (size_t dy = 0; dy < pitch; ++dy) {
                    for (size_t dx = 0; dx < pitch; ++dx) {
                        gray[(y0 + dy) * side + (x0 + dx)] = 16;
                    }
                }
            }
        }
    }

    QristalEngine* eng = qristal_engine_create();
    if (eng == NULL) {
        free(gray);
        qristal_encode_result_free(enc);
        return 1;
    }

    /* Verify cooperative abort handle is callable and resets cleanly at start of next decode */
    qristal_engine_request_abort(eng);

    QristalDecodeResult* dec = qristal_decode_image(
        eng,
        gray,
        side,
        side,
        side,
        QRISTAL_PIXEL_GRAY8,
        16,
        1
    );

    int status = 0;
    if (dec == NULL || dec->symbol_count != 1 || strcmp(dec->symbols[0].text_utf8, payload) != 0) {
        fprintf(stderr, "qristal_decode_image C99 round-trip mismatch\n");
        status = 1;
    } else {
        printf(
            "C99 FFI round-trip OK: V%u (%zu B) in %llu us\n",
            (unsigned)dec->symbols[0].version,
            dec->symbols[0].raw_bytes_len,
            (unsigned long long)dec->total_us
        );
    }

    qristal_decode_result_free(dec);
    qristal_engine_destroy(eng);
    free(gray);
    qristal_encode_result_free(enc);
    return status;
}
