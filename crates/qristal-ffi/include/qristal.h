#ifndef QRISTAL_H
#define QRISTAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QristalEngine QristalEngine;

typedef enum QristalPixelFormat {
    QRISTAL_PIXEL_GRAY8 = 0,
    QRISTAL_PIXEL_RGBA8 = 1,
    QRISTAL_PIXEL_BGRA8 = 2,
} QristalPixelFormat;

typedef enum QristalEcLevel {
    QRISTAL_EC_L = 0,
    QRISTAL_EC_M = 1,
    QRISTAL_EC_Q = 2,
    QRISTAL_EC_H = 3,
} QristalEcLevel;

typedef struct QristalPoint2f {
    double x;
    double y;
} QristalPoint2f;

typedef struct QristalSymbol {
    const char* text_utf8;
    const uint8_t* raw_bytes;
    size_t raw_bytes_len;
    uint8_t version;
    uint8_t ec_level;
    uint8_t mask;
    uint8_t format_errors;
    uint32_t rs_errors_corrected;
    QristalPoint2f corners[4];
    const char* channel;
} QristalSymbol;

typedef struct QristalDecodeResult {
    const QristalSymbol* symbols;
    size_t symbol_count;
    uint64_t total_us;
    size_t hypothesis_evaluations;
} QristalDecodeResult;

typedef struct QristalEncodeResult {
    const uint8_t* modules;
    size_t size;
    uint8_t version;
    uint8_t ec_level;
    uint8_t mask;
} QristalEncodeResult;

QristalEngine* qristal_engine_create(void);
void qristal_engine_destroy(QristalEngine* engine);
void qristal_engine_request_abort(QristalEngine* engine);

QristalDecodeResult* qristal_decode_image(
    QristalEngine* engine,
    const uint8_t* pixels,
    size_t width,
    size_t height,
    size_t row_stride,
    QristalPixelFormat format,
    uint32_t deadline_ms,
    uint32_t max_symbols
);

void qristal_decode_result_free(QristalDecodeResult* result);

QristalEncodeResult* qristal_encode_utf8(
    const char* text_utf8,
    QristalEcLevel ec_level,
    uint8_t version_or_zero,
    int8_t mask_or_neg1
);

void qristal_encode_result_free(QristalEncodeResult* result);

#ifdef __cplusplus
}
#endif

#endif /* QRISTAL_H */
