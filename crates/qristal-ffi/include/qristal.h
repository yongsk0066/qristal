#ifndef QRISTAL_H
#define QRISTAL_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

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
/* 0 = build default, 2 = analytic, 3 = learned, 4 = adaptive.
 * The latter two require the learned-lattice feature. Unsupported -> NULL. */
QristalEngine* qristal_engine_create_with_policy(uint8_t policy);
void qristal_engine_destroy(QristalEngine* engine);
void qristal_engine_request_abort(QristalEngine* engine);
/* Sticky cancellation. Join all outstanding callers before destroying the handle. */
void qristal_engine_shutdown(QristalEngine* engine);
/* Optional admission boundary for hosts serializing decode and cancellation. */
void qristal_engine_prepare_decode(QristalEngine* engine);
/* A contained Rust panic retires the handle. Destroy it and create a new engine. */
bool qristal_engine_failed(const QristalEngine* engine);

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

/* Zero-copy strided planar decode writing canonical QRS1 binary wire bytes.
 * Supports arbitrary row_stride and pixel_stride >= 1 (e.g. Android CameraX YUV_420_888 Y-plane).
 * If out_wire_buf is non-NULL and out_wire_cap >= needed bytes, writes directly into out_wire_buf;
 * otherwise retains bytes inside engine's wire scratch buffer (inspect via qristal_engine_wire_ptr). */
size_t qristal_decode_planar_wire(
    QristalEngine* engine,
    const uint8_t* plane_ptr,
    size_t width,
    size_t height,
    size_t row_stride,
    size_t pixel_stride,
    QristalPixelFormat format,
    uint32_t deadline_ms,
    uint32_t max_symbols,
    uint8_t with_trace, /* 0 off, 1 full, 2 geometry, 3 samples, 4 samples + QRT2, 5 full + QRT2. Modes 2 and 3 omit misses. */
    uint8_t* out_wire_buf,
    size_t out_wire_cap
);

/* Encodes UTF-8 or raw bytes into canonical QRE1 binary wire bytes. */
size_t qristal_encode_wire(
    QristalEngine* engine,
    const uint8_t* input_ptr,
    size_t input_len,
    uint8_t is_raw_bytes,
    QristalEcLevel ec_level,
    uint8_t version_or_zero,
    int8_t mask_or_neg1,
    uint8_t emit_utf8_eci,
    uint8_t* out_wire_buf,
    size_t out_wire_cap
);

const uint8_t* qristal_engine_wire_ptr(const QristalEngine* engine);
size_t qristal_engine_wire_len(const QristalEngine* engine);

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
