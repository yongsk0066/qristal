/*
 * Zero-Copy C99 JNI Bridge for dev.qristal:qristal-android (`libqristal_jni.so`).
 *
 * - Zero Rust third-party crate dependencies (links directly to `libqristal_ffi.a`).
 * - Zero pixel copies on CameraX `YUV_420_888` DirectByteBuffer Y-plane (`GetDirectBufferAddress`).
 * - Zero pixel copies on Android `Bitmap` (`AndroidBitmap_lockPixels`, `#ifdef __ANDROID__`).
 * - Zero JNI reflection: writes canonical `QRS1`/`QRE1` little-endian binary wire bytes directly
 *   into a reusable DirectByteBuffer (or returns `jbyteArray` fallback).
 */

#include <jni.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __ANDROID__
#include <android/bitmap.h>
#endif

#include "qristal.h"

static QristalEngine* handle_to_engine(jlong handle) {
    return (QristalEngine*)(uintptr_t)handle;
}

/* Calculate in 64 bits even on armeabi-v7a before narrowing to size_t. */
static int plane_layout(jint width, jint height, jint row_stride, jint pixel_stride,
                        jint format, uint64_t capacity, size_t* row, size_t* pixel) {
    if (width <= 0 || height <= 0 || row_stride < 0 || pixel_stride < 0 || format < 0 || format > 2) return 0;
    uint64_t bpp = format == 0 ? 1u : 4u;
    uint64_t step = format == 0 && pixel_stride > 0 ? (uint64_t)pixel_stride : bpp;
    uint64_t span = (uint64_t)(width - 1) * step + bpp;
    uint64_t stride = row_stride ? (uint64_t)row_stride : span;
    if (stride < span || span > capacity || capacity > SIZE_MAX ||
        (uint64_t)(height - 1) > (capacity - span) / stride) return 0;
    *row = (size_t)stride;
    *pixel = (size_t)step;
    return 1;
}

JNIEXPORT jlong JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeCreate(JNIEnv* env, jclass clazz) {
    (void)env;
    (void)clazz;
    return (jlong)(uintptr_t)qristal_engine_create();
}

JNIEXPORT jlong JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeCreateWithPolicy(JNIEnv* env, jclass clazz, jint policy) {
    (void)env;
    (void)clazz;
    if (policy < 0 || policy > UINT8_MAX) return 0;
    return (jlong)(uintptr_t)qristal_engine_create_with_policy((uint8_t)policy);
}

JNIEXPORT void JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeDestroy(
    JNIEnv* env,
    jclass clazz,
    jlong handle
) {
    (void)env;
    (void)clazz;
    qristal_engine_destroy(handle_to_engine(handle));
}

JNIEXPORT void JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeRequestAbort(
    JNIEnv* env,
    jclass clazz,
    jlong handle
) {
    (void)env;
    (void)clazz;
    qristal_engine_request_abort(handle_to_engine(handle));
}

JNIEXPORT void JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeShutdown(JNIEnv* env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    qristal_engine_shutdown(handle_to_engine(handle));
}

JNIEXPORT void JNICALL
Java_dev_qristal_android_internal_QristalNative_nativePrepareDecode(JNIEnv* env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    qristal_engine_prepare_decode(handle_to_engine(handle));
}

JNIEXPORT jint JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeDecodeDirectPlane(
    JNIEnv* env,
    jclass clazz,
    jlong handle,
    jobject plane_buf,
    jint plane_offset_bytes,
    jint width,
    jint height,
    jint row_stride,
    jint pixel_stride,
    jint format,
    jint deadline_ms,
    jint max_symbols,
    jint trace_mode,
    jobject out_wire_buf
) {
    (void)clazz;
    QristalEngine* eng = handle_to_engine(handle);
    if (!eng || !plane_buf || width <= 0 || height <= 0 || plane_offset_bytes < 0) {
        return 0;
    }

    const uint8_t* base_ptr = (const uint8_t*)(*env)->GetDirectBufferAddress(env, plane_buf);
    jlong base_cap = (*env)->GetDirectBufferCapacity(env, plane_buf);
    if (!base_ptr || base_cap <= (jlong)plane_offset_bytes) {
        return 0;
    }

    size_t r_stride, p_stride;
    if (!plane_layout(width, height, row_stride, pixel_stride, format,
                      (uint64_t)(base_cap - plane_offset_bytes), &r_stride, &p_stride)) return 0;

    uint8_t* out_ptr = NULL;
    size_t out_cap = 0;
    if (out_wire_buf != NULL) {
        out_ptr = (uint8_t*)(*env)->GetDirectBufferAddress(env, out_wire_buf);
        jlong cap = (*env)->GetDirectBufferCapacity(env, out_wire_buf);
        if (out_ptr && cap > 0) {
            out_cap = (size_t)cap;
        }
    }

    size_t written = qristal_decode_planar_wire(
        eng,
        base_ptr + (size_t)plane_offset_bytes,
        (size_t)width,
        (size_t)height,
        r_stride,
        p_stride,
        (QristalPixelFormat)format,
        (uint32_t)(deadline_ms > 0 ? deadline_ms : 0),
        (uint32_t)(max_symbols > 0 ? max_symbols : 1),
        (uint8_t)trace_mode,
        out_ptr,
        out_cap
    );
    return written == 0 && qristal_engine_failed(eng) ? -2 : (jint)written;
}

JNIEXPORT jint JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeDecodeByteArray(
    JNIEnv* env,
    jclass clazz,
    jlong handle,
    jbyteArray pixels_arr,
    jint width,
    jint height,
    jint row_stride,
    jint pixel_stride,
    jint format,
    jint deadline_ms,
    jint max_symbols,
    jint trace_mode,
    jobject out_wire_buf
) {
    (void)clazz;
    QristalEngine* eng = handle_to_engine(handle);
    if (!eng || !pixels_arr || width <= 0 || height <= 0) {
        return 0;
    }

    jsize arr_len = (*env)->GetArrayLength(env, pixels_arr);
    size_t r_stride, p_stride;
    if (!plane_layout(width, height, row_stride, pixel_stride, format, (uint64_t)arr_len,
                      &r_stride, &p_stride)) return 0;
    jbyte* elems = (*env)->GetByteArrayElements(env, pixels_arr, NULL);
    if (!elems) return 0;

    uint8_t* out_ptr = NULL;
    size_t out_cap = 0;
    if (out_wire_buf != NULL) {
        out_ptr = (uint8_t*)(*env)->GetDirectBufferAddress(env, out_wire_buf);
        jlong cap = (*env)->GetDirectBufferCapacity(env, out_wire_buf);
        if (out_ptr && cap > 0) {
            out_cap = (size_t)cap;
        }
    }

    size_t written = qristal_decode_planar_wire(
            eng,
            (const uint8_t*)elems,
            (size_t)width,
            (size_t)height,
            r_stride,
            p_stride,
            (QristalPixelFormat)format,
            (uint32_t)(deadline_ms > 0 ? deadline_ms : 0),
            (uint32_t)(max_symbols > 0 ? max_symbols : 1),
            (uint8_t)trace_mode,
            out_ptr,
            out_cap
        );

    (*env)->ReleaseByteArrayElements(env, pixels_arr, elems, JNI_ABORT);
    return written == 0 && qristal_engine_failed(eng) ? -2 : (jint)written;
}

#ifdef __ANDROID__
JNIEXPORT jint JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeDecodeBitmap(
    JNIEnv* env,
    jclass clazz,
    jlong handle,
    jobject bitmap,
    jint deadline_ms,
    jint max_symbols,
    jint trace_mode,
    jobject out_wire_buf
) {
    (void)clazz;
    QristalEngine* eng = handle_to_engine(handle);
    if (!eng || !bitmap) {
        return 0;
    }

    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return 0;
    }
    QristalPixelFormat fmt;
    if (info.format == ANDROID_BITMAP_FORMAT_RGBA_8888) {
        fmt = QRISTAL_PIXEL_RGBA8;
    } else if (info.format == ANDROID_BITMAP_FORMAT_A_8) {
        fmt = QRISTAL_PIXEL_GRAY8;
    } else {
        return -1; /* Caller should convert RGB_565/HARDWARE bitmap to ARGB_8888 */
    }

    void* pixels = NULL;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) {
        return 0;
    }

    uint8_t* out_ptr = NULL;
    size_t out_cap = 0;
    if (out_wire_buf != NULL) {
        out_ptr = (uint8_t*)(*env)->GetDirectBufferAddress(env, out_wire_buf);
        jlong cap = (*env)->GetDirectBufferCapacity(env, out_wire_buf);
        if (out_ptr && cap > 0) {
            out_cap = (size_t)cap;
        }
    }

    size_t written = qristal_decode_planar_wire(
        eng,
        (const uint8_t*)pixels,
        (size_t)info.width,
        (size_t)info.height,
        (size_t)info.stride,
        (fmt == QRISTAL_PIXEL_GRAY8) ? 1u : 4u,
        fmt,
        (uint32_t)(deadline_ms > 0 ? deadline_ms : 0),
        (uint32_t)(max_symbols > 0 ? max_symbols : 1),
        (uint8_t)trace_mode,
        out_ptr,
        out_cap
    );

    AndroidBitmap_unlockPixels(env, bitmap);
    return written == 0 && qristal_engine_failed(eng) ? -2 : (jint)written;
}
#endif

JNIEXPORT jint JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeEncode(
    JNIEnv* env,
    jclass clazz,
    jlong handle,
    jbyteArray payload_arr,
    jboolean is_raw_bytes,
    jint ec_level,
    jint version_or_zero,
    jint mask_or_neg1,
    jboolean emit_utf8_eci,
    jobject out_wire_buf
) {
    (void)clazz;
    QristalEngine* eng = handle_to_engine(handle);
    if (!eng || !payload_arr) {
        return 0;
    }

    jsize len = (*env)->GetArrayLength(env, payload_arr);
    jbyte* elems = len > 0 ? (*env)->GetByteArrayElements(env, payload_arr, NULL) : NULL;

    uint8_t* out_ptr = NULL;
    size_t out_cap = 0;
    if (out_wire_buf != NULL) {
        out_ptr = (uint8_t*)(*env)->GetDirectBufferAddress(env, out_wire_buf);
        jlong cap = (*env)->GetDirectBufferCapacity(env, out_wire_buf);
        if (out_ptr && cap > 0) {
            out_cap = (size_t)cap;
        }
    }

    size_t written = qristal_encode_wire(
        eng,
        (const uint8_t*)elems,
        (size_t)(len > 0 ? len : 0),
        is_raw_bytes ? 1u : 0u,
        (QristalEcLevel)ec_level,
        (uint8_t)(version_or_zero >= 0 && version_or_zero <= 40 ? version_or_zero : 0),
        (int8_t)(mask_or_neg1 >= 0 && mask_or_neg1 <= 7 ? mask_or_neg1 : -1),
        emit_utf8_eci ? 1u : 0u,
        out_ptr,
        out_cap
    );

    if (elems) {
        (*env)->ReleaseByteArrayElements(env, payload_arr, elems, JNI_ABORT);
    }
    return written == 0 && qristal_engine_failed(eng) ? -2 : (jint)written;
}

JNIEXPORT jint JNICALL
Java_dev_qristal_android_internal_QristalNative_nativeCopyLastWire(
    JNIEnv* env,
    jclass clazz,
    jlong handle,
    jobject out_wire_buf
) {
    (void)clazz;
    QristalEngine* eng = handle_to_engine(handle);
    if (!eng || !out_wire_buf) {
        return 0;
    }
    const uint8_t* src = qristal_engine_wire_ptr(eng);
    size_t len = qristal_engine_wire_len(eng);
    uint8_t* dst = (uint8_t*)(*env)->GetDirectBufferAddress(env, out_wire_buf);
    jlong cap = (*env)->GetDirectBufferCapacity(env, out_wire_buf);
    if (!src || !dst || cap < (jlong)len) {
        return 0;
    }
    if (len > 0) {
        memcpy(dst, src, len);
    }
    return (jint)len;
}
