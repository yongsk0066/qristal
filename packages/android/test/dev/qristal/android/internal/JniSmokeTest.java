package dev.qristal.android.internal;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/**
 * End-to-end JVM smoke test for `libqristal_jni` (`qristal_jni.c` + `libqristal_ffi.a`).
 *
 * Verifies:
 * 1. `nativeCreate` / `nativeEncode` (`QRE1` binary wire header + module matrix).
 * 2. Zero-copy `nativeDecodeDirectPlane` on a DirectByteBuffer simulating a cropped CameraX
 *    `YUV_420_888` Y-plane with `pixelStride = 2`, padded `rowStride`, and non-zero `planeOffsetBytes`.
 * 3. `QRS1` wire overflow recovery via `nativeCopyLastWire`.
 * 4. `nativeDecodeByteArray` and `nativeRequestAbort` / `nativeDestroy` safety.
 */
public final class JniSmokeTest {
    private static String readWireString(ByteBuffer buf) {
        int len = buf.getInt();
        byte[] bytes = new byte[len];
        buf.get(bytes);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    public static void main(String[] args) {
        String libPath = System.getProperty("qristal.jni.lib");
        if (libPath != null && !libPath.isEmpty()) {
            System.load(libPath);
        } else {
            System.loadLibrary("qristal_jni");
        }

        long handle = QristalNative.nativeCreate();
        if (handle == 0L) {
            throw new AssertionError("nativeCreate returned 0");
        }
        try {
            String expected = "QRISTAL-ANDROID-JNI-ZERO-COPY-V04-2026";
            byte[] payloadBytes = expected.getBytes(StandardCharsets.UTF_8);

            // 1. Encode via QRE1 wire
            ByteBuffer encWire = ByteBuffer.allocateDirect(8192).order(ByteOrder.LITTLE_ENDIAN);
            int encLen = QristalNative.nativeEncode(
                handle,
                payloadBytes,
                false,
                2, // EcLevel.Q
                0,
                -1,
                false,
                encWire
            );
            if (encLen < 16) {
                throw new AssertionError("nativeEncode failed: len=" + encLen);
            }
            encWire.position(0).limit(encLen);
            if (encWire.get() != 'Q' || encWire.get() != 'R' || encWire.get() != 'E' || encWire.get() != '1') {
                throw new AssertionError("Invalid QRE1 magic");
            }
            int version = encWire.get() & 0xFF;
            int ecCode = encWire.get() & 0xFF;
            int mask = encWire.get() & 0xFF;
            encWire.get(); // pad
            int qrSize = encWire.getInt();
            int modLen = encWire.getInt();
            if (modLen != qrSize * qrSize) {
                throw new AssertionError("Module count mismatch: " + modLen + " != " + (qrSize * qrSize));
            }
            byte[] modules = new byte[modLen];
            encWire.get(modules);
            int penalty = encWire.getInt();

            // 2. Render into a strided DirectByteBuffer with crop offset + pixelStride=2 + padded rowStride
            int pitch = 5;
            int qz = 4;
            int side = (qrSize + qz * 2) * pitch;
            int pixelStride = 2;
            int rowStride = side * pixelStride + 41;
            int cropOffset = 3 * rowStride + 7 * pixelStride;
            int totalPlaneBytes = cropOffset + rowStride * side;
            ByteBuffer directPlane = ByteBuffer.allocateDirect(totalPlaneBytes);
            for (int i = 0; i < totalPlaneBytes; i++) {
                directPlane.put(i, (byte) 0xA5);
            }
            for (int y = 0; y < side; y++) {
                for (int x = 0; x < side; x++) {
                    int mr = y / pitch;
                    int mc = x / pitch;
                    boolean dark = mr >= qz && mr < qz + qrSize && mc >= qz && mc < qz + qrSize
                        && modules[(mr - qz) * qrSize + (mc - qz)] != 0;
                    directPlane.put(cropOffset + y * rowStride + x * pixelStride, (byte) (dark ? 14 : 244));
                }
            }

            // 3. Intentionally pass an undersized wire buffer first to test nativeCopyLastWire overflow path!
            ByteBuffer tinyWire = ByteBuffer.allocateDirect(32);
            int neededLen = QristalNative.nativeDecodeDirectPlane(
                handle,
                directPlane,
                cropOffset,
                side,
                side,
                rowStride,
                pixelStride,
                0, // GRAY8
                100,
                1,
                true, // withTrace=true exercises full trace serialization too!
                tinyWire
            );
            if (neededLen <= 64) {
                throw new AssertionError("Expected QRS1 wire > 64 bytes, got " + neededLen);
            }
            ByteBuffer fullWire = ByteBuffer.allocateDirect(neededLen).order(ByteOrder.LITTLE_ENDIAN);
            int copied = QristalNative.nativeCopyLastWire(handle, fullWire);
            if (copied != neededLen) {
                throw new AssertionError("nativeCopyLastWire mismatch: " + copied + " != " + neededLen);
            }

            fullWire.position(0).limit(neededLen);
            if (fullWire.get() != 'Q' || fullWire.get() != 'R' || fullWire.get() != 'S' || fullWire.get() != '1') {
                throw new AssertionError("Invalid QRS1 magic");
            }
            int symCount = fullWire.getInt();
            int hypEvals = fullWire.getInt();
            for (int k = 0; k < 7; k++) {
                fullWire.getDouble(); // timings
            }
            int hasTrace = fullWire.get() & 0xFF;
            fullWire.get();
            fullWire.get();
            fullWire.get();

            if (symCount != 1 || hasTrace != 1) {
                throw new AssertionError("Expected symCount=1 hasTrace=1, got " + symCount + "/" + hasTrace);
            }

            int decVer = fullWire.get() & 0xFF;
            int decEc = fullWire.get() & 0xFF;
            int decMask = fullWire.get() & 0xFF;
            int fmtErrs = fullWire.get() & 0xFF;
            int rsErrs = fullWire.getInt();
            fullWire.get(); // fnc1
            fullWire.get(); fullWire.get(); fullWire.get(); fullWire.get(); // SA
            for (int c = 0; c < 4; c++) {
                fullWire.getDouble();
                fullWire.getDouble();
            }
            String channel = readWireString(fullWire);
            String decodedText = readWireString(fullWire);
            if (!expected.equals(decodedText)) {
                throw new AssertionError("Decoded text mismatch: got '" + decodedText + "' expected '" + expected + "'");
            }
            if (decVer != version || decEc != ecCode || decMask != mask) {
                throw new AssertionError("Metadata mismatch: V" + decVer + " EC" + decEc + " M" + decMask);
            }

            // 4. Verify heap byte[] decode + requestAbort safety
            byte[] compactGray = new byte[side * side];
            for (int y = 0; y < side; y++) {
                for (int x = 0; x < side; x++) {
                    compactGray[y * side + x] = directPlane.get(cropOffset + y * rowStride + x * pixelStride);
                }
            }
            ByteBuffer heapWire = ByteBuffer.allocateDirect(65536).order(ByteOrder.LITTLE_ENDIAN);
            int heapLen = QristalNative.nativeDecodeByteArray(
                handle,
                compactGray,
                side,
                side,
                side,
                1,
                0,
                100,
                1,
                false,
                heapWire
            );
            if (heapLen <= 64) {
                throw new AssertionError("nativeDecodeByteArray failed: len=" + heapLen);
            }
            QristalNative.nativeRequestAbort(handle);

            System.out.println(
                "PASS JniSmokeTest: V" + version + " EC=" + ecCode + " mask=" + mask
                    + " penalty=" + penalty + " hyp=" + hypEvals + " fmtErrs=" + fmtErrs
                    + " rsErrs=" + rsErrs + " channel=" + channel + " wireBytes=" + neededLen
                    + " text=\"" + decodedText + "\""
            );
        } finally {
            QristalNative.nativeDestroy(handle);
        }
    }
}
