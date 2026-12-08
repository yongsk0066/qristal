# Qristal Android SDK uses the zero-reflection QRS1/QRE1 binary wire format across JNI.
# Only the single internal JNI entrypoint class must be preserved from R8/ProGuard renaming.
-keep class dev.qristal.android.internal.QristalNative {
    native <methods>;
}
