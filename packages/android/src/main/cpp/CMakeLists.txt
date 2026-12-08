cmake_minimum_required(VERSION 3.22.1)
project(qristal_jni LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(NOT DEFINED QRISTAL_REPO_ROOT)
    get_filename_component(QRISTAL_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)
endif()

# Map Android NDK ABI to Rust target triple
if(ANDROID_ABI STREQUAL "arm64-v8a")
    set(RUST_TARGET "aarch64-linux-android")
elseif(ANDROID_ABI STREQUAL "armeabi-v7a")
    set(RUST_TARGET "armv7-linux-androideabi")
elseif(ANDROID_ABI STREQUAL "x86_64")
    set(RUST_TARGET "x86_64-linux-android")
elseif(ANDROID_ABI STREQUAL "x86")
    set(RUST_TARGET "i686-linux-android")
else()
    message(FATAL_ERROR "Unsupported ANDROID_ABI: ${ANDROID_ABI}")
endif()

set(QRISTAL_FFI_LIB "${QRISTAL_REPO_ROOT}/target/${RUST_TARGET}/release/libqristal_ffi.a")
if(NOT EXISTS "${QRISTAL_FFI_LIB}")
    message(FATAL_ERROR
        "Missing Rust staticlib ${QRISTAL_FFI_LIB}. "
        "Run: cargo build --release --target ${RUST_TARGET} -p qristal-ffi")
endif()

add_library(qristal_ffi STATIC IMPORTED)
set_target_properties(qristal_ffi PROPERTIES IMPORTED_LOCATION "${QRISTAL_FFI_LIB}")

add_library(qristal_jni SHARED qristal_jni.c)
target_include_directories(qristal_jni PRIVATE "${QRISTAL_REPO_ROOT}/crates/qristal-ffi/include")
target_compile_options(qristal_jni PRIVATE -O3 -Wall -Wextra -Werror -fvisibility=hidden)

# Android 15+ (API 35) mandatory 16 KB ELF page-size segment alignment
target_link_options(qristal_jni PRIVATE -Wl,-z,max-page-size=16384 -Wl,--gc-sections)

find_library(JNIGRAPHICS_LIB jnigraphics)
find_library(LOG_LIB log)
target_link_libraries(qristal_jni PRIVATE qristal_ffi ${JNIGRAPHICS_LIB} ${LOG_LIB} m dl)
