# Relocatable CMake package configuration for qristal C99 FFI (`find_package(qristal REQUIRED)`).
#
# Provides:
#   - `qristal::ffi`        (shared library: libqristal_ffi.{so,dylib} / qristal_ffi.dll)
#   - `qristal::ffi_static` (static library: libqristal_ffi.a / qristal_ffi.lib)

cmake_minimum_required(VERSION 3.16)

get_filename_component(_QRISTAL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(QRISTAL_INCLUDE_DIR "${_QRISTAL_PREFIX}/include")
set(QRISTAL_LIBRARY_DIR "${_QRISTAL_PREFIX}/lib")

if(NOT EXISTS "${QRISTAL_INCLUDE_DIR}/qristal.h")
  message(FATAL_ERROR "qristalConfig.cmake: header not found at ${QRISTAL_INCLUDE_DIR}/qristal.h")
endif()

find_package(Threads REQUIRED)

if(WIN32)
  set(_QRISTAL_SHARED_LIB "${_QRISTAL_PREFIX}/bin/qristal_ffi.dll")
  if(NOT EXISTS "${_QRISTAL_SHARED_LIB}")
    set(_QRISTAL_SHARED_LIB "${QRISTAL_LIBRARY_DIR}/qristal_ffi.dll")
  endif()
  set(_QRISTAL_IMPLIB "${QRISTAL_LIBRARY_DIR}/qristal_ffi.dll.lib")
  set(_QRISTAL_STATIC_LIB "${QRISTAL_LIBRARY_DIR}/qristal_ffi.lib")
  set(_QRISTAL_SYS_LIBS ws2_32 userenv bcrypt ntdll)
elseif(APPLE)
  set(_QRISTAL_SHARED_LIB "${QRISTAL_LIBRARY_DIR}/libqristal_ffi.dylib")
  set(_QRISTAL_STATIC_LIB "${QRISTAL_LIBRARY_DIR}/libqristal_ffi.a")
  set(_QRISTAL_SYS_LIBS Threads::Threads m)
else()
  set(_QRISTAL_SHARED_LIB "${QRISTAL_LIBRARY_DIR}/libqristal_ffi.so")
  set(_QRISTAL_STATIC_LIB "${QRISTAL_LIBRARY_DIR}/libqristal_ffi.a")
  set(_QRISTAL_SYS_LIBS Threads::Threads ${CMAKE_DL_LIBS} m)
endif()

if(EXISTS "${_QRISTAL_SHARED_LIB}" AND NOT TARGET qristal::ffi)
  add_library(qristal::ffi SHARED IMPORTED)
  set_target_properties(qristal::ffi PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${QRISTAL_INCLUDE_DIR}"
    IMPORTED_LOCATION "${_QRISTAL_SHARED_LIB}"
  )
  if(WIN32 AND EXISTS "${_QRISTAL_IMPLIB}")
    set_target_properties(qristal::ffi PROPERTIES IMPORTED_IMPLIB "${_QRISTAL_IMPLIB}")
  endif()
endif()

if(EXISTS "${_QRISTAL_STATIC_LIB}" AND NOT TARGET qristal::ffi_static)
  add_library(qristal::ffi_static STATIC IMPORTED)
  set_target_properties(qristal::ffi_static PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${QRISTAL_INCLUDE_DIR}"
    IMPORTED_LOCATION "${_QRISTAL_STATIC_LIB}"
    INTERFACE_LINK_LIBRARIES "${_QRISTAL_SYS_LIBS}"
  )
endif()

set(qristal_FOUND TRUE)
