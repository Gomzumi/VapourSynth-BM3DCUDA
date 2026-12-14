cmake_minimum_required(VERSION 3.20)

project(AviSynth-BM3DCUDA VERSION 2.6 LANGUAGES CXX)

set(AVISYNTH_INCLUDE_DIRECTORY "" CACHE PATH "Path to AviSynth+ headers (the directory containing avisynth.h)")
set(USE_NVRTC_STATIC ON CACHE BOOL "Whether to use NVRTC static library")
set(ENABLE_CPU ON CACHE BOOL "Enable CPU build")
set(ENABLE_CUDA ON CACHE BOOL "Enable CUDA and CUDA RTC build")
set(ENABLE_HIP OFF CACHE BOOL "Enable HIP build")
set(ENABLE_SYCL OFF CACHE BOOL "Enable SYCL build")

if (NOT AVISYNTH_INCLUDE_DIRECTORY)
    find_path(AVISYNTH_INCLUDE_DIRECTORY avisynth.h
        PATH_SUFFIXES avisynth
        PATHS /usr/local/include /usr/include)
endif()
if (NOT AVISYNTH_INCLUDE_DIRECTORY)
    message(FATAL_ERROR "AviSynth+ headers not found, set AVISYNTH_INCLUDE_DIRECTORY")
endif()
message(STATUS "AviSynth+ headers: ${AVISYNTH_INCLUDE_DIRECTORY}")

include(GNUInstallDirs)

if (ENABLE_CUDA)
    add_subdirectory(source)
    add_subdirectory(rtc_source)
endif()

if (ENABLE_CPU)
    add_subdirectory(cpu_source)
endif()

if (ENABLE_HIP)
    add_subdirectory(hip_source)
endif()

if (ENABLE_SYCL)
    add_subdirectory(sycl_source)
endif()
