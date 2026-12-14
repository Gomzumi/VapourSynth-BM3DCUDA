cmake_minimum_required(VERSION 3.20)

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    cmake_policy(SET CMP0091 NEW)
endif()

project(BM3DCUDA_RTC VERSION 2.6 LANGUAGES CXX)

if (CMAKE_SIZEOF_VOID_P EQUAL 4)
    message(WARNING "NVRTC is not available for 32-bit system")
else()
    find_package(CUDAToolkit REQUIRED)

    add_library(bm3dcuda_rtc SHARED source.cpp rtc_core.hpp kernel.hpp)
    target_include_directories(bm3dcuda_rtc PRIVATE 
        ${AVISYNTH_INCLUDE_DIRECTORY} 
        ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(bm3dcuda_rtc PROPERTIES 
        CXX_EXTENSIONS OFF
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON)

    target_link_libraries(bm3dcuda_rtc PRIVATE CUDA::cuda_driver)

    if (USE_NVRTC_STATIC AND (CUDAToolkit_VERSION_MAJOR GREATER_EQUAL "12" OR (
        CUDAToolkit_VERSION_MAJOR EQUAL "11" AND
        CUDAToolkit_VERSION_MINOR GREATER_EQUAL "5")))

        target_link_directories(bm3dcuda_rtc PRIVATE "${CUDAToolkit_LIBRARY_DIR}")
        target_link_libraries(bm3dcuda_rtc PRIVATE
            nvrtc_static nvrtc-builtins_static nvptxcompiler_static)

        if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            set_property(TARGET bm3dcuda_rtc PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
        endif()

        if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
            target_link_libraries(bm3dcuda_rtc PRIVATE Ws2_32 ntdll)
        endif()
    else()
        if (USE_NVRTC_STATIC)
            message(WARNING "NVRTC static library is not used")
        endif()
        target_link_libraries(bm3dcuda_rtc PRIVATE CUDA::nvrtc)
    endif()

    # Windows: same DLL name as the earlier AviSynth port, so it replaces it in place
    if (WIN32)
        set_target_properties(bm3dcuda_rtc PROPERTIES OUTPUT_NAME "BM3DCUDA_RTC_AVS" PREFIX "")
    endif()

    install(TARGETS bm3dcuda_rtc
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
