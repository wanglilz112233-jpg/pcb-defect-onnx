cmake_minimum_required(VERSION 3.16)
project(pcb_defect_onnx_cpp VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Windows MSVC 下强制使用 UTF-8 源文件编码，防止中文注释导致编译转义错误
if(MSVC)
    add_compile_options(/utf-8 /W3 /O2)
else()
    add_compile_options(-Wall -Wextra -O3)
endif()

# 1. 查找 OpenCV (优先走 CMake Config，若新版 MSVC 版本号未被旧版 OpenCVConfig 识别则自动回退直连 vc16 库)
find_package(OpenCV QUIET)
if(NOT OpenCV_FOUND OR NOT OpenCV_LIBS)
    find_path(OpenCV_INCLUDE_DIRS
        NAMES opencv2/opencv.hpp
        HINTS "${OpenCV_DIR}/include"
        REQUIRED
    )
    file(GLOB OCV_WORLD_LIBS "${OpenCV_DIR}/x64/*/lib/opencv_world*[0-9].lib")
    if(NOT OCV_WORLD_LIBS)
        message(FATAL_ERROR "Could not locate OpenCV libraries under OpenCV_DIR=${OpenCV_DIR}")
    endif()
    list(GET OCV_WORLD_LIBS 0 OpenCV_LIBS)
    message(STATUS "Fallback OpenCV include: ${OpenCV_INCLUDE_DIRS}")
    message(STATUS "Fallback OpenCV lib    : ${OpenCV_LIBS}")
else()
    message(STATUS "Found OpenCV ${OpenCV_VERSION}: ${OpenCV_INCLUDE_DIRS}")
endif()

# 2. 查找 ONNX Runtime C++ SDK (通过 -DONNXRUNTIME_ROOT=<path> 或环境变量传入)
if(NOT DEFINED ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
    set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
endif()

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS
        "${ONNXRUNTIME_ROOT}/include"
        "${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
        "/usr/local/include"
        "/usr/include/onnxruntime"
    REQUIRED
)

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    HINTS
        "${ONNXRUNTIME_ROOT}/lib"
        "${ONNXRUNTIME_ROOT}/lib64"
        "/usr/local/lib"
    REQUIRED
)

message(STATUS "Found ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "Found ONNX Runtime lib    : ${ONNXRUNTIME_LIB}")

add_executable(pcb_infer src/main.cpp)

target_include_directories(pcb_infer PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(pcb_infer PRIVATE
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
)

# Windows 下构建完成后自动把运行所需的 DLL 复制到 pcb_infer.exe 同级目录，实现绿色免安装运行
if(WIN32)
    file(GLOB ORT_DLLS "${ONNXRUNTIME_ROOT}/lib/*.dll")
    foreach(ORT_DLL ${ORT_DLLS})
        add_custom_command(TARGET pcb_infer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ORT_DLL}"
                "$<TARGET_FILE_DIR:pcb_infer>"
        )
    endforeach()

    if(DEFINED OpenCV_DIR)
        file(GLOB_RECURSE OCV_DLLS
            "${OpenCV_DIR}/x64/*/bin/opencv_world*.dll"
            "${OpenCV_DIR}/bin/opencv_world*.dll"
        )
        foreach(OCV_DLL ${OCV_DLLS})
            # 仅复制 Release 版 DLL（排除带 d 后缀的 Debug DLL，减小绿色包体积）
            if(NOT OCV_DLL MATCHES ".*d\\.dll$")
                add_custom_command(TARGET pcb_infer POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${OCV_DLL}"
                        "$<TARGET_FILE_DIR:pcb_infer>"
                )
            endif()
        endforeach()
    endif()
endif()
