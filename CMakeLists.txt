cmake_minimum_required(VERSION 3.16)

project(road_surface_segmentation
    VERSION 1.0.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

function(configure_target target_name)
    target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /O2)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

add_executable(extract src/extract.cpp)
configure_target(extract)

add_executable(eda_dev src/eda_dev.cpp)
configure_target(eda_dev)

add_executable(segment src/segment.cpp)
configure_target(segment)
