cmake_minimum_required(VERSION 3.16)
project(lab3_cpp_scratch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)

add_executable(barebones_mlp barebones_mlp.cpp)
if(MSVC)
    target_compile_options(barebones_mlp PRIVATE /O2)
else()
    target_compile_options(barebones_mlp PRIVATE -O3 -march=native)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(barebones_mlp PRIVATE OpenMP::OpenMP_CXX)
endif()
