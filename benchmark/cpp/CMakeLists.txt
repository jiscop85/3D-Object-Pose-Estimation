cmake_minimum_required(VERSION 3.16)
project(posebench_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(posebench_core SHARED core.cpp)
target_compile_options(posebench_core PRIVATE -Wall -Wextra -Wpedantic -Werror
  -ffp-contract=off)  # same rounding on every processor
set_target_properties(posebench_core PROPERTIES PREFIX "lib" SUFFIX ".so"
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build)
