cmake_minimum_required(VERSION 3.24)
project(abpnn VERSION 0.2.0
  DESCRIPTION "Adaptive Bidirectional Plastic Neural Network (research code)"
  LANGUAGES CXX)

# The spec asks for C++17 or later (§12.1); LibTorch 2.12 requires C++20.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_property(ABPNN_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT ABPNN_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(MSVC)
  # Release LibTorch binaries use the release C runtime. Using it in every configuration
  # lets Debug builds link against them as well.
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

# All executables (and, on Windows, the LibTorch DLLs) go to build/bin.
set(ABPNN_BIN_DIR "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${ABPNN_BIN_DIR}")
foreach(config IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${config} "${ABPNN_BIN_DIR}")
endforeach()

# --- Dependencies ------------------------------------------------------------------------
# LibTorch (decision D19): configure with -DCMAKE_PREFIX_PATH=<libtorch directory>, or the
# path printed by: python -c "import torch; print(torch.utils.cmake_prefix_path)"
find_package(Torch REQUIRED)

include(FetchContent)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(json)

# --- Build information: every run records the git commit it was built from (§12.3) -------
find_package(Git QUIET)
set(ABPNN_GENERATED_DIR "${CMAKE_BINARY_DIR}/generated")
set(ABPNN_BUILD_INFO_HEADER "${ABPNN_GENERATED_DIR}/abpnn/build_info_generated.hpp")
set(ABPNN_BUILD_INFO_COMMAND
  ${CMAKE_COMMAND}
  -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
  -DOUTPUT=${ABPNN_BUILD_INFO_HEADER}
  -DGIT_EXECUTABLE=${GIT_EXECUTABLE}
  -P ${CMAKE_SOURCE_DIR}/cmake/BuildInfo.cmake)
execute_process(COMMAND ${ABPNN_BUILD_INFO_COMMAND})
add_custom_target(abpnn_build_info
  COMMAND ${ABPNN_BUILD_INFO_COMMAND}
  BYPRODUCTS ${ABPNN_BUILD_INFO_HEADER}
  COMMENT "Recording git commit for run metadata"
  VERBATIM)

# --- Core library ------------------------------------------------------------------------
file(GLOB_RECURSE ABPNN_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/abpnn/*.cpp")
add_library(abpnn_core STATIC ${ABPNN_SOURCES})
add_dependencies(abpnn_core abpnn_build_info)
target_include_directories(abpnn_core PUBLIC "${CMAKE_SOURCE_DIR}/src" "${ABPNN_GENERATED_DIR}")
target_link_libraries(abpnn_core PUBLIC ${TORCH_LIBRARIES} nlohmann_json::nlohmann_json)
target_precompile_headers(abpnn_core PRIVATE "${CMAKE_SOURCE_DIR}/src/abpnn/pch.hpp")
if(MSVC)
  target_compile_options(abpnn_core PUBLIC /W3 /utf-8 /bigobj /Zc:__cplusplus /MP
    /wd4244 /wd4251 /wd4267 /wd4275 /wd4624 /wd4996)
  target_compile_definitions(abpnn_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(abpnn_core PUBLIC -Wall -Wextra -Wno-unused-parameter)
endif()

# --- Executables -------------------------------------------------------------------------
add_executable(abpnn "${CMAKE_SOURCE_DIR}/apps/abpnn_main.cpp")
target_link_libraries(abpnn PRIVATE abpnn_core)
target_precompile_headers(abpnn REUSE_FROM abpnn_core)

file(GLOB ABPNN_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tests/*.cpp")
add_executable(abpnn_tests ${ABPNN_TEST_SOURCES})
target_link_libraries(abpnn_tests PRIVATE abpnn_core)
target_precompile_headers(abpnn_tests REUSE_FROM abpnn_core)

# On Windows the LibTorch DLLs must sit next to the executables.
if(WIN32)
  file(GLOB ABPNN_TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  list(FILTER ABPNN_TORCH_DLLS EXCLUDE REGEX "torch_python\\.dll$")
  add_custom_target(abpnn_torch_dlls
    COMMAND ${CMAKE_COMMAND} -E make_directory ${ABPNN_BIN_DIR}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ABPNN_TORCH_DLLS} ${ABPNN_BIN_DIR}
    COMMENT "Copying LibTorch DLLs to ${ABPNN_BIN_DIR}"
    VERBATIM)
  add_dependencies(abpnn abpnn_torch_dlls)
  add_dependencies(abpnn_tests abpnn_torch_dlls)
endif()

enable_testing()
add_test(NAME abpnn_tests COMMAND abpnn_tests WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
