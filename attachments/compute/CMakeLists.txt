cmake_minimum_required(VERSION 3.29)

project(VulkanAdvancedCompute)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/../CMake")

include(CMakeDependentOption)

# As in Vulkan-Headers, the Vulkan-Hpp C++20 module is available when CMake can build `import std;` for this
# generator, compiler and standard library, in which case it sets CMAKE_CXX_STDLIB_MODULES_JSON.
# See https://cmake.org/cmake/help/latest/manual/cmake-cxxmodules.7.html
cmake_dependent_option(VULKAN_HPP_MODULE_AVAILABLE "Allow the Vulkan-Hpp C++20 module" ON
  [[ CMAKE_CXX_STDLIB_MODULES_JSON ]] OFF)

# When `ON`, another target corresponding to each sample is created, with a suffix `_cpp20_modules`,
# which uses the Vulkan-Hpp C++20 module.
option(ENABLE_CPP20_MODULE "Create a _cpp20_modules target for each sample, using the Vulkan-Hpp C++20 module" OFF)

find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)
find_package(Vulkan 1.4.335 REQUIRED)
find_package(stb REQUIRED)
set(STB_INCLUDEDIR ${stb_INCLUDE_DIRS})

# Vulkan-Hpp configuration macros. For the `_cpp20_modules` targets, these are set on Vulkan-HppModule.
set(VULKAN_HPP_DEFINITIONS
  VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1
  VULKAN_HPP_NO_STRUCT_CONSTRUCTORS=1
  VULKAN_HPP_HANDLE_ERROR_OUT_OF_DATE_AS_SUCCESS
)

if(ENABLE_CPP20_MODULE AND NOT VULKAN_HPP_MODULE_AVAILABLE)
  # Requested, but not available: fail rather than silently use the headers
  message(FATAL_ERROR "ENABLE_CPP20_MODULE is ON, but this toolchain cannot build `import std;`. "
    "Configure with -DENABLE_CPP20_MODULE=OFF to build with the headers only.")
endif()

if(ENABLE_CPP20_MODULE AND VULKAN_HPP_MODULE_AVAILABLE)
  if(Vulkan_VERSION VERSION_LESS 1.4.370)
    message(FATAL_ERROR "ENABLE_CPP20_MODULE needs Vulkan SDK 1.4.370 or later. Found ${Vulkan_VERSION}.")
  endif()

  # The Vulkan-Hpp C++20 module, set up as in the Vulkan-Hpp documentation
  add_library(Vulkan-HppModule OBJECT)
  add_library(Vulkan::HppModule ALIAS Vulkan-HppModule)
  target_sources(Vulkan-HppModule PUBLIC
    FILE_SET CXX_MODULES
    BASE_DIRS ${Vulkan_INCLUDE_DIR}
    FILES ${Vulkan_INCLUDE_DIR}/vulkan/vulkan.cppm
  )
  target_compile_features(Vulkan-HppModule PUBLIC cxx_std_20)
  set_target_properties(Vulkan-HppModule PROPERTIES CXX_SCAN_FOR_MODULES ON CXX_COMPILER_LAUNCHER "")
  target_include_directories(Vulkan-HppModule PUBLIC ${Vulkan_INCLUDE_DIR})
  # PUBLIC so that these are propagated to the code for each sample
  target_compile_definitions(Vulkan-HppModule PUBLIC ${VULKAN_HPP_DEFINITIONS})
endif()

# Creates the executable for a sample. When ENABLE_CPP20_MODULE is `ON`, another target with the suffix
# `_cpp20_modules` is also created. The names of the created targets are returned in <sample>_TARGETS.
function(add_sample_executables SAMPLE_NAME)
  set(SAMPLE_TARGETS ${SAMPLE_NAME})
  if(ENABLE_CPP20_MODULE AND VULKAN_HPP_MODULE_AVAILABLE)
    list(APPEND SAMPLE_TARGETS ${SAMPLE_NAME}_cpp20_modules)
  endif()

  foreach(SAMPLE_TARGET IN LISTS SAMPLE_TARGETS)
    add_executable(${SAMPLE_TARGET} ${SAMPLE_NAME}.cpp)
    set_target_properties(${SAMPLE_TARGET} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${SAMPLE_TARGET}
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON)
    target_link_libraries(${SAMPLE_TARGET} Vulkan::Vulkan)

    if(SAMPLE_TARGET STREQUAL SAMPLE_NAME)
      set_target_properties(${SAMPLE_TARGET} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
      target_compile_definitions(${SAMPLE_TARGET} PRIVATE ${VULKAN_HPP_DEFINITIONS})
    else()
      # Compiler launchers are disabled, as C++ modules are not supported by ccache or sccache
      target_link_libraries(${SAMPLE_TARGET} Vulkan::HppModule)
      set_target_properties(${SAMPLE_TARGET} PROPERTIES CXX_SCAN_FOR_MODULES ON CXX_COMPILER_LAUNCHER "")
      target_compile_definitions(${SAMPLE_TARGET} PRIVATE USE_CPP20_MODULES=1)
    endif()
  endforeach()

  set(${SAMPLE_NAME}_TARGETS ${SAMPLE_TARGETS} PARENT_SCOPE)
endfunction()

find_program(SLANGC_EXECUTABLE slangc HINTS $ENV{VULKAN_SDK}/bin REQUIRED)

# ---------------------------------------------------------------------------
# add_compute_chapter(NAME [WINDOWED] [ENTRIES e1 e2 ...] [LIBS lib1 ...]
#                          [SLANG_DEFINES D1 D2 ...])
#   NAME          — chapter directory prefix (also the .cpp and .slang filename)
#   WINDOWED      — link GLFW and define DEMO_WINDOWED
#   ENTRIES       — list of slangc -entry names; defaults to "compMain"
#   LIBS          — extra link libraries
#   SLANG_DEFINES — preprocessor defines passed to slangc as -D<define>
# ---------------------------------------------------------------------------
function(add_compute_chapter CHAPTER_NAME)
  cmake_parse_arguments(ARG "WINDOWED" "" "ENTRIES;LIBS;SLANG_DEFINES" ${ARGN})

  # Build the -entry flags list (default: just compMain)
  if(DEFINED ARG_ENTRIES)
    set(ENTRY_FLAGS "")
    foreach(E IN LISTS ARG_ENTRIES)
      list(APPEND ENTRY_FLAGS -entry ${E})
    endforeach()
  else()
    set(ENTRY_FLAGS -entry compMain)
  endif()

  # Build the -D flags list for slangc preprocessor defines
  set(DEFINE_FLAGS "")
  if(DEFINED ARG_SLANG_DEFINES)
    foreach(D IN LISTS ARG_SLANG_DEFINES)
      list(APPEND DEFINE_FLAGS -D${D})
    endforeach()
  endif()

  file(GLOB SLANG_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${CHAPTER_NAME}.slang")

  add_sample_executables(${CHAPTER_NAME})
  foreach(CHAPTER_TARGET IN LISTS ${CHAPTER_NAME}_TARGETS)
    target_link_libraries(${CHAPTER_TARGET} glm::glm)
    target_include_directories(${CHAPTER_TARGET} PRIVATE
      ${STB_INCLUDEDIR}
      ${CMAKE_CURRENT_SOURCE_DIR})

    if(ARG_WINDOWED)
      target_link_libraries(${CHAPTER_TARGET} glfw)
      target_compile_definitions(${CHAPTER_TARGET} PRIVATE DEMO_WINDOWED=1)
    endif()

    if(DEFINED ARG_LIBS)
      target_link_libraries(${CHAPTER_TARGET} ${ARG_LIBS})
    endif()

    if(WIN32 AND ${CMAKE_GENERATOR} MATCHES "Visual Studio.*")
      set_target_properties(${CHAPTER_TARGET} PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/${CHAPTER_TARGET}")
    endif()

    # Compile the Slang shader if a .slang file exists alongside the .cpp
    if(SLANG_SRC)
      set(SHADERS_DIR ${CHAPTER_TARGET}/shaders)
      set(SPV_OUT ${SHADERS_DIR}/slang.spv)

      add_custom_command(
        OUTPUT ${SHADERS_DIR}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADERS_DIR})

      add_custom_command(
        OUTPUT ${SPV_OUT}
        COMMAND ${SLANGC_EXECUTABLE}
          ${SLANG_SRC}
          -target spirv
          -profile spirv_1_4
          -emit-spirv-directly
          -fvk-use-entrypoint-name
          ${ENTRY_FLAGS}
          ${DEFINE_FLAGS}
          -o slang.spv
        WORKING_DIRECTORY ${SHADERS_DIR}
        DEPENDS ${SHADERS_DIR} ${SLANG_SRC}
        COMMENT "Compiling ${CHAPTER_NAME}.slang for ${CHAPTER_TARGET}"
        VERBATIM)

      add_custom_target(${CHAPTER_TARGET}_shader DEPENDS ${SPV_OUT})
      add_dependencies(${CHAPTER_TARGET} ${CHAPTER_TARGET}_shader)
    endif()
  endforeach()
endfunction()

# ---------------------------------------------------------------------------
# Demos — one per tutorial chapter, with explicit entry point lists
# ---------------------------------------------------------------------------
add_compute_chapter(02_compute_architecture
  WINDOWED
  ENTRIES compMain)

add_compute_chapter(03_memory_models
  WINDOWED
  ENTRIES splatPass advectVelPass divergencePass jacobiPass gradientPass advectDyePass renderPass)

add_compute_chapter(04_subgroup_operations
  WINDOWED
  ENTRIES physicsMain renderMain)

add_compute_chapter(06_advanced_data_structures
  WINDOWED
  ENTRIES primaryRayMain shadowQueueMain)

add_compute_chapter(07_gpu_driven_pipelines
  WINDOWED
  ENTRIES cullMain vertMain fragMain)

add_compute_chapter(08_async_compute
  WINDOWED
  ENTRIES constraintPass vertMain fragMain)

add_compute_chapter(09_specialized_math
  WINDOWED
  ENTRIES noiseMain denoiseMain)

add_compute_chapter(10_performance_optimization
  WINDOWED
  ENTRIES heatmapMain)

# Chapter 12 — Embedded Compute: parallel FABRIK IK solver.
# Headless (no WINDOWED): pure compute dispatch for Raspberry Pi, NVIDIA Jetson,
# and other embedded Linux targets. NOT intended for Android — use the windowed
# chapter samples (02–10) via the Android launcher instead.
add_compute_chapter(12_embedded
  ENTRIES ikMain)

# ---------------------------------------------------------------------------
# Chapter 05 — OpenCL on Vulkan (special: NOT a Slang demo)
#
# This chapter demonstrates the OpenCL→Vulkan toolchain by rendering ONE OpenCL
# C kernel (05_opencl_on_vulkan.cl) two ways:
#   * clspv (AOT)   — compiled to julia.spv here, loaded into a raw Vulkan pipeline
#   * clvk (runtime)— driven through the OpenCL 3.0 API at run time
# Both paths are optional; the demo degrades gracefully when a tool is absent so
# the rest of the project always builds. Build clspv/clvk with the
# install_dependencies_* scripts in this directory.
# ---------------------------------------------------------------------------
find_program(CLSPV_EXECUTABLE clspv)
find_path(OpenCL_INCLUDE_DIR CL/cl.h)
find_library(OpenCL_LIBRARY NAMES OpenCL)

if(OpenCL_INCLUDE_DIR AND OpenCL_LIBRARY)
  message(STATUS "Chapter 05: OpenCL found (${OpenCL_LIBRARY}) — clvk runtime path enabled")
else()
  message(STATUS "Chapter 05: OpenCL headers/loader not found — clvk runtime path disabled")
endif()
if(CLSPV_EXECUTABLE)
  message(STATUS "Chapter 05: clspv found (${CLSPV_EXECUTABLE}) — AOT path enabled")
else()
  message(STATUS "Chapter 05: clspv not found — AOT path disabled (run install_dependencies_*)")
endif()

add_sample_executables(05_opencl_on_vulkan)
foreach(CH5_TARGET IN LISTS 05_opencl_on_vulkan_TARGETS)
  # Windowed app: it owns a Vulkan swapchain and presents, so it needs GLFW.
  target_link_libraries(${CH5_TARGET} glfw)
  target_include_directories(${CH5_TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  set(CH5_OUT ${CMAKE_BINARY_DIR}/${CH5_TARGET})

  # The clvk path reads the kernel SOURCE at run time — copy it next to the binary
  # whenever the .cl changes (keyed on the file, so edits re-copy without a relink).
  add_custom_command(
    OUTPUT ${CH5_OUT}/05_opencl_on_vulkan.cl
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CH5_OUT}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${CMAKE_CURRENT_SOURCE_DIR}/05_opencl_on_vulkan.cl
      ${CH5_OUT}/05_opencl_on_vulkan.cl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/05_opencl_on_vulkan.cl
    COMMENT "Copying 05_opencl_on_vulkan.cl next to ${CH5_TARGET} (clvk reads it at runtime)"
    VERBATIM)
  add_custom_target(${CH5_TARGET}_cl DEPENDS ${CH5_OUT}/05_opencl_on_vulkan.cl)
  add_dependencies(${CH5_TARGET} ${CH5_TARGET}_cl)

  # clvk runtime layering path: OpenCL 3.0 host API.
  if(OpenCL_INCLUDE_DIR AND OpenCL_LIBRARY)
    target_compile_definitions(${CH5_TARGET} PRIVATE HAVE_OPENCL=1)
    target_include_directories(${CH5_TARGET} PRIVATE ${OpenCL_INCLUDE_DIR})
    target_link_libraries(${CH5_TARGET} ${OpenCL_LIBRARY})
  endif()

  # clspv AOT path: compile the OpenCL C kernel to Vulkan-flavour SPIR-V.
  if(CLSPV_EXECUTABLE)
    set(CH5_SPV ${CH5_OUT}/shaders/forest.spv)
    add_custom_command(
      OUTPUT ${CH5_SPV}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CH5_OUT}/shaders
      COMMAND ${CLSPV_EXECUTABLE} -cl-std=CL1.2 --inline-entry-points
              ${CMAKE_CURRENT_SOURCE_DIR}/05_opencl_on_vulkan.cl -o ${CH5_SPV}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/05_opencl_on_vulkan.cl
      COMMENT "clspv: compiling 05_opencl_on_vulkan.cl -> forest.spv for ${CH5_TARGET}"
      VERBATIM)
    add_custom_target(${CH5_TARGET}_spv DEPENDS ${CH5_SPV})
    add_dependencies(${CH5_TARGET} ${CH5_TARGET}_spv)
    target_compile_definitions(${CH5_TARGET} PRIVATE HAVE_CLSPV_AOT=1)
  endif()
endforeach()
