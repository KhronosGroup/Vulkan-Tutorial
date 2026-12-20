cmake_minimum_required (VERSION 3.29)

project (VulkanTutorial)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/CMake")

include(CMakeDependentOption)

# As in Vulkan-Headers, the Vulkan-Hpp C++20 module is available when CMake can build `import std;` for this
# generator, compiler and standard library, in which case it sets CMAKE_CXX_STDLIB_MODULES_JSON.
# See https://cmake.org/cmake/help/latest/manual/cmake-cxxmodules.7.html
cmake_dependent_option(VULKAN_HPP_MODULE_AVAILABLE "Allow the Vulkan-Hpp C++20 module" ON
  [[ CMAKE_CXX_STDLIB_MODULES_JSON ]] OFF)

# When `ON`, another target corresponding to each chapter is created, with a suffix `_cpp20_modules`,
# which uses the Vulkan-Hpp C++20 module.
option(ENABLE_CPP20_MODULE "Create a _cpp20_modules target for each chapter, using the Vulkan-Hpp C++20 module" OFF)

find_package (glfw3 REQUIRED)
find_package (glm REQUIRED)
find_package (Vulkan 1.4.335 REQUIRED)      # Require Vulkan SDK version 1.4.335 or higher
find_package (tinyobjloader REQUIRED)
find_package (tinygltf REQUIRED)
find_package (KTX REQUIRED)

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
  # PUBLIC so that these are propagated to the code for each chapter
  target_compile_definitions(Vulkan-HppModule PUBLIC ${VULKAN_HPP_DEFINITIONS})
endif()

find_package(stb REQUIRED)
set(STB_INCLUDEDIR ${stb_INCLUDE_DIRS})

add_executable (glslang::validator IMPORTED)
find_program (GLSLANG_VALIDATOR "glslangValidator" HINTS $ENV{VULKAN_SDK}/bin REQUIRED)
set_property (TARGET glslang::validator PROPERTY IMPORTED_LOCATION "${GLSLANG_VALIDATOR}")
find_program(SLANGC_EXECUTABLE slangc HINTS $ENV{VULKAN_SDK}/bin REQUIRED)

function (add_shaders_target TARGET)
  cmake_parse_arguments ("SHADER" "" "CHAPTER_NAME" "SOURCES" ${ARGN})
  if(${CMAKE_GENERATOR} MATCHES "Visual Studio.*" OR 
      ${CMAKE_GENERATOR} MATCHES "Ninja Multi-Config")
    set (SHADERS_DIR ${CMAKE_BINARY_DIR}/${SHADER_CHAPTER_NAME}/$<CONFIG>/shaders)
  else()
    set (SHADERS_DIR ${CMAKE_BINARY_DIR}/${SHADER_CHAPTER_NAME}/shaders)
  endif()
  add_custom_command (
    OUTPUT ${SHADERS_DIR}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADERS_DIR}
    )
  add_custom_command (
    OUTPUT ${SHADERS_DIR}/frag.spv ${SHADERS_DIR}/vert.spv
    COMMAND glslang::validator
    ARGS --target-env vulkan1.0 ${SHADER_SOURCES} --quiet
    WORKING_DIRECTORY ${SHADERS_DIR}
    DEPENDS ${SHADER_SOURCES}
    COMMENT "Compiling Shaders for ${TARGET}"
    VERBATIM
    )
  add_custom_target (${TARGET} DEPENDS ${SHADERS_DIR}/frag.spv ${SHADERS_DIR}/vert.spv)
endfunction ()

function (add_slang_shader_target TARGET)
  cmake_parse_arguments ("SHADER" "" "CHAPTER_NAME" "SOURCES" ${ARGN})
  if(${CMAKE_GENERATOR} MATCHES "Visual Studio.*" OR 
      ${CMAKE_GENERATOR} MATCHES "Ninja Multi-Config")
    set (SHADERS_DIR ${CMAKE_BINARY_DIR}/${SHADER_CHAPTER_NAME}/$<CONFIG>/shaders)
  else()
    set (SHADERS_DIR ${CMAKE_BINARY_DIR}/${SHADER_CHAPTER_NAME}/shaders)
  endif()
  file(GLOB HAS_COMPUTE ${CHAPTER_SHADER}.comp)
  set (ENTRY_POINTS -entry vertMain -entry fragMain)
  if(HAS_COMPUTE)
    list(APPEND ENTRY_POINTS -entry compMain)
  endif()
  add_custom_command (
    OUTPUT ${SHADERS_DIR}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADERS_DIR}
  )
  add_custom_command (
    OUTPUT  ${SHADERS_DIR}/slang.spv
    COMMAND ${SLANGC_EXECUTABLE} ${SHADER_SOURCES} -target spirv -profile spirv_1_4+spvRayQueryKHR -emit-spirv-directly -fvk-use-entrypoint-name ${ENTRY_POINTS} -o slang.spv
    WORKING_DIRECTORY ${SHADERS_DIR}
    DEPENDS ${SHADER_SOURCES}
    COMMENT "Compiling Slang Shaders for ${TARGET}"
    VERBATIM
  )
  add_custom_target (${TARGET} DEPENDS ${SHADERS_DIR}/slang.spv)
endfunction()

function (add_chapter CHAPTER_NAME)
  cmake_parse_arguments (CHAPTER "" "SHADER" "LIBS;TEXTURES;MODELS" ${ARGN})
  if (DEFINED CHAPTER_MODELS)
    list(TRANSFORM CHAPTER_MODELS PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/assets/")
  endif ()
  if (DEFINED CHAPTER_TEXTURES)
    list(TRANSFORM CHAPTER_TEXTURES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/assets/")
  endif ()

  set (CHAPTER_TARGETS ${CHAPTER_NAME})
  if(ENABLE_CPP20_MODULE AND VULKAN_HPP_MODULE_AVAILABLE)
    list (APPEND CHAPTER_TARGETS ${CHAPTER_NAME}_cpp20_modules)
  endif()

  foreach (CHAPTER_TARGET IN LISTS CHAPTER_TARGETS)
    add_executable (${CHAPTER_TARGET} ${CHAPTER_NAME}.cpp)
    set_target_properties (${CHAPTER_TARGET} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CHAPTER_TARGET})
    set_target_properties (${CHAPTER_TARGET} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    target_link_libraries (${CHAPTER_TARGET} Vulkan::Vulkan glfw)
    target_include_directories (${CHAPTER_TARGET} PRIVATE ${STB_INCLUDEDIR})

    if (CHAPTER_TARGET STREQUAL CHAPTER_NAME)
      set_target_properties (${CHAPTER_TARGET} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
      target_compile_definitions (${CHAPTER_TARGET} PRIVATE ${VULKAN_HPP_DEFINITIONS})
    else()
      # Compiler launchers are disabled, as C++ modules are not supported by ccache or sccache
      target_link_libraries (${CHAPTER_TARGET} Vulkan::HppModule)
      set_target_properties (${CHAPTER_TARGET} PROPERTIES CXX_SCAN_FOR_MODULES ON CXX_COMPILER_LAUNCHER "")
      target_compile_definitions (${CHAPTER_TARGET} PRIVATE USE_CPP20_MODULES=1)
    endif()

    if(WIN32)
      if(${CMAKE_GENERATOR} MATCHES "Visual Studio.*")
        set_target_properties(${CHAPTER_TARGET} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:${CHAPTER_TARGET}>")
      endif()
    endif()

    if (DEFINED CHAPTER_SHADER)
      set (CHAPTER_SHADER_TARGET ${CHAPTER_TARGET}_shader)
      file (GLOB SHADER_SOURCES ${CHAPTER_SHADER}.frag ${CHAPTER_SHADER}.vert ${CHAPTER_SHADER}.comp)
      add_shaders_target (${CHAPTER_SHADER_TARGET} CHAPTER_NAME ${CHAPTER_TARGET} SOURCES ${SHADER_SOURCES})
      add_dependencies (${CHAPTER_TARGET} ${CHAPTER_SHADER_TARGET})

      set (CHAPTER_SHADER_SLANG_TARGET ${CHAPTER_TARGET}_slang_shader)
      file (GLOB SHADER_SLANG_SOURCES ${CHAPTER_SHADER}.slang)
      if(SHADER_SLANG_SOURCES)
        add_slang_shader_target( ${CHAPTER_SHADER_SLANG_TARGET} CHAPTER_NAME ${CHAPTER_TARGET} SOURCES ${SHADER_SLANG_SOURCES})
        add_dependencies(${CHAPTER_TARGET} ${CHAPTER_SHADER_SLANG_TARGET})
      endif()
    endif ()
    if (DEFINED CHAPTER_LIBS)
      target_link_libraries (${CHAPTER_TARGET} ${CHAPTER_LIBS})
    endif ()
    if (DEFINED CHAPTER_MODELS)
      file (COPY ${CHAPTER_MODELS} DESTINATION ${CMAKE_BINARY_DIR}/${CHAPTER_TARGET}/models)

      if(${CMAKE_GENERATOR} MATCHES "Visual Studio.*" OR
        ${CMAKE_GENERATOR} MATCHES "Ninja Multi-Config")
        sync_directory(
          "${CMAKE_BINARY_DIR}/${CHAPTER_TARGET}/models"
          "${CMAKE_BINARY_DIR}/${CHAPTER_TARGET}/$<CONFIG>/models"
          ${CHAPTER_TARGET}
          "${CHAPTER_TARGET} - Models"
        )
      endif()
    endif ()
    if (DEFINED CHAPTER_TEXTURES)
      file (COPY ${CHAPTER_TEXTURES} DESTINATION ${CMAKE_BINARY_DIR}/${CHAPTER_TARGET}/textures)

      if(${CMAKE_GENERATOR} MATCHES "Visual Studio.*" OR
        ${CMAKE_GENERATOR} MATCHES "Ninja Multi-Config")
        sync_directory(
          "${CMAKE_BINARY_DIR}/${CHAPTER_TARGET}/textures"
          "${CMAKE_BINARY_DIR}/${CHAPTER_TARGET}/$<CONFIG>/textures"
          ${CHAPTER_TARGET}
          "${CHAPTER_TARGET} - Textures"
        )
      endif()
    endif ()
  endforeach ()
endfunction ()

function(sync_directory SRC_DIR DST_DIR TARGET_NAME LABEL)
  add_custom_command(
    TARGET ${TARGET_NAME}
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DST_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${SRC_DIR}" "${DST_DIR}"
    COMMENT "${LABEL}: Syncing directory"
  )
endfunction()

add_chapter (00_base_code)

add_chapter (01_instance_creation)

add_chapter (02_validation_layers)

add_chapter (03_physical_device_selection)

add_chapter (04_logical_device)

add_chapter (05_window_surface)

add_chapter (06_swap_chain_creation)

add_chapter (07_image_views)

add_chapter (08_graphics_pipeline)

add_chapter (09_shader_modules
  SHADER 09_shader_base)

add_chapter (10_fixed_functions
  SHADER 09_shader_base)

add_chapter (12_graphics_pipeline_complete
  SHADER 09_shader_base)

add_chapter (14_command_buffers
  SHADER 09_shader_base)

add_chapter (15_hello_triangle
  SHADER 09_shader_base)

add_chapter (16_frames_in_flight
  SHADER 09_shader_base)

add_chapter (17_swap_chain_recreation
  SHADER 09_shader_base)

add_chapter (19_vertex_buffer
  SHADER 19_shader_vertexbuffer
  LIBS glm::glm)

add_chapter (20_staging_buffer
  SHADER 19_shader_vertexbuffer
  LIBS glm::glm)

add_chapter (21_index_buffer
  SHADER 19_shader_vertexbuffer
  LIBS glm::glm)

add_chapter (22_descriptor_layout
  SHADER 22_shader_ubo
  LIBS glm::glm)

add_chapter (23_descriptor_sets
  SHADER 22_shader_ubo
  LIBS glm::glm)

add_chapter (24_texture_image
  SHADER 22_shader_ubo
  TEXTURES ../../images/texture.jpg
  LIBS glm::glm)

add_chapter (25_sampler
  SHADER 22_shader_ubo
  TEXTURES ../../images/texture.jpg
  LIBS glm::glm)

add_chapter (26_texture_mapping
  SHADER 26_shader_textures
  TEXTURES ../../images/texture.jpg
  LIBS glm::glm)

add_chapter (27_depth_buffering
  SHADER 27_shader_depth
  TEXTURES ../../images/texture.jpg
  LIBS glm::glm)

add_chapter (28_model_loading
  SHADER 27_shader_depth
  MODELS viking_room.obj
  TEXTURES viking_room.png
  LIBS glm::glm tinyobjloader::tinyobjloader)

add_chapter (29_mipmapping
  SHADER 27_shader_depth
  MODELS viking_room.obj
  TEXTURES viking_room.png
  LIBS glm::glm tinyobjloader::tinyobjloader)

add_chapter (30_multisampling
  SHADER 27_shader_depth
  MODELS viking_room.obj
  TEXTURES viking_room.png
  LIBS glm::glm tinyobjloader::tinyobjloader)

add_chapter (31_compute_shader
  SHADER 31_shader_compute
  LIBS glm::glm)

add_chapter (32_ecosystem_utilities
  SHADER 27_shader_depth
  MODELS viking_room.obj
  TEXTURES viking_room.png
  LIBS glm::glm tinyobjloader::tinyobjloader)

add_chapter (33_vulkan_profiles
  SHADER 27_shader_depth
  MODELS viking_room.obj
  TEXTURES viking_room.png
  LIBS glm::glm tinyobjloader::tinyobjloader)

add_chapter (34_android
  SHADER 27_shader_depth
  MODELS viking_room.obj
  TEXTURES viking_room.png
  LIBS glm::glm tinyobjloader::tinyobjloader)

add_chapter (35_gltf_ktx
  SHADER 27_shader_depth
  MODELS viking_room.glb
  TEXTURES viking_room.ktx2
  LIBS glm::glm tinygltf::tinygltf KTX::ktx)

add_chapter (36_multiple_objects
  SHADER 27_shader_depth
  MODELS viking_room.glb
  TEXTURES viking_room.ktx2
  LIBS glm::glm tinygltf::tinygltf KTX::ktx)

add_chapter (37_multithreading
  SHADER 37_shader_compute
  LIBS glm::glm)

add_chapter (38_ray_tracing
  SHADER 38_ray_tracing
  MODELS plant_on_table.obj
  MODELS plant_on_table.mtl
  TEXTURES plant_on_table_textures/nettle_plant_diff_4k.png
  TEXTURES plant_on_table_textures/potted_plant_02_pot_diff_1k.png
  TEXTURES plant_on_table_textures/wooden_picnic_table_bottom_diff_1k.png
  TEXTURES plant_on_table_textures/wooden_picnic_table_top_diff_1k.png
  LIBS glm::glm tinyobjloader::tinyobjloader)
