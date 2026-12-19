cmake_minimum_required (VERSION 3.29)

set (TEMPLATE_NAME "VulkanTutorial")

project (${TEMPLATE_NAME})

include(CMakeDependentOption)

# As in Vulkan-Headers, the Vulkan-Hpp C++20 module is available when CMake can build `import std;` for this
# generator, compiler and standard library, in which case it sets CMAKE_CXX_STDLIB_MODULES_JSON.
# See https://cmake.org/cmake/help/latest/manual/cmake-cxxmodules.7.html
cmake_dependent_option(VULKAN_HPP_MODULE_AVAILABLE "Allow the Vulkan-Hpp C++20 module" ON
  [[ CMAKE_CXX_STDLIB_MODULES_JSON ]] OFF)

# Choose how the template uses Vulkan-Hpp: OFF includes the headers, ON imports the C++20 module (`import vulkan;`)
option(ENABLE_CPP20_MODULE "Import the Vulkan-Hpp C++20 module instead of including the headers" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../CMake")

find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)
find_package(Vulkan 1.4.335 REQUIRED)
find_package(tinyobjloader REQUIRED)
find_package(tinygltf REQUIRED)
find_package(KTX REQUIRED)

# Vulkan-Hpp configuration macros. With ENABLE_CPP20_MODULE=ON they are set on the module target,
# which is compiled once with them.
set(VULKAN_HPP_DEFINITIONS
  VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1
  VULKAN_HPP_NO_STRUCT_CONSTRUCTORS=1
  VULKAN_HPP_HANDLE_ERROR_OUT_OF_DATE_AS_SUCCESS
)

if(ENABLE_CPP20_MODULE AND NOT VULKAN_HPP_MODULE_AVAILABLE)
  # Requested, but not available: fail rather than silently use the headers
  message(FATAL_ERROR "ENABLE_CPP20_MODULE is ON, but this toolchain cannot build `import std;`. "
    "Configure with -DENABLE_CPP20_MODULE=OFF to use the headers instead.")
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
  set_target_properties(Vulkan-HppModule PROPERTIES CXX_SCAN_FOR_MODULES ON)
  target_include_directories(Vulkan-HppModule PUBLIC ${Vulkan_INCLUDE_DIR})
  # PUBLIC so that these are propagated to the template's code
  target_compile_definitions(Vulkan-HppModule PUBLIC ${VULKAN_HPP_DEFINITIONS})
endif()

find_package(stb REQUIRED)
set(STB_INCLUDEDIR ${stb_INCLUDE_DIRS})

find_program(SLANGC_EXECUTABLE slangc HINTS $ENV{VULKAN_SDK}/bin REQUIRED)

set(TEMPLATE_DIR ${CMAKE_BINARY_DIR}/${TEMPLATE_NAME})

add_executable (${TEMPLATE_NAME} main.cpp)
set_target_properties (${TEMPLATE_NAME} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEMPLATE_DIR})
set_target_properties (${TEMPLATE_NAME} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_link_libraries (${TEMPLATE_NAME} Vulkan::Vulkan glfw)
target_include_directories (${TEMPLATE_NAME} PRIVATE ${STB_INCLUDEDIR})

if(ENABLE_CPP20_MODULE AND VULKAN_HPP_MODULE_AVAILABLE)
  # Link the module, and make main.cpp `import vulkan;` instead of including the headers
  target_link_libraries (${TEMPLATE_NAME} Vulkan::HppModule)
  set_target_properties (${TEMPLATE_NAME} PROPERTIES CXX_SCAN_FOR_MODULES ON)
  target_compile_definitions (${TEMPLATE_NAME} PRIVATE USE_CPP20_MODULES=1)
else()
  target_compile_definitions (${TEMPLATE_NAME} PRIVATE ${VULKAN_HPP_DEFINITIONS})
endif()

if(WIN32)
  if(${CMAKE_GENERATOR} MATCHES "Visual Studio.*")
    set_target_properties(${TEMPLATE_NAME} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY ${TEMPLATE_DIR})
  endif()
endif()

# Slang shader
set (SHADER_TARGET ${TEMPLATE_NAME}Shader)
set (SHADERS_DIR ${TEMPLATE_DIR}/shaders)
set (SHADER_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/shader.slang")
set (ENTRY_POINTS -entry vertMain -entry fragMain)
add_custom_command(OUTPUT ${SHADERS_DIR} COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADERS_DIR})
add_custom_command(
  OUTPUT  ${SHADERS_DIR}/slang.spv
  COMMAND ${SLANGC_EXECUTABLE} ${SHADER_SOURCES} -target spirv -profile spirv_1_4 -emit-spirv-directly -fvk-use-entrypoint-name ${ENTRY_POINTS} -o ${TEMPLATE_DIR}/shaders/slang.spv
  WORKING_DIRECTORY ${SHADERS_DIR}
  DEPENDS ${SHADERS_DIR} ${SHADER_SOURCES}
  COMMENT "Compiling Slang Shaders"
  VERBATIM
)
add_custom_target(${SHADER_TARGET} DEPENDS ${SHADERS_DIR}/slang.spv)
add_dependencies(${TEMPLATE_NAME} ${SHADER_TARGET})

# Assets
set (ASSET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../assets/")
file (COPY ${ASSET_DIR}/viking_room.obj DESTINATION ${TEMPLATE_DIR}/models)
file (COPY ${ASSET_DIR}/viking_room.png DESTINATION ${TEMPLATE_DIR}/textures)
