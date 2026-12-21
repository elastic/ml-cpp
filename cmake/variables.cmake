#
# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License
# 2.0 and the following additional limitation. Functionality enabled by the
# files subject to the Elastic License 2.0 may only be used in production when
# invoked by an Elasticsearch process with a license key installed that permits
# use of machine learning features. You may not use this file except in
# compliance with the Elastic License 2.0 and the foregoing additional
# limitation.
#

# set the C++ standard we need to enforce
set (CMAKE_CXX_STANDARD 20 CACHE STRING "The C++ standard to use")
set (CMAKE_CXX_STANDARD_REQUIRED ON)
set (CMAKE_CXX_EXTENSIONS OFF)

message(STATUS "CMAKE_CXX_STANDARD ${CMAKE_CXX_STANDARD}")

set(SNAPSHOT yes)

set(ML_APP_NAME controller)

file(READ ${CMAKE_SOURCE_DIR}/gradle.properties GRADLE_PROPERTIES)
if(${GRADLE_PROPERTIES} MATCHES "elasticsearchVersion=([0-9\.]+)")
  set(ML_VERSION_NUM "${CMAKE_MATCH_1}")
endif()

message(STATUS "ML_VERSION_NUM ${ML_VERSION_NUM}")

message(STATUS "CMAKE_CXX_COMPILER_VERSION ${CMAKE_CXX_COMPILER_VERSION}")
string(REGEX MATCH "^([0-9]+)\\.([0-9]+)\\.([0-9]+)" CMAKE_CXX_COMPILER_VERSION_REGEX_MATCH  ${CMAKE_CXX_COMPILER_VERSION})
set(CMAKE_CXX_COMPILER_VERSION_MAJOR ${CMAKE_MATCH_1})
set(CMAKE_CXX_COMPILER_VERSION_MINOR ${CMAKE_MATCH_2})
set(CMAKE_CXX_COMPILER_VERSION_PATCH ${CMAKE_MATCH_3})

list(APPEND ML_COMPILE_DEFINITIONS BOOST_ALL_DYN_LINK BOOST_MATH_NO_LONG_DOUBLE_MATH_FUNCTIONS RAPIDJSON_HAS_STDSTRING)

if(NOT DEFINED ENV{CMAKE_INSTALL_PREFIX})
  if (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(CMAKE_INSTALL_PREFIX "${CPP_PLATFORM_HOME}/controller.app/Contents/")
  else()
    set(CMAKE_INSTALL_PREFIX "${CPP_PLATFORM_HOME}")
  endif()
else()
  set(CMAKE_INSTALL_PREFIX "$ENV{CMAKE_INSTALL_PREFIX}")
endif()

string(REPLACE "\\" "/" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")

if (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  if (CMAKE_CROSSCOMPILING)
    set(ML_BOOST_COMPILER_VER "-clang-darwin11")
  else()
    # For macOS we usually only use a particular version as our build platform
    # once Xcode has stopped receiving updates for it. However, with Big Sur
    # on ARM we couldn't do this, as Big Sur was the first macOS version for
    # ARM. Therefore, the compiler may get upgraded on a CI server, and we
    # need to hardcode the version that was used to build Boost for that
    # version of Elasticsearch.
    if(DEFINED ENV{BOOSTCLANGVER})
      set(ML_BOOST_COMPILER_VER "-clang-darwin$ENV{BOOSTCLANGVER}")
    else()
      set(ML_BOOST_COMPILER_VER "-clang-darwin${CMAKE_CXX_COMPILER_VERSION_MAJOR}")
    endif()
  endif()
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(ML_BOOST_COMPILER_VER "gcc${CMAKE_CXX_COMPILER_VERSION_MAJOR}")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  string(CONCAT BOOST_VCVER "vc" ${VCVER_MAJOR} ${VCVER_MINOR} )
  string(SUBSTRING ${BOOST_VCVER} 0 5 BOOST_VCVER)
  message(STATUS "BOOST_VCVER ${BOOST_VCVER}")

  set(ML_BOOST_COMPILER_VER ${BOOST_VCVER})
  if(NOT Boost_ROOT AND NOT DEFINED ENV{BOOST_ROOT})
    set(Boost_ROOT ${ROOT}/usr/local)
  endif()
else()
  message(FATAL_ERROR "Unsupported platform: ${CMAKE_SYSTEM_NAME}")
endif()
message(STATUS "ML_BOOST_COMPILER_VER ${ML_BOOST_COMPILER_VER}")

if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(ML_BASE_PATH ${ROOT}/usr/local/)
else()
  set(ML_BASE_PATH ${SYSROOT}/usr/local/)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
  string(APPEND ML_BASE_PATH "gcc133")
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(ML_LIBEXT ".so")
elseif (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  set(ML_LIBEXT ".dylib")
else()
  set(ML_LIBEXT ".lib")
endif()

set(TORCH_INC "${ML_BASE_PATH}/include/pytorch")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(TORCH_LIB "${ML_BASE_PATH}/lib/torch_cpu${ML_LIBEXT}")
  set(C10_LIB   "${ML_BASE_PATH}/lib/c10${ML_LIBEXT}")
else()
  set(TORCH_LIB "${ML_BASE_PATH}/lib/libtorch_cpu${ML_LIBEXT}")
  set(C10_LIB   "${ML_BASE_PATH}/lib/libc10${ML_LIBEXT}")
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(ZLIB_LIBRARIES "${ML_BASE_PATH}/lib/zlib${ML_LIBEXT}")
else()
  set(ZLIB_LIBRARIES "-lz")
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(STRPTIME_LIB "${ML_BASE_PATH}/lib/strptime${ML_LIBEXT}")
endif()


if (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  if (CMAKE_CROSSCOMPILING)
    list(APPEND ML_SYSTEM_INCLUDE_DIRECTORIES ${SYSROOT}/usr/include/c++/v1)
  endif()
  list(APPEND ML_SYSTEM_INCLUDE_DIRECTORIES ${SYSROOT}/usr/include ${SYSROOT}/usr/local/include)
endif()

list(APPEND ML_SYSTEM_INCLUDE_DIRECTORIES
  ${TORCH_INC}
  ${CMAKE_SOURCE_DIR}/3rd_party/include
  ${CMAKE_SOURCE_DIR}/3rd_party/eigen
  )

set(IMPORT_LIB_DIR lib)
if (WIN32)
  set(DYNAMIC_LIB_DIR bin)
else()
  set(DYNAMIC_LIB_DIR lib)
endif()


if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  set(ML_RESOURCES_DIR ${CMAKE_INSTALL_PREFIX}/Resources)
else()
  set(ML_RESOURCES_DIR ${CMAKE_INSTALL_PREFIX}/resources)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  list(APPEND ML_COMPILE_DEFINITIONS BOOST_ALL_NO_LIB)
endif()

# Dictate which flags to use for "Release", "RelWithDebinfo", "Debug" and "Sanitizer" builds
if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(CMAKE_CXX_FLAGS_RELEASE "/O2 /D NDEBUG /D EXCLUDE_TRACE_LOGGING /Qfast_transcendentals /Qvec-report:1")
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "/Z7 /O2 /D NDEBUG /D EXCLUDE_TRACE_LOGGING /Qfast_transcendentals /Qvec-report:1")
  set(CMAKE_CXX_FLAGS_DEBUG "/Z7 /Od /RTC1")
  set(CMAKE_CXX_FLAGS_SANITIZER "/fsanitize=address /O2 /Z7" CACHE STRING
          "Flags used by the C++ compiler during sanitizer builds."
          FORCE)
  set(CMAKE_EXE_LINKER_FLAGS_SANITIZER "")
  set(CMAKE_SHARED_LINKER_FLAGS_SANITIZER "")
  set(CMAKE_CONFIGURATION_TYPES "Release;RelWithDebinfo;Debug;Sanitizer")

endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -DEXCLUDE_TRACE_LOGGING -Wdisabled-optimization -D_FORTIFY_SOURCE=2")
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-g -O3 -DNDEBUG -DEXCLUDE_TRACE_LOGGING -Wdisabled-optimization -D_FORTIFY_SOURCE=2")
  # -D_GLIBCXX_ASSERTIONS turns on libstdc++'s bounds and precondition checks (for example vector::operator[]).
  set(CMAKE_CXX_FLAGS_DEBUG "-g -D_GLIBCXX_ASSERTIONS")
  set(CMAKE_CXX_FLAGS_SANITIZER "-fsanitize=address -g -O3 -fno-omit-frame-pointer" CACHE STRING
          "Flags used by the C++ compiler during sanitizer builds."
          FORCE)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -DEXCLUDE_TRACE_LOGGING")
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-g -O3 -DNDEBUG -DEXCLUDE_TRACE_LOGGING")
  set(CMAKE_CXX_FLAGS_DEBUG "-g")
  set(CMAKE_CXX_FLAGS_SANITIZER "-fsanitize=address -g -O3 -fno-omit-frame-pointer" CACHE STRING
          "Flags used by the C++ compiler during sanitizer builds."
          FORCE)
  mark_as_advanced(
          CMAKE_CXX_FLAGS_MAINTAINER)
  # Update the documentation string of CMAKE_BUILD_TYPE for GUIs
  set(CMAKE_BUILD_TYPE "${CMAKE_BUILD_TYPE}" CACHE STRING
          "Choose the type of build, options are: None Debug Release RelWithDebInfo MinSizeRel Sanitizer."
          FORCE)

endif()
message(STATUS "CMAKE_CXX_FLAGS_RELEASE = ${CMAKE_CXX_FLAGS_RELEASE}")
message(STATUS "CMAKE_CXX_FLAGS_RELWITHDEBINFO = ${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
message(STATUS "CMAKE_CXX_FLAGS_DEBUG = ${CMAKE_CXX_FLAGS_DEBUG}")
message(STATUS "CMAKE_CXX_FLAGS_SANITIZER = ${CMAKE_CXX_FLAGS_SANITIZER}")

# Perform a "RelWithDebInfo" build by default...
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# However, to keep in step with our historical
# build system if ML_DEBUG is set to a boolean
# true value, e.g. ML_DEBUG=1, then override
# the build type to be Debug for single-config
# CMake generators (such as Unix Makefiles).
# For multi-config generators (such as Visual Studio)
# the CMAKE_BUILD_TYPE variable is ignored and instead the
# build type is determined at build time via the '--config' option.
# See https://cmake.org/cmake/help/latest/variable/CMAKE_BUILD_TYPE.html
# and https://cmake.org/cmake/help/latest/variable/CMAKE_CONFIGURATION_TYPES.html
# for more detail.
if("$ENV{ML_DEBUG}")
  set(CMAKE_BUILD_TYPE Debug)
endif()

option(ML_FAST_DEBUG "Use reduced debug info (-g1) and exclude trace logging for faster Debug builds. Intended for CI; local developers should leave this OFF." OFF)
if(ML_FAST_DEBUG AND CMAKE_BUILD_TYPE STREQUAL "Debug")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(CMAKE_CXX_FLAGS_DEBUG "-g1 -DEXCLUDE_TRACE_LOGGING")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      string(APPEND CMAKE_CXX_FLAGS_DEBUG " -D_GLIBCXX_ASSERTIONS")
    endif()
    message(STATUS "ML_FAST_DEBUG: overriding CMAKE_CXX_FLAGS_DEBUG to '${CMAKE_CXX_FLAGS_DEBUG}'")
  endif()
endif()

message(STATUS "CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")

# Setting ML_COVERAGE in the environment of a Debug build instruments it for
# gcov. The options are added here and not in cmake/compiler/*.cmake, because the
# toolchain file includes those before this file is read. They are global, so
# that targets which are not made by ml_add_executable and friends, such as test
# helper programs, also link against gcov. See dev-tools/coverage.sh, which
# builds, runs the unit tests and writes reports. Unity builds merge source
# files and blur the per-file numbers, so use a non-unity build.
if(UNIX AND CMAKE_BUILD_TYPE STREQUAL Debug AND DEFINED ENV{ML_COVERAGE})
  add_compile_options("--coverage")
  add_link_options("--coverage")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # The programs and tests are multithreaded. ML_COVERAGE_UPDATE selects how gcov
    # counters are updated: single (the default, and about 3.6 times faster) or
    # atomic (exact counts). A lost update does not turn a hit into a miss, and a
    # full run of the unit tests found the same lines hit in both modes.
    set(_ml_coverage_update "single")
    if(DEFINED ENV{ML_COVERAGE_UPDATE})
      set(_ml_coverage_update "$ENV{ML_COVERAGE_UPDATE}")
    endif()
    add_compile_options("-fprofile-update=${_ml_coverage_update}")
  endif()
  if(CMAKE_UNITY_BUILD)
    message(WARNING "ML_COVERAGE: unity builds merge source files, so per-file coverage is unreliable. Use -DCMAKE_UNITY_BUILD=OFF.")
  endif()
  message(STATUS "ML_COVERAGE: building with coverage instrumentation")
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND ML_COMPILE_DEFINITIONS "_REENTRANT")
endif()

list(APPEND ML_COMPILE_DEFINITIONS EIGEN_MPL2_ONLY EIGEN_MAX_ALIGN_BYTES=32)

if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
  list(APPEND ML_COMPILE_DEFINITIONS EIGEN_VECTORIZE_SSE3 EIGEN_VECTORIZE_SSE4_1 EIGEN_VECTORIZE_SSE4_2)
endif()

set(Boost_USE_MULTITHREADED ON)
set(Boost_USE_STATIC_RUNTIME OFF)
set(Boost_DEBUG OFF)
set(Boost_USE_DEBUG_LIBS OFF)
set(Boost_USE_RELEASE_LIBS ON)
set(Boost_USE_STATIC_LIBS OFF)
set(Boost_USE_DEBUG_RUNTIME OFF)
set(Boost_COMPILER "${ML_BOOST_COMPILER_VER}")

set (Boost_VERSION 1.86.0)
find_package(Boost ${Boost_VERSION} CONFIG EXACT REQUIRED COMPONENTS iostreams filesystem program_options regex date_time log log_setup thread unit_test_framework)
if(Boost_FOUND)
  list(APPEND ML_SYSTEM_INCLUDE_DIRECTORIES ${Boost_INCLUDE_DIRS})
endif()

set(Boost_LIBRARIES_WITH_UNIT_TEST ${Boost_LIBRARIES})
list(REMOVE_ITEM Boost_LIBRARIES "Boost::unit_test_framework")

if(MSVC)
  set(CMAKE_STATIC_LIBRARY_PREFIX "lib")
  set(CMAKE_SHARED_LIBRARY_PREFIX "lib")
  set(CMAKE_IMPORT_LIBRARY_PREFIX "lib")
endif()

string(TIMESTAMP BUILD_YEAR "%Y")

if(WIN32)
  set(ML_USER $ENV{USERNAME})
else()
  execute_process(COMMAND id COMMAND awk -F ")" "{ print $1 }" COMMAND awk -F "(" "{ print $2 }" OUTPUT_VARIABLE ML_USER
    OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()

execute_process(COMMAND git rev-parse --short=14 HEAD WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}  OUTPUT_VARIABLE ML_BUILD_STR OUTPUT_STRIP_TRAILING_WHITESPACE)
