#
#  CMakeLists.txt
#  snicholls-core
#
#  Copyright 2010-2026 Saxon Herschel Nicholls
#
#  The CTest check.vcpkg builds this against snicholls-core as vcpkg installs it from the working tree: the
#  installed package stands alone.

cmake_minimum_required(VERSION 3.20)
project(snicholls_core_vcpkg_consumer CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(snicholls_core CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE snicholls::core)
