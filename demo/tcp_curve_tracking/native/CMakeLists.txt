cmake_minimum_required(VERSION 3.18)
project(tcp_no_collision LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
if(NOT EXISTS "${PDQSORT_INCLUDE_DIR}/pdqsort.h")
    message(FATAL_ERROR "Set PDQSORT_INCLUDE_DIR to the dependency used to build VAMP")
endif()
get_filename_component(REPO "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
nanobind_add_module(_tcp_no_collision NB_STATIC NOMINSIZE module.cc trajectory.cc waist.cc)
target_include_directories(_tcp_no_collision PRIVATE
    "${REPO}/vamp/src/impl" "${PDQSORT_INCLUDE_DIR}"
    "${REPO}/robot_artifacts/psi_r1/trajectory_18dof/include"
    "${REPO}/robot_artifacts/psi_r1/waist_18dof/include")
target_link_libraries(_tcp_no_collision PRIVATE Eigen3::Eigen)
target_compile_options(_tcp_no_collision PRIVATE -O3 -fno-strict-aliasing -Wno-c++11-narrowing)
