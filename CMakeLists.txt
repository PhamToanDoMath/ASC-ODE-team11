cmake_minimum_required(VERSION 3.20)
project(ASC_ode)

set (CMAKE_CXX_STANDARD 20)


include_directories(src nanoblas/src)

add_subdirectory (nanoblas)

add_subdirectory (mechsystem)

add_executable (test_ode demos/test_ode.cpp)
target_link_libraries (test_ode PUBLIC nanoblas)

add_executable (demo_autodiff demos/demo_autodiff.cpp)
target_link_libraries (demo_autodiff PUBLIC nanoblas)

add_executable (demo_legendre demos/demo_legendre.cpp)

add_executable (demo_pendulum demos/demo_pendulum.cpp)
target_link_libraries (demo_pendulum PUBLIC nanoblas)

add_executable (demo_adaptive demos/demo_adaptive.cpp)
target_link_libraries (demo_adaptive PUBLIC nanoblas)

add_executable (demo_rc demos/demo_rc.cpp)
target_link_libraries (demo_rc PUBLIC nanoblas)

option(ASC_ODE_BUILD_TESTS "Build the Catch2 verification tests" OFF)
if(ASC_ODE_BUILD_TESTS)
  enable_testing()
  find_package(Catch2 3 REQUIRED)
  add_executable(ode_tests demos/test_ode.cpp)
  target_compile_definitions(ode_tests PRIVATE CATCH_CONFIG_MAIN)
  target_link_libraries(ode_tests PRIVATE nanoblas Catch2::Catch2WithMain)
  add_test(NAME ode_tests COMMAND ode_tests)
endif()
