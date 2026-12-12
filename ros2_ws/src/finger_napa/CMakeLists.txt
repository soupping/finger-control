cmake_minimum_required(VERSION 3.16)
project(finger_napa)

if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
  set(CMAKE_C_STANDARD_REQUIRED ON)
endif()
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(apriltag_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Threads REQUIRED)

set(NAPA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/napa)
add_library(napa STATIC ${NAPA_DIR}/napa_core.c)
target_include_directories(napa PUBLIC ${NAPA_DIR})
target_compile_options(napa PRIVATE
  $<$<CONFIG:Release>:-O3>
  -fno-wrapv -ffp-contract=off)
target_link_libraries(napa PRIVATE m ${CMAKE_THREAD_LIBS_INIT})

add_executable(napa_detector_node src/napa_detector_node.cpp)
target_link_libraries(napa_detector_node napa)
ament_target_dependencies(napa_detector_node
  rclcpp sensor_msgs apriltag_msgs std_msgs)

install(TARGETS napa_detector_node DESTINATION lib/${PROJECT_NAME})

ament_package()
