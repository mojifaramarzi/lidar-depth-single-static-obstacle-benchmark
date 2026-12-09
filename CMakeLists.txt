cmake_minimum_required(VERSION 3.8)
project(fusion_static)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_sensor_msgs REQUIRED)
find_package(PCL REQUIRED COMPONENTS common features filters segmentation search kdtree)

# ── CSF (Cloth Simulation Filter) ─────────────────────────────────────────
# کتابخانه CSF باید جداگانه نصب شده باشد (https://github.com/jianzhuozheng/CSF)
# مسیر زیر را متناسب با نصب خود تنظیم کنید:
find_library(CSF_LIB NAMES CSF libCSF
  PATHS /usr/local/lib ${CMAKE_INSTALL_PREFIX}/lib /usr/lib
)
if(NOT CSF_LIB)
  message(FATAL_ERROR "CSF library not found! Install CSF first.")
endif()

set(DEPS rclcpp sensor_msgs std_msgs geometry_msgs visualization_msgs pcl_conversions tf2_ros tf2_sensor_msgs)

add_executable(ground_segmentation_node
  src/ground_segmentation_ros.cpp src/ground_segmentation.cpp)

add_executable(ground_segmentation_fusion_node
  src/ground_segmentation_fusion_ros.cpp
  src/ground_segmentation.cpp
  src/obstacle_detection.cpp)

add_executable(obstacle_detection_node
  src/obstacle_detection_node.cpp src/obstacle_detection.cpp)

add_executable(evaluation_node
  src/evaluation_node.cpp)

foreach(t ground_segmentation_node ground_segmentation_fusion_node obstacle_detection_node evaluation_node)
  target_include_directories(${t} PUBLIC include ${PCL_INCLUDE_DIRS})
  target_link_libraries(${t} ${PCL_LIBRARIES} ${CSF_LIB})
  ament_target_dependencies(${t} ${DEPS})
  target_compile_features(${t} PUBLIC cxx_std_17)
endforeach()

install(TARGETS
  ground_segmentation_node
  ground_segmentation_fusion_node
  obstacle_detection_node
  evaluation_node
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME})

ament_package()
