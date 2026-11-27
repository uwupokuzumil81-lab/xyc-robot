cmake_minimum_required(VERSION 3.16)
project(xyc_gazebo NONE)

find_package(ament_cmake REQUIRED)
get_filename_component(XYC_GAZEBO "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/xyc_sim/gazebo" ABSOLUTE)
install(PROGRAMS "${XYC_GAZEBO}/backend/mobile_base.py"
  DESTINATION lib/${PROJECT_NAME}
  RENAME mobile_base_node)
install(PROGRAMS "${XYC_GAZEBO}/record_episode.py"
  DESTINATION lib/${PROJECT_NAME}
  RENAME record_episode)
install(DIRECTORY "${XYC_GAZEBO}/config" "${XYC_GAZEBO}/launch" DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)
install(FILES "${XYC_GAZEBO}/LICENSE" "${XYC_GAZEBO}/NOTICE" DESTINATION share/${PROJECT_NAME})

ament_package()
