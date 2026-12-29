cmake_minimum_required(VERSION 3.8)
project(dual_arm_msgs)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/GraspCandidate.msg"
  "msg/GraspCandidateArray.msg"
  "msg/TaskState.msg"
  "srv/Allocate.srv"
  "action/Handover.action"
  DEPENDENCIES geometry_msgs std_msgs
)

ament_package()
