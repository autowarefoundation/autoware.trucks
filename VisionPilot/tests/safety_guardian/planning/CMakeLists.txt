find_package(OpenCV REQUIRED)

add_executable(test_lateral_conventions test_lateral_conventions.cpp)
target_link_libraries(test_lateral_conventions PRIVATE planning fusion ${OpenCV_LIBS})
add_test(NAME lateral_conventions COMMAND test_lateral_conventions)

add_executable(test_reference_path test_reference_path.cpp)
target_link_libraries(test_reference_path PRIVATE planning fusion ${OpenCV_LIBS})
add_test(NAME reference_path COMMAND test_reference_path)

add_executable(test_heading_chord test_heading_chord.cpp)
target_link_libraries(test_heading_chord PRIVATE planning fusion ${OpenCV_LIBS})
add_test(NAME heading_chord COMMAND test_heading_chord)

add_executable(test_path_consensus test_path_consensus.cpp)
target_link_libraries(test_path_consensus PRIVATE fusion ${OpenCV_LIBS})
add_test(NAME path_consensus COMMAND test_path_consensus
    ${CMAKE_CURRENT_SOURCE_DIR}/recorded_path_consensus.json)

add_executable(test_path_retention test_path_retention.cpp)
target_link_libraries(test_path_retention PRIVATE fusion ${OpenCV_LIBS})
add_test(NAME path_retention COMMAND test_path_retention)

add_executable(test_retention_chain test_retention_chain.cpp)
target_link_libraries(test_retention_chain PRIVATE planning fusion ${OpenCV_LIBS})
add_test(NAME retention_chain COMMAND test_retention_chain)

add_executable(test_longitudinal_free_accel test_longitudinal_free_accel.cpp)
target_link_libraries(test_longitudinal_free_accel PRIVATE planning)
add_test(NAME longitudinal_free_accel COMMAND test_longitudinal_free_accel)

add_executable(test_curve_preview test_curve_preview.cpp)
target_link_libraries(test_curve_preview PRIVATE planning)
add_test(NAME curve_preview COMMAND test_curve_preview)

add_executable(test_steer_assist test_steer_assist.cpp)
target_link_libraries(test_steer_assist PRIVATE planning)
add_test(NAME steer_assist COMMAND test_steer_assist)

add_executable(test_truck_safety test_truck_safety.cpp)
target_link_libraries(test_truck_safety PRIVATE planning)
add_test(NAME truck_safety COMMAND test_truck_safety)

add_executable(test_truck_config test_truck_config.cpp)
target_link_libraries(test_truck_config PRIVATE config)
add_test(NAME truck_config COMMAND test_truck_config
    ${CMAKE_SOURCE_DIR}/config/vision_pilot_carla_truck.conf)

if(ENABLE_ROS2_INTERFACE)
    find_package(rclcpp REQUIRED)
    find_package(std_msgs REQUIRED)
    add_executable(test_truck_telemetry_ros test_truck_telemetry_ros.cpp)
    target_link_libraries(test_truck_telemetry_ros PRIVATE vehicle_ros2_interface)
    add_test(NAME truck_telemetry_ros COMMAND test_truck_telemetry_ros)
    set_tests_properties(truck_telemetry_ros PROPERTIES
        ENVIRONMENT "ROS_DOMAIN_ID=74;FASTDDS_BUILTIN_TRANSPORTS=UDPv4")
endif()

add_executable(test_planning
        test_planning.cpp
)

#add_executable(test_longitudinal_planning
#        test_longitudinal_planning.cpp
#)
#
#add_executable(test_lateral_planning
#        test_lateral_planning.cpp
#)

target_link_libraries(test_planning
        PRIVATE
        planning
        ${OpenCV_LIBS}
)

#target_link_libraries(test_longitudinal_planning
#        PRIVATE
#            planning
#            ${OpenCV_LIBS}
#)
#
#target_link_libraries(test_lateral_planning
#        PRIVATE
#        planning
#        ${OpenCV_LIBS}
#)
