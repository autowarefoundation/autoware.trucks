#include <vehicle_ros2_interface/vehicle_ros2_interface.hpp>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

template<class Predicate> void wait_for(Predicate predicate)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!predicate()) {
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("Timed out waiting for safety telemetry");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    int result = 0;
    try {
        VehicleRos2Interface vehicle("/test/speed", "/test/steering", "/test/acceleration");
        auto node = std::make_shared<rclcpp::Node>("truck_telemetry_test");
        auto pub = node->create_publisher<std_msgs::msg::Float64MultiArray>(
            "/vehicle/truck_safety", rclcpp::QoS(1).reliable());
        wait_for([&] { return pub->get_subscription_count() > 0; });
        std_msgs::msg::Float64MultiArray message;
        message.data = {12.0, 0.0, 0.0, -1.0, 10.0, 0.02};
        pub->publish(message);
        wait_for([&] { return vehicle.safety_status().valid; });
        if (vehicle.safety_status().clearance_m != 12.0)
            throw std::runtime_error("Clearance payload corrupted");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        pub->publish(message); // A repeated simulator frame must not refresh age.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (vehicle.safety_status().age_s < 0.20)
            throw std::runtime_error("Repeated frame incorrectly refreshed telemetry age");
        message.data = {12.0};
        pub->publish(message);
        wait_for([&] { return !vehicle.safety_status().valid; });
        message.data = {5.0, 0.01, 0.02, 0.5, 11.0, 0.01};
        pub->publish(message);
        wait_for([&] { return vehicle.safety_status().valid; });
        if (vehicle.safety_status().collision_age_s != 0.5)
            throw std::runtime_error("Collision cooldown payload corrupted");
        auto state_pub = node->create_publisher<std_msgs::msg::Float64MultiArray>(
            "/vehicle/truck_state", rclcpp::QoS(100).reliable());
        wait_for([&] { return state_pub->get_subscription_count() > 0; });
        auto send_state = [&](double stamp, double x) {
            std_msgs::msg::Float64MultiArray state;
            state.data = {1,stamp,stamp*10,x,0,0,1,0,0,4.4,6.1,0,0};
            state_pub->publish(state);
            wait_for([&] { return vehicle.vehicle_state().pose.stamp_s == stamp; });
        };
        send_state(20.0543670113664,0);
        if (vehicle.vehicle_state(20.354367011).pose.valid)
            throw std::runtime_error("Unsupported future pose accepted before matching state arrived");
        send_state(20.3543670113664,.3);
        if (!vehicle.vehicle_state(20.354367011).pose.valid)
            throw std::runtime_error("Nanosecond image stamp rejected despite matching physics frame");
        send_state(20.4543670113664,.4);
        const auto matched=vehicle.vehicle_state(20.4043670113664);
        if (!matched.pose.valid || std::abs(matched.pose.x_m-.35)>1e-6)
            throw std::runtime_error("Late acquisition-pose lookup failed to interpolate matching state");
        send_state(20.9543670113664,.9);
        if (vehicle.vehicle_state(20.7043670113664).pose.valid)
            throw std::runtime_error("Large telemetry hole incorrectly interpolated");
        // A delayed/replayed state cannot move the current pose backwards or
        // refresh its age. Preserve history even with latest-only DDS reception.
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        std_msgs::msg::Float64MultiArray replay;
        replay.data = {1,20.4543670113664,204,-99,0,0,1,0,0,4.4,6.1,0,0};
        state_pub->publish(replay);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        if (vehicle.vehicle_state().pose.stamp_s != 20.9543670113664
            || vehicle.vehicle_state().age_s < .15)
            throw std::runtime_error("Delayed motion replay refreshed current state");
        send_state(21.0543670113664,1.0);
        if (!vehicle.vehicle_state(20.4043670113664).pose.valid)
            throw std::runtime_error("Latest-only delivery erased acquisition history");
        std_msgs::msg::Float64MultiArray malformed;
        malformed.data = {1,21.1543670113664};
        state_pub->publish(malformed);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        if (vehicle.vehicle_state().pose.stamp_s != 21.0543670113664)
            throw std::runtime_error("Malformed motion sample replaced valid pose");
        std::cout << "ROS telemetry freshness, duplicate and malformed payload checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; result = 1;
    }
    rclcpp::shutdown();
    return result;
}
