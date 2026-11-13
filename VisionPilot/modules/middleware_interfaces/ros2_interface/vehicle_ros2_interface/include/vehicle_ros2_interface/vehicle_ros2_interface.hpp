#ifndef VISIONPILOT_VEHICLE_ROS2_INTERFACE_HPP
#define VISIONPILOT_VEHICLE_ROS2_INTERFACE_HPP

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <mutex>
#include <chrono>
#include <thread>
#include <atomic>
#include <functional>
#include <memory>
#include <deque>
#include <vehicle_interface/vehicle_interface.hpp>

// ── Topics ────────────────────────────────────────────────────────────────────
//
//  Subscribe  /vehicle/speed           Float64   ego speed (m/s)
//
//  Publish    /vehicle/steering_cmd    Float64   tyre angle (rad)
//             /vehicle/throttle_cmd   Float64   acceleration (m/s²)
//
// ─────────────────────────────────────────────────────────────────────────────

class VehicleRos2Interface : public VehicleInterface
{
public:
    VehicleRos2Interface(std::string vehicle_speed_topic, std::string vehicle_steering_topic,
                         std::string vehicle_acceleration_topic);
    ~VehicleRos2Interface() override;

    // Returns the latest ego speed received on /vehicle/speed (m/s).
    // Thread-safe — updated by the ROS2 spin thread via atomic.
    double read() override;
    SimulatorSafetyStatus safety_status() override;
    SimulatorVehicleState vehicle_state(double stamp_s = -1.0) override;
    void write_control(double steering, double acceleration, double speed_cap,
                       double source_stamp_s) override;
    void write_speed_cap(double speed_mps) override;

    // Publish tyre angle (rad) and acceleration (m/s²) to ROS2.
    void write(double steering, double acceleration) override;

private:
    // Inner node — owns all ROS 2 concerns
    class VehicleRos2Node : public rclcpp::Node
    {
    public:
        explicit VehicleRos2Node(std::string vehicle_speed_topic,
                                 std::string vehicle_steering_topic,
                                 std::string vehicle_acceleration_topic,
                                 std::function<void(double)> on_speed,
                                 std::function<void(SimulatorSafetyStatus)> on_safety,
                                 std::function<void(SimulatorVehicleState)> on_state,
                                 const rclcpp::NodeOptions& options);
        ~VehicleRos2Node() = default;

        rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_;
        rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr safety_sub_;
        rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr state_sub_;
        rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr control_pub_;
        rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr steering_pub_;
        rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr throttle_pub_;
        rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr speed_cap_pub_;
    };

    // Separate DDS participant from the high-bandwidth camera context.
    rclcpp::Context::SharedPtr motion_context_;
    std::shared_ptr<VehicleRos2Node> node_;
    rclcpp::executors::SingleThreadedExecutor executor_;
    std::thread spin_thread_;

    // Latest ego speed — written by the ROS2 callback, read by main loop.
    std::atomic<double> speed_{0.0};
    std::mutex safety_mutex_;
    SimulatorSafetyStatus safety_;
    std::chrono::steady_clock::time_point safety_received_;
    std::mutex state_mutex_;
    std::deque<SimulatorVehicleState> states_;
    std::chrono::steady_clock::time_point state_received_;
    uint64_t control_sequence_ = 0;
};

#endif //VISIONPILOT_VEHICLE_ROS2_INTERFACE_HPP
