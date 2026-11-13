#include <string>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vehicle_ros2_interface/vehicle_ros2_interface.hpp>

namespace {
rclcpp::Context::SharedPtr make_motion_context()
{
    auto parent = rclcpp::contexts::get_global_default_context();
    if (!parent->is_valid())
        throw std::runtime_error("ROS 2 must be initialized before vehicle interface");
    auto options = parent->get_init_options();
    options.set_domain_id(parent->get_domain_id());
    auto context = std::make_shared<rclcpp::Context>();
    context->init(0, nullptr, options);
    return context;
}

rclcpp::ExecutorOptions motion_executor_options(const rclcpp::Context::SharedPtr& context)
{
    rclcpp::ExecutorOptions options;
    options.context = context;
    return options;
}
} // namespace

// ── VehicleRos2Node ───────────────────────────────────────────────────────────

VehicleRos2Interface::VehicleRos2Node::VehicleRos2Node(
    std::string vehicle_speed_topic, std::string vehicle_steering_topic,
    std::string vehicle_acceleration_topic,
    std::function<void(double)> on_speed,
    std::function<void(SimulatorSafetyStatus)> on_safety,
    std::function<void(SimulatorVehicleState)> on_state,
    const rclcpp::NodeOptions& options) : rclcpp::Node("VehicleRos2Node", options)
{
    // Match the reliable CARLA speed publisher.  This is particularly important
    // across the host/container Fast DDS boundary: a best-effort reader could be
    // discovered while never receiving the nonzero ego-speed samples required by
    // the lateral planner.
    auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();

    sub_ = create_subscription<std_msgs::msg::Float64>(
        vehicle_speed_topic, qos,
        [this, on_speed](const std_msgs::msg::Float64::SharedPtr msg)
        {
            on_speed(msg->data);
            RCLCPP_INFO_THROTTLE(
                get_logger(), *get_clock(), 1000,
                "Speed callback: %.3f m/s", msg->data);
        });

    // Payload: [clearance_m, pitch_rad, roll_rad, collision_age_s,
    //           simulation_timestamp_s, acquisition_age_s].
    safety_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
        "/vehicle/truck_safety", qos,
        [on_safety, previous_stamp = std::make_shared<double>(-1.0)](
            const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
            const auto& d = msg->data;
            if (d.size() != 6 || !std::all_of(d.begin(), d.end(),
                    [](double value) { return std::isfinite(value); })
                || d[0] < 0.0 || d[3] < -1.0 || d[5] < 0.0) {
                on_safety({});
                return;
            }
            // Repeated snapshots must not keep a stalled simulator fresh.
            if (d[4] == *previous_stamp) return;
            *previous_stamp = d[4];
            on_safety({true, d[0], d[1], d[2], d[3], d[5]});
        });

    // Consume the newest motion sample. Acquisition-time interpolation history
    // lives in states_ below; a DDS backlog must not delay current pose updates.
    state_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
        "/vehicle/truck_state", qos,
        [this, on_state](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
            const auto& d = msg->data;
            if (d.size() != 13 || d[0] != 1.0
                || !std::all_of(d.begin(), d.end(), [](double v) { return std::isfinite(v); })
                || d[9] < 2.0 || d[9] > 12.0 || d[10] < 2.0 || d[10] > 15.0) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                    "[TruckMotionRx] invalid motion payload rejected (size=%zu)", d.size());
                return;
            }
            SimulatorVehicleState state;
            state.pose = {true, d[1], d[3], d[4], d[5]};
            state.speed_mps = d[6]; state.yaw_rate_radps = d[7]; state.steering_rad = d[8];
            state.wheelbase_m = d[9]; state.rear_axle_offset_m = d[10]; state.age_s = 0.0;
            on_state(state);
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "[TruckMotionRx] frame=%.0f stamp=%.6f speed=%.3f (latest sample, depth=1)",
                d[2], d[1], d[6]);
        });
    auto cmd_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();

    steering_pub_ = create_publisher<std_msgs::msg::Float64>(vehicle_steering_topic, cmd_qos);
    throttle_pub_ = create_publisher<std_msgs::msg::Float64>(vehicle_acceleration_topic, cmd_qos);
    speed_cap_pub_ = create_publisher<std_msgs::msg::Float64>("/vehicle/speed_cap_cmd", cmd_qos);
    control_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/vehicle/truck_control_cmd", cmd_qos);

    RCLCPP_INFO(get_logger(), "VehicleRos2Interface ready");
    RCLCPP_INFO(get_logger(), "  sub  %s (RELIABLE, depth=1)",
                vehicle_speed_topic.c_str());
    RCLCPP_INFO(get_logger(), "  pub  /vehicle/steering_cmd");
    RCLCPP_INFO(get_logger(), "  pub  /vehicle/throttle_cmd");
}

// ── VehicleRos2Interface ──────────────────────────────────────────────────────

VehicleRos2Interface::VehicleRos2Interface(std::string vehicle_speed_topic, std::string vehicle_steering_topic,
                                           std::string vehicle_acceleration_topic)
    : motion_context_(make_motion_context()),
      executor_(motion_executor_options(motion_context_))
{
    node_ = std::make_shared < VehicleRos2Node > (vehicle_speed_topic,
        vehicle_steering_topic,
        vehicle_acceleration_topic,
        [this](double speed) { speed_.store(speed, std::memory_order_relaxed); },
        [this](SimulatorSafetyStatus status) {
            std::lock_guard<std::mutex> lock(safety_mutex_);
            safety_ = status;
            safety_received_ = std::chrono::steady_clock::now();
        },
        [this](SimulatorVehicleState state) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (!states_.empty() && state.pose.stamp_s <= states_.back().pose.stamp_s) {
                if (state.pose.stamp_s > states_.back().pose.stamp_s - 1.0) return;
                states_.clear(); // New simulation episode.
            }
            states_.push_back(state);
            while (states_.size() > 200) states_.pop_front();
            state_received_ = std::chrono::steady_clock::now();
        }, rclcpp::NodeOptions().context(motion_context_));

    RCLCPP_INFO(node_->get_logger(), "[TruckMotionRx] isolated vehicle context, domain=%zu",
                motion_context_->get_domain_id());

    executor_.add_node(node_);
    spin_thread_ = std::thread([this]() { executor_.spin(); });
}

VehicleRos2Interface::~VehicleRos2Interface()
{
    executor_.cancel();
    if (spin_thread_.joinable()) spin_thread_.join();
    node_.reset();
    motion_context_->shutdown("VehicleRos2Interface destroyed");
}

// ── VehicleInterface implementation ──────────────────────────────────────────

double VehicleRos2Interface::read()
{
    return speed_.load(std::memory_order_relaxed);
}

SimulatorSafetyStatus VehicleRos2Interface::safety_status()
{
    std::lock_guard<std::mutex> lock(safety_mutex_);
    auto status = safety_;
    if (status.valid) status.age_s += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - safety_received_).count();
    return status;
}

SimulatorVehicleState VehicleRos2Interface::vehicle_state(double stamp_s)
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (states_.empty()) return {};
    auto result = states_.back();
    result.age_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - state_received_).count();
    if (stamp_s < 0.0) return result;
    auto upper = std::lower_bound(states_.begin(), states_.end(), stamp_s,
        [](const auto& state, double stamp) { return state.pose.stamp_s < stamp; });
    // ROS image headers truncate the CARLA double timestamp to nanoseconds.
    // Match an existing frame before applying interpolation gap limits.
    constexpr double stamp_tolerance_s = 1e-6;
    if (upper != states_.end() && std::abs(upper->pose.stamp_s-stamp_s) <= stamp_tolerance_s) {
        result = *upper;
    } else if (upper != states_.begin()
               && std::abs((upper-1)->pose.stamp_s-stamp_s) <= stamp_tolerance_s) {
        result = *(upper-1);
    } else if (upper == states_.end()) {
        if (stamp_s - result.pose.stamp_s > 0.12) return {};
        const double dt = stamp_s-result.pose.stamp_s;
        result.pose.x_m += result.speed_mps*std::cos(result.pose.yaw_rad)*dt;
        result.pose.y_m += result.speed_mps*std::sin(result.pose.yaw_rad)*dt;
        result.pose.yaw_rad += result.yaw_rate_radps*dt;
    } else if (upper == states_.begin()) {
        if (std::abs(upper->pose.stamp_s-stamp_s) > 0.02) return {};
        result = *upper;
    } else {
        const auto& lo = *(upper-1);
        const double duration = upper->pose.stamp_s-lo.pose.stamp_s;
        if (duration > 0.25 || duration <= 0.0) return {};
        const double t = (stamp_s-lo.pose.stamp_s)/duration;
        result = lo;
        result.pose.x_m += t*(upper->pose.x_m-lo.pose.x_m);
        result.pose.y_m += t*(upper->pose.y_m-lo.pose.y_m);
        result.pose.yaw_rad += t*visionpilot::wrap_angle(upper->pose.yaw_rad-lo.pose.yaw_rad);
        result.speed_mps += t*(upper->speed_mps-lo.speed_mps);
    }
    result.pose.stamp_s = stamp_s;
    result.age_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - state_received_).count();
    return result;
}

void VehicleRos2Interface::write(const double steering, const double acceleration)
{
    std_msgs::msg::Float64 steer_msg;
    steer_msg.data = steering;
    node_->steering_pub_->publish(steer_msg);

    std_msgs::msg::Float64 throttle_msg;
    throttle_msg.data = acceleration;
    node_->throttle_pub_->publish(throttle_msg);
}

void VehicleRos2Interface::write_speed_cap(double speed_mps)
{
    std_msgs::msg::Float64 msg;
    msg.data = speed_mps;
    node_->speed_cap_pub_->publish(msg);
}

void VehicleRos2Interface::write_control(double steering, double acceleration,
                                       double speed_cap, double source_stamp_s)
{
    std_msgs::msg::Float64MultiArray msg;
    msg.data = {1.0, static_cast<double>(++control_sequence_), source_stamp_s,
                steering, acceleration, speed_cap};
    node_->control_pub_->publish(msg);
}
