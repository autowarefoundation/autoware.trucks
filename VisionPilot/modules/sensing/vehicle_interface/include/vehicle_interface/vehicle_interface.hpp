#ifndef VISIONPILOT_VEHICLE_INTERFACE_HPP
#define VISIONPILOT_VEHICLE_INTERFACE_HPP

#include <limits>
#include <common/reference_path.hpp>

struct SimulatorVehicleState {
    visionpilot::Pose2D pose;
    double speed_mps = 0.0, yaw_rate_radps = 0.0, steering_rad = 0.0;
    double wheelbase_m = 5.8, rear_axle_offset_m = 6.8;
    double age_s = std::numeric_limits<double>::infinity();
};

struct SimulatorSafetyStatus {
    bool valid = false;
    double clearance_m = 0.0, pitch_rad = 0.0, roll_rad = 0.0;
    double collision_age_s = -1.0;
    double age_s = std::numeric_limits<double>::infinity();
};


class VehicleInterface
{
public:
    VehicleInterface() = default;
    virtual ~VehicleInterface() = default;

    // Read vehicle speed via CAN frame
    virtual double read() = 0;
    virtual SimulatorSafetyStatus safety_status() { return {}; }
    virtual SimulatorVehicleState vehicle_state(double stamp_s = -1.0) { return {}; }
    virtual void write_speed_cap(double speed_mps) {}

    // Road-wheel steering [rad], positive = left; acceleration [m/s^2].
    // Vehicle adapters convert this convention to the actuator convention.
    virtual void write(double steering, double acceleration) = 0;
    virtual void write_control(double steering, double acceleration, double speed_cap,
                               double source_stamp_s)
    {
        write_speed_cap(speed_cap);
        write(steering, acceleration);
    }
};


#endif //VISIONPILOT_VEHICLE_INTERFACE_HPP
