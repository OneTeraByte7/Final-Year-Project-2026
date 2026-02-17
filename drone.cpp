#include "Drone.h"
include <cmath>
#include<algorithm>

Drone::Drone(int id, const Eigen::Vector3d& initial_pos)
    : id_(id),
      max_velocity_(5.0),
      max_acceleration_(2.0),
      communication_range_(50.0),
      sensing_range_(30.0),
      learning_rate_(0.01),
      base_power_consumption_(0.5),
      movement_power_factor_(0.1),
      communication_power_factor_(0.05)
{
    state_.position = initial_pos;
    state_.velocity = Eigen::Vector3d::Zero();
    state_.acceleration = Eigen::Vector3d::Zero();
    state_.yaw = 0.0;
    state_.pitch = 0.0;
    state_.roll = 0.0;
    state_.battery_level = 100.0;
    state_.energy_state = EnergyState::HIGH;
    state_.current_role = DroneRole::WORKER;
    state_.fitness_score = 0.0;
    state_.last_update = std::chrono::steady_clock::now();
}
