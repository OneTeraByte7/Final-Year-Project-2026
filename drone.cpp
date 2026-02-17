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

void Drone::updatePosition(double dt) {
    // Velocity Verlet integration for smoother motion
    Eigen::Vector3d new_position = state_.position + 
                                   state_.velocity * dt + 
                                   0.5 * state_.acceleration * dt * dt;
    
    Eigen::Vector3d new_velocity = state_.velocity + state_.acceleration * dt;
    
    // Clamp velocity to max
    if (new_velocity.norm() > max_velocity_) {
        new_velocity = new_velocity.normalized() * max_velocity_;
    }
    
    state_.position = new_position;
    state_.velocity = new_velocity;
    
    // Update orientation based on velocity direction
    if (state_.velocity.norm() > 0.1) {
        state_.yaw = std::atan2(state_.velocity.y(), state_.velocity.x());
        state_.pitch = std::atan2(state_.velocity.z(), 
                                  std::sqrt(state_.velocity.x() * state_.velocity.x() + 
                                           state_.velocity.y() * state_.velocity.y()));
    }
    
    state_.last_update = std::chrono::steady_clock::now();
    recordState();
}

void Drone::setTargetVelocity(const Eigen::Vector3d& target_vel) {
    // Calculate required acceleration
    Eigen::Vector3d desired_vel = target_vel;
    if (desired_vel.norm() > max_velocity_) {
        desired_vel = desired_vel.normalized() * max_velocity_;
    }
    
    state_.acceleration = (desired_vel - state_.velocity) / 0.1; // 0.1s response time
    
    // Clamp acceleration
    if (state_.acceleration.norm() > max_acceleration_) {
        state_.acceleration = state_.acceleration.normalized() * max_acceleration_;
    }
}