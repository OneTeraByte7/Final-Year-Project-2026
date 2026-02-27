#include "Drone.h"
#include <cmath>
#include <algorithm>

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

// Novel: Fitness-based role assignment
double Drone::calculateFitness(const std::vector<std::shared_ptr<Drone>>& swarm) {
    double fitness = 0.0;
    
    // Component 1: Energy level (30% weight)
    fitness += 0.3 * (state_.battery_level / 100.0);
    
    // Component 2: Centrality in local neighborhood (25% weight)
    Eigen::Vector3d local_centroid = Eigen::Vector3d::Zero();
    int neighbor_count = 0;
    
    for (const auto& other : swarm) {
        if (other->getId() == id_) continue;
        
        double dist = (other->getPosition() - state_.position).norm();
        if (dist < communication_range_) {
            local_centroid += other->getPosition();
            neighbor_count++;
        }
    }
    
    if (neighbor_count > 0) {
        local_centroid /= neighbor_count;
        double centrality = 1.0 / (1.0 + (local_centroid - state_.position).norm());
        fitness += 0.25 * centrality;
    }
    
    // Component 3: Communication quality (20% weight)
    double avg_signal = 0.0;
    for (double signal : state_.signal_strength) {
        avg_signal += signal;
    }
    if (!state_.signal_strength.empty()) {
        avg_signal /= state_.signal_strength.size();
        fitness += 0.2 * avg_signal;
    }
    
    // Component 4: Velocity stability (15% weight)
    double velocity_factor = std::exp(-state_.velocity.norm() / max_velocity_);
    fitness += 0.15 * velocity_factor;
    
    // Component 5: Historical performance (10% weight)
    if (!state_history_.empty()) {
        double avg_historical_fitness = 0.0;
        int count = std::min((size_t)10, state_history_.size());
        for (int i = 0; i < count; i++) {
            avg_historical_fitness += state_history_[state_history_.size() - 1 - i].fitness_score;
        }
        fitness += 0.1 * (avg_historical_fitness / count);
    }
    
    state_.fitness_score = fitness;
    return fitness;
}

void Drone::updateRole(const std::vector<std::shared_ptr<Drone>>& swarm) {
    double fitness = calculateFitness(swarm);
    
    // Novel: Adaptive role switching based on fitness thresholds
    if (state_.energy_state == EnergyState::CRITICAL) {
        state_.current_role = DroneRole::STANDBY;
    } else if (state_.energy_state == EnergyState::LOW) {
        // Low energy drones become relays or scouts (less energy intensive)
        if (fitness > 0.6) {
            state_.current_role = DroneRole::RELAY;
        } else {
            state_.current_role = DroneRole::STANDBY;
        }
    } else {
        // High fitness drones become leaders
        if (fitness > 0.75) {
            state_.current_role = DroneRole::LEADER;
        } else if (fitness > 0.5) {
            state_.current_role = DroneRole::WORKER;
        } else {
            state_.current_role = DroneRole::SCOUT;
        }
    }
}

// Novel: Predictive trajectory generation
void Drone::generatePredictedPath(double time_horizon, double dt) {
    state_.predicted_path.clear();
    
    Eigen::Vector3d pred_pos = state_.position;
    Eigen::Vector3d pred_vel = state_.velocity;
    Eigen::Vector3d pred_acc = state_.acceleration;
    
    int steps = static_cast<int>(time_horizon / dt);
    
    for (int i = 0; i < steps; i++) {
        // Assume constant acceleration model (can be improved with ML prediction)
        pred_pos = pred_pos + pred_vel * dt + 0.5 * pred_acc * dt * dt;
        pred_vel = pred_vel + pred_acc * dt;
        
        // Clamp predicted velocity
        if (pred_vel.norm() > max_velocity_) {
            pred_vel = pred_vel.normalized() * max_velocity_;
        }
        
        state_.predicted_path.push_back(pred_pos);
    }
}

void Drone::updateBatteryLevel(double dt) {
    // Base consumption
    double consumption = base_power_consumption_ * dt;
    
    // Movement consumption (proportional to velocity squared)
    consumption += movement_power_factor_ * state_.velocity.squaredNorm() * dt;
    
    // Communication consumption (proportional to number of neighbors)
    consumption += communication_power_factor_ * state_.neighbor_ids.size() * dt;
    
    state_.battery_level = std::max(0.0, state_.battery_level - consumption);
    
    // Update energy state
    if (state_.battery_level < 20.0) {
        state_.energy_state = EnergyState::CRITICAL;
    } else if (state_.battery_level < 40.0) {
        state_.energy_state = EnergyState::LOW;
    } else if (state_.battery_level < 70.0) {
        state_.energy_state = EnergyState::MODERATE;
    } else {
        state_.energy_state = EnergyState::HIGH;
    }
}

EnergyState Drone::getEnergyState() const {
    return state_.energy_state;
}

bool Drone::needsRecharge() const {
    return state_.battery_level < 25.0;
}

std::vector<int> Drone::getNeighbors(const std::vector<std::shared_ptr<Drone>>& swarm) {
    std::vector<int> neighbors;
    
    for (const auto& other : swarm) {
        if (other->getId() == id_) continue;
        
        double dist = (other->getPosition() - state_.position).norm();
        if (dist < communication_range_) {
            neighbors.push_back(other->getId());
        }
    }
    
    state_.neighbor_ids = neighbors;
    return neighbors;
}

void Drone::updateSignalStrength(const std::vector<std::shared_ptr<Drone>>& swarm) {
    state_.signal_strength.clear();
    
    for (int neighbor_id : state_.neighbor_ids) {
        for (const auto& drone : swarm) {
            if (drone->getId() == neighbor_id) {
                double dist = (drone->getPosition() - state_.position).norm();
                // Signal strength decreases with distance (inverse square law)
                double strength = 1.0 / (1.0 + (dist / communication_range_) * (dist / communication_range_));
                state_.signal_strength.push_back(strength);
                break;
            }
        }
    }
}

void Drone::recordState() {
    state_history_.push_back(state_);
    
    // Keep only last MAX_HISTORY states
    if (state_history_.size() > MAX_HISTORY) {
        state_history_.erase(state_history_.begin());
    }
}