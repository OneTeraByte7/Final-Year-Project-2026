#ifndef DRONE_H
#define DRONE_H

#include <vector>
#include<memory>
#include<chrono>
#include<Eigen/Dense>

enum class DroneRole {
    LEADER,
    SCOUT,
    WORKER,
    RELAY,
    STANDBY
};

enum class EnergyState {
    CRITICAL,        // < 20%
    LOW,             // 20-40%
    MODERATE,        // 40-70%
    HIGH             // > 70%
};

struct DroneState {
    Eigen::Vector3d position;
    Eigen::Vector3d velocity;
    Eigen::Vector3d acceleration;
    
    double yaw;
    double pitch;
    double roll;
    
    double battery_level;
    EnergyState energy_state;
    DroneRole current_role;
    
    // Novel: Fitness score for adaptive role switching
    double fitness_score;
    
    // Novel: Predictive trajectory for collision avoidance
    std::vector<Eigen::Vector3d> predicted_path;
    
    // Communication quality metrics
    std::vector<int> neighbor_ids;
    std::vector<double> signal_strength;
    
    std::chrono::steady_clock::time_point last_update;
};

class Drone {
private:
    int id_;
    DroneState state_;
    
    // Novel: Historical state for learning
    std::vector<DroneState> state_history_;
    static constexpr size_t MAX_HISTORY = 100;
    
    // Physical parameters
    double max_velocity_;
    double max_acceleration_;
    double communication_range_;
    double sensing_range_;
    
    // Novel: Adaptive learning rate for behavior adjustment
    double learning_rate_;
    
    // Novel: Energy consumption model
    double base_power_consumption_;
    double movement_power_factor_;
    double communication_power_factor_;
    
public:
    Drone(int id, const Eigen::Vector3d& initial_pos);
    
    // Core movement functions
    void updatePosition(double dt);
    void setTargetVelocity(const Eigen::Vector3d& target_vel);
    
    // Novel: Adaptive role assignment based on fitness
    void updateRole(const std::vector<std::shared_ptr<Drone>>& swarm);
    double calculateFitness(const std::vector<std::shared_ptr<Drone>>& swarm);
    
    // Novel: Predictive trajectory generation
    void generatePredictedPath(double time_horizon, double dt);
    
    // Energy management
    void updateBatteryLevel(double dt);
    EnergyState getEnergyState() const;
    bool needsRecharge() const;
    
    // Communication
    std::vector<int> getNeighbors(const std::vector<std::shared_ptr<Drone>>& swarm);
    void updateSignalStrength(const std::vector<std::shared_ptr<Drone>>& swarm);
    
    // Getters
    int getId() const { return id_; }
    const DroneState& getState() const { return state_; }
    DroneRole getRole() const { return state_.current_role; }
    const Eigen::Vector3d& getPosition() const { return state_.position; }
    const Eigen::Vector3d& getVelocity() const { return state_.velocity; }
    
    // Setters
    void setRole(DroneRole role) { state_.current_role = role; }
    void setPosition(const Eigen::Vector3d& pos) { state_.position = pos; }
    
    // State history for ML training
    const std::vector<DroneState>& getStateHistory() const { return state_history_; }
    void recordState();
};


#endif

