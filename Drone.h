#ifndef DRONE_H
#define DRONE_H

#include "Vec3D.h"
#include <vector>
#include <string>
#include <cmath>

// ============================================================
// DAMES: Dynamic Adaptive Multi-tier Evolutionary Swarm
// Drone.h — Individual drone state, roles, and behaviors
// Compatible with Dev-C++ (no external libraries needed)
// ============================================================

// Novel: 5 distinct roles based on fitness score
enum DroneRole {
    LEADER  = 0,   // Coordinates sub-swarm
    SCOUT   = 1,   // Explores unknown areas
    WORKER  = 2,   // Executes primary task
    RELAY   = 3,   // Communication bridge
    STANDBY = 4    // Energy conservation mode
};

// Energy state for battery management decisions
enum EnergyState {
    CRITICAL = 0,   // < 20%  -> STANDBY
    LOW      = 1,   // 20-40% -> RELAY
    MODERATE = 2,   // 40-70% -> WORKER/SCOUT
    HIGH     = 3    // > 70%  -> Any role
};

// ============================================================
// Full runtime state of a single drone
// ============================================================
struct DroneState {
    Vec3D position;
    Vec3D velocity;
    Vec3D acceleration;

    double yaw;    // Heading angle (radians)
    double pitch;
    double roll;

    double      battery_level;   // 0.0 - 100.0 %
    EnergyState energy_state;
    DroneRole   current_role;

    double fitness_score;              // 0.0 - 1.0 (drives role switching)
    std::vector<Vec3D> predicted_path; // Future positions for collision avoidance

    std::vector<int>    neighbor_ids;
    std::vector<double> signal_strength;
};

// Compact record stored in history for ML data export
struct StateRecord {
    double px, py, pz;    // position
    double vx, vy, vz;    // velocity
    double battery;
    double fitness;
    int    role;
};

// ============================================================
// Drone Class
// ============================================================
class Drone {
private:
    int        id_;
    DroneState state_;

    static const int MAX_HISTORY = 100;
    std::vector<StateRecord> history_;

    // Physical limits
    double max_velocity_;        // 5.0 m/s
    double max_acceleration_;    // 2.0 m/s^2
    double communication_range_; // 50.0 m
    double sensing_range_;       // 30.0 m

    // Power consumption model
    double base_power_;          // 0.5 %/s at rest
    double move_power_factor_;   // 0.1 %/(m/s)^2
    double comm_power_factor_;   // 0.05 %/neighbor

public:
    // Constructor
    Drone(int id, Vec3D initial_pos);

    // ---------- Movement ----------
    void updatePosition(double dt);
    void setTargetVelocity(const Vec3D& target_vel);

    // ---------- Novel: Fitness & Adaptive Role ----------
    double calculateFitness(const std::vector<Drone*>& swarm);
    void   updateRole(const std::vector<Drone*>& swarm);

    // ---------- Novel: Predictive Trajectory ----------
    void generatePredictedPath(double time_horizon, double dt);

    // ---------- Energy Management ----------
    void updateBattery(double dt);

    // ---------- Communication ----------
    std::vector<int> getNeighbors(const std::vector<Drone*>& swarm);
    void             updateSignalStrength(const std::vector<Drone*>& swarm);

    // ---------- Getters ----------
    int               getId()       const { return id_; }
    const DroneState& getState()    const { return state_; }
    DroneRole         getRole()     const { return state_.current_role; }
    Vec3D             getPosition() const { return state_.position; }
    Vec3D             getVelocity() const { return state_.velocity; }
    double            getBattery()  const { return state_.battery_level; }
    double            getFitness()  const { return state_.fitness_score; }
    EnergyState       getEnergy()   const { return state_.energy_state; }
    bool              needsRecharge() const { return state_.battery_level < 25.0; }

    // ---------- Setters ----------
    void setRole(DroneRole role)        { state_.current_role = role; }
    void setPosition(const Vec3D& pos)  { state_.position = pos; }

    // ---------- ML Data ----------
    void recordState();
    const std::vector<StateRecord>& getHistory() const { return history_; }
};

#endif // DRONE_H
