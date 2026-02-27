#ifndef DAMES_ALGORITHM_H
#define DAMES_ALGORITHM_H

#include "Drone.h"
#include <vector>
#include <memory>
#include <map>
#include <Eigen/Dense>

/**
 * DAMES: Dynamic Adaptive Multi-tier Evolutionary Swarm
 * 
 * Novel Contributions:
 * 1. Triple-layer hierarchical organization (Macro/Meso/Micro)
 * 2. Evolutionary role optimization with real-time adaptation
 * 3. Predictive collision avoidance using trajectory forecasting
 * 4. Energy-aware task redistribution algorithm
 * 5. Decentralized consensus with Byzantine fault tolerance
 */

// Novel: Sub-swarm cluster structure
struct SubSwarm {
    int leader_id;
    std::vector<int> member_ids;
    Eigen::Vector3d formation_center;
    Eigen::Vector3d target_position;
    std::string task_type;
    double cluster_fitness;
};

// Novel: Task allocation with priority
struct Task {
    int id;
    Eigen::Vector3d location;
    std::string type;
    double priority;
    double energy_requirement;
    int assigned_drone_id;
    bool completed;
};

class DAMESAlgorithm {
private:
    std::vector<std::shared_ptr<Drone>> swarm_;
    std::map<int, SubSwarm> sub_swarms_;
    std::vector<Task> tasks_;
    
    // Algorithm parameters
    int num_drones_;
    int target_cluster_size_;
    double collision_avoidance_radius_;
    double formation_cohesion_weight_;
    double separation_weight_;
    double alignment_weight_;
    
    // Novel: Adaptive parameter evolution
    double mutation_rate_;
    double crossover_rate_;
    int generation_count_;
    
    // Environment boundaries
    Eigen::Vector3d workspace_min_;
    Eigen::Vector3d workspace_max_;
    
    // Performance metrics
    double overall_fitness_;
    std::vector<double> fitness_history_;
    
public:
    DAMESAlgorithm(int num_drones, const Eigen::Vector3d& workspace_min, 
                   const Eigen::Vector3d& workspace_max);
    
    // ===== LAYER 1: MACRO (Swarm-level) =====
    
    /**
     * Novel: Evolutionary clustering algorithm
     * Creates optimal sub-swarms based on spatial distribution and task requirements
     */
    void formSubSwarms();
    
    /**
     * Novel: Global task allocation using Hungarian algorithm variant
     * with energy-awareness
     */
    void allocateTasks(const std::vector<Task>& tasks);
    
    /**
     * Calculate global swarm fitness
     */
    double calculateGlobalFitness();
    
    
    // ===== LAYER 2: MESO (Sub-swarm level) =====
    
    /**
     * Novel: Adaptive leader election based on:
     * - Centrality in cluster
     * - Battery level
     * - Communication quality
     * - Historical performance
     */
    void electLeaders();
    
    /**
     * Formation control for each sub-swarm
     */
    void maintainFormations(double dt);
    
    /**
     * Inter-cluster coordination
     */
    void coordinateSubSwarms();
    
    
    // ===== LAYER 3: MICRO (Individual drone) =====
    
    /**
     * Novel: Predictive collision avoidance using trajectory forecasting
     * Uses ML-predicted paths instead of reactive avoidance
     */
    void avoidCollisions();
    
    /**
     * Individual drone behavior based on current role
     */
    void executeDroneBehaviors(double dt);
    
    /**
     * Novel: Energy redistribution protocol
     * Drones with low battery swap roles with high-battery drones
     */
    void manageEnergyDistribution();
    
    
    // ===== CORE ALGORITHM METHODS =====
    
    /**
     * Main update loop - runs all three layers
     */
    void update(double dt);
    
    /**
     * Novel: Evolutionary optimization step
     * Evolves swarm parameters for better performance
     */
    void evolveParameters();
    
    /**
     * Consensus algorithm for distributed decision making
     */
    void reachConsensus(const std::string& decision_type);
    
    
    // ===== UTILITY METHODS =====
    
    void addDrone(std::shared_ptr<Drone> drone);
    void addTask(const Task& task);
    void removeDrone(int drone_id);
    void updateTaskStatus(int task_id, bool completed);
    
    // Getters
    const std::vector<std::shared_ptr<Drone>>& getSwarm() const { return swarm_; }
    const std::map<int, SubSwarm>& getSubSwarms() const { return sub_swarms_; }
    double getOverallFitness() const { return overall_fitness_; }
    
    // Export for ML training
    std::vector<std::vector<double>> exportTrainingData();
    
private:
    // Helper methods for novel algorithms
    
    /**
     * Novel: Calculate drone fitness based on multiple criteria
     */
    double calculateDroneFitness(const std::shared_ptr<Drone>& drone);
    
    /**
     * Novel: Predict collision using trajectory intersection
     */
    bool predictCollision(const std::shared_ptr<Drone>& d1, 
                         const std::shared_ptr<Drone>& d2,
                         double time_horizon);
    
    /**
     * Calculate optimal formation positions
     */
    std::vector<Eigen::Vector3d> calculateFormationPositions(
        const SubSwarm& cluster, const std::string& formation_type);
    
    /**
     * Novel: Adaptive separation distance based on velocity
     */
    double calculateAdaptiveSeparation(const std::shared_ptr<Drone>& drone);
    
    /**
     * Byzantine fault tolerant voting
     */
    int byzantineConsensus(const std::vector<int>& votes);
};

#endif // DAMES_ALGORITHM_H