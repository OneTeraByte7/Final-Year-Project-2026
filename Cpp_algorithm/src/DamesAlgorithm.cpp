#include "DAMESAlgorithm.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <queue>

DAMESAlgorithm::DAMESAlgorithm(int num_drones, 
                               const Eigen::Vector3d& workspace_min,
                               const Eigen::Vector3d& workspace_max)
    : num_drones_(num_drones),
      target_cluster_size_(5),
      collision_avoidance_radius_(3.0),
      formation_cohesion_weight_(1.0),
      separation_weight_(2.0),
      alignment_weight_(1.0),
      mutation_rate_(0.05),
      crossover_rate_(0.7),
      generation_count_(0),
      workspace_min_(workspace_min),
      workspace_max_(workspace_max),
      overall_fitness_(0.0)
{
    // Initialize swarm with random positions
    for (int i = 0; i < num_drones_; i++) {
        Eigen::Vector3d pos(
            workspace_min_.x() + (workspace_max_.x() - workspace_min_.x()) * (rand() / (double)RAND_MAX),
            workspace_min_.y() + (workspace_max_.y() - workspace_min_.y()) * (rand() / (double)RAND_MAX),
            workspace_min_.z() + (workspace_max_.z() - workspace_min_.z()) * (rand() / (double)RAND_MAX)
        );
        auto drone = std::make_shared<Drone>(i, pos);
        swarm_.push_back(drone);
    }
}

// ===== LAYER 1: MACRO (Swarm-level) =====

void DAMESAlgorithm::formSubSwarms() {
    // Novel: Evolutionary K-means clustering with fitness-based initialization
    
    sub_swarms_.clear();
    int num_clusters = std::max(1, num_drones_ / target_cluster_size_);
    
    // Initialize cluster centers using fitness-based selection
    std::vector<int> leader_candidates;
    for (const auto& drone : swarm_) {
        leader_candidates.push_back(drone->getId());
    }
    
    // Sort by fitness
    std::sort(leader_candidates.begin(), leader_candidates.end(),
              [this](int a, int b) {
                  return swarm_[a]->getState().fitness_score > 
                         swarm_[b]->getState().fitness_score;
              });
    
    // Select top drones as initial cluster centers
    std::vector<Eigen::Vector3d> cluster_centers;
    for (int i = 0; i < num_clusters && i < leader_candidates.size(); i++) {
        cluster_centers.push_back(swarm_[leader_candidates[i]]->getPosition());
        
        SubSwarm sub_swarm;
        sub_swarm.leader_id = leader_candidates[i];
        sub_swarm.formation_center = cluster_centers[i];
        sub_swarm.cluster_fitness = 0.0;
        sub_swarms_[i] = sub_swarm;
    }
    
    // K-means clustering iterations
    const int max_iterations = 10;
    for (int iter = 0; iter < max_iterations; iter++) {
        // Clear previous assignments
        for (auto& pair : sub_swarms_) {
            pair.second.member_ids.clear();
        }
        
        // Assign drones to nearest cluster
        for (const auto& drone : swarm_) {
            int drone_id = drone->getId();
            double min_dist = std::numeric_limits<double>::max();
            int closest_cluster = 0;
            
            for (const auto& pair : sub_swarms_) {
                double dist = (drone->getPosition() - pair.second.formation_center).norm();
                if (dist < min_dist) {
                    min_dist = dist;
                    closest_cluster = pair.first;
                }
            }
            
            sub_swarms_[closest_cluster].member_ids.push_back(drone_id);
        }
        
        // Update cluster centers
        for (auto& pair : sub_swarms_) {
            if (pair.second.member_ids.empty()) continue;
            
            Eigen::Vector3d new_center = Eigen::Vector3d::Zero();
            for (int member_id : pair.second.member_ids) {
                new_center += swarm_[member_id]->getPosition();
            }
            pair.second.formation_center = new_center / pair.second.member_ids.size();
        }
    }
    
    // Calculate cluster fitness
    for (auto& pair : sub_swarms_) {
        double fitness = 0.0;
        for (int member_id : pair.second.member_ids) {
            fitness += swarm_[member_id]->getState().fitness_score;
        }
        pair.second.cluster_fitness = fitness / std::max(1, (int)pair.second.member_ids.size());
    }
}

void DAMESAlgorithm::allocateTasks(const std::vector<Task>& tasks) {
    tasks_ = tasks;
    
    // Novel: Energy-aware Hungarian algorithm variant
    // Build cost matrix: drones x tasks
    int n = swarm_.size();
    int m = tasks_.size();
    
    std::vector<std::vector<double>> cost_matrix(n, std::vector<double>(m, 0.0));
    
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            double distance_cost = (swarm_[i]->getPosition() - tasks_[j].location).norm();
            
            // Energy penalty: higher cost for low-battery drones
            double energy_penalty = 1.0 / (swarm_[i]->getState().battery_level + 1.0);
            
            // Task priority bonus
            double priority_factor = 1.0 / (tasks_[j].priority + 0.1);
            
            cost_matrix[i][j] = distance_cost * (1.0 + energy_penalty) * priority_factor;
        }
    }
    
    // Greedy assignment (can be replaced with Hungarian algorithm for optimal)
    std::vector<bool> drone_assigned(n, false);
    std::vector<bool> task_assigned(m, false);
    
    // Sort tasks by priority
    std::vector<int> task_order(m);
    std::iota(task_order.begin(), task_order.end(), 0);
    std::sort(task_order.begin(), task_order.end(),
              [this](int a, int b) {
                  return tasks_[a].priority > tasks_[b].priority;
              });
    
    for (int task_idx : task_order) {
        double min_cost = std::numeric_limits<double>::max();
        int best_drone = -1;
        
        for (int drone_idx = 0; drone_idx < n; drone_idx++) {
            if (drone_assigned[drone_idx]) continue;
            if (swarm_[drone_idx]->getState().battery_level < tasks_[task_idx].energy_requirement) continue;
            
            if (cost_matrix[drone_idx][task_idx] < min_cost) {
                min_cost = cost_matrix[drone_idx][task_idx];
                best_drone = drone_idx;
            }
        }
        
        if (best_drone != -1) {
            tasks_[task_idx].assigned_drone_id = best_drone;
            drone_assigned[best_drone] = true;
            task_assigned[task_idx] = true;
        }
    }
}

double DAMESAlgorithm::calculateGlobalFitness() {
    double total_fitness = 0.0;
    
    // Component 1: Average drone fitness
    for (const auto& drone : swarm_) {
        total_fitness += drone->getState().fitness_score;
    }
    total_fitness /= swarm_.size();
    
    // Component 2: Formation quality (compactness)
    double avg_neighbor_dist = 0.0;
    int pair_count = 0;
    for (size_t i = 0; i < swarm_.size(); i++) {
        for (size_t j = i + 1; j < swarm_.size(); j++) {
            avg_neighbor_dist += (swarm_[i]->getPosition() - swarm_[j]->getPosition()).norm();
            pair_count++;
        }
    }
    if (pair_count > 0) {
        avg_neighbor_dist /= pair_count;
        total_fitness += 1.0 / (1.0 + avg_neighbor_dist);
    }
    
    // Component 3: Task completion rate
    int completed_tasks = 0;
    for (const auto& task : tasks_) {
        if (task.completed) completed_tasks++;
    }
    if (!tasks_.empty()) {
        total_fitness += (double)completed_tasks / tasks_.size();
    }
    
    overall_fitness_ = total_fitness / 3.0;
    fitness_history_.push_back(overall_fitness_);
    
    return overall_fitness_;
}

// ===== LAYER 2: MESO (Sub-swarm level) =====

void DAMESAlgorithm::electLeaders() {
    // Novel: Multi-criteria leader election
    for (auto& pair : sub_swarms_) {
        SubSwarm& cluster = pair.second;
        
        if (cluster.member_ids.empty()) continue;
        
        int best_leader = cluster.member_ids[0];
        double best_score = -1.0;
        
        for (int member_id : cluster.member_ids) {
            const auto& drone = swarm_[member_id];
            
            // Calculate leadership score
            double score = 0.0;
            
            // Centrality (40%)
            double dist_to_center = (drone->getPosition() - cluster.formation_center).norm();
            score += 0.4 * (1.0 / (1.0 + dist_to_center));
            
            // Battery level (30%)
            score += 0.3 * (drone->getState().battery_level / 100.0);
            
            // Communication quality (20%)
            double avg_signal = 0.0;
            for (double signal : drone->getState().signal_strength) {
                avg_signal += signal;
            }
            if (!drone->getState().signal_strength.empty()) {
                avg_signal /= drone->getState().signal_strength.size();
                score += 0.2 * avg_signal;
            }
            
            // Stability (10%)
            score += 0.1 * std::exp(-drone->getVelocity().norm());
            
            if (score > best_score) {
                best_score = score;
                best_leader = member_id;
            }
        }
        
        cluster.leader_id = best_leader;
        swarm_[best_leader]->setRole(DroneRole::LEADER);
    }
}

void DAMESAlgorithm::maintainFormations(double dt) {
    // Reynolds' Boids algorithm with adaptive weights
    for (auto& drone : swarm_) {
        Eigen::Vector3d cohesion = Eigen::Vector3d::Zero();
        Eigen::Vector3d separation = Eigen::Vector3d::Zero();
        Eigen::Vector3d alignment = Eigen::Vector3d::Zero();
        
        int neighbor_count = 0;
        
        for (const auto& other : swarm_) {
            if (other->getId() == drone->getId()) continue;
            
            double dist = (other->getPosition() - drone->getPosition()).norm();
            
            if (dist < 20.0) { // Formation range
                // Cohesion: move towards center
                cohesion += other->getPosition();
                
                // Alignment: match velocity
                alignment += other->getVelocity();
                
                neighbor_count++;
            }
            
            // Separation: avoid close neighbors
            if (dist < collision_avoidance_radius_ && dist > 0.01) {
                Eigen::Vector3d repulsion = (drone->getPosition() - other->getPosition()) / (dist * dist);
                separation += repulsion;
            }
        }
        
        if (neighbor_count > 0) {
            cohesion = cohesion / neighbor_count - drone->getPosition();
            alignment = alignment / neighbor_count - drone->getVelocity();
        }
        
        // Novel: Adaptive separation distance based on velocity
        double adaptive_separation_weight = separation_weight_ * 
                                            (1.0 + drone->getVelocity().norm() / 10.0);
        
        Eigen::Vector3d desired_velocity = 
            formation_cohesion_weight_ * cohesion +
            adaptive_separation_weight * separation +
            alignment_weight_ * alignment;
        
        drone->setTargetVelocity(desired_velocity);
    }
}

void DAMESAlgorithm::coordinateSubSwarms() {
    // Inter-cluster repulsion to avoid overlap
    for (auto& pair1 : sub_swarms_) {
        for (auto& pair2 : sub_swarms_) {
            if (pair1.first >= pair2.first) continue;
            
            Eigen::Vector3d diff = pair1.second.formation_center - pair2.second.formation_center;
            double dist = diff.norm();
            
            if (dist < 15.0) { // Minimum cluster separation
                Eigen::Vector3d repulsion = diff.normalized() * (15.0 - dist);
                pair1.second.target_position += repulsion * 0.5;
                pair2.second.target_position -= repulsion * 0.5;
            }
        }
    }
}

// ===== LAYER 3: MICRO (Individual drone) =====

void DAMESAlgorithm::avoidCollisions() {
    // Novel: Predictive collision avoidance using trajectory forecasting
    const double prediction_horizon = 2.0; // seconds
    const double dt = 0.1;
    
    // Generate predicted paths for all drones
    for (auto& drone : swarm_) {
        drone->generatePredictedPath(prediction_horizon, dt);
    }
    
    // Check for predicted collisions
    for (size_t i = 0; i < swarm_.size(); i++) {
        for (size_t j = i + 1; j < swarm_.size(); j++) {
            if (predictCollision(swarm_[i], swarm_[j], prediction_horizon)) {
                // Apply avoidance maneuver
                Eigen::Vector3d diff = swarm_[i]->getPosition() - swarm_[j]->getPosition();
                double dist = diff.norm();
                
                if (dist > 0.01) {
                    Eigen::Vector3d avoidance = diff.normalized() * 2.0;
                    
                    Eigen::Vector3d new_vel_i = swarm_[i]->getVelocity() + avoidance;
                    Eigen::Vector3d new_vel_j = swarm_[j]->getVelocity() - avoidance;
                    
                    swarm_[i]->setTargetVelocity(new_vel_i);
                    swarm_[j]->setTargetVelocity(new_vel_j);
                }
            }
        }
    }
}

bool DAMESAlgorithm::predictCollision(const std::shared_ptr<Drone>& d1,
                                     const std::shared_ptr<Drone>& d2,
                                     double time_horizon) {
    const auto& path1 = d1->getState().predicted_path;
    const auto& path2 = d2->getState().predicted_path;
    
    size_t min_len = std::min(path1.size(), path2.size());
    
    for (size_t i = 0; i < min_len; i++) {
        double dist = (path1[i] - path2[i]).norm();
        if (dist < collision_avoidance_radius_) {
            return true;
        }
    }
    
    return false;
}

void DAMESAlgorithm::executeDroneBehaviors(double dt) {
    for (auto& drone : swarm_) {
        // Update neighbors and signals
        drone->getNeighbors(swarm_);
        drone->updateSignalStrength(swarm_);
        
        // Update fitness and role
        drone->calculateFitness(swarm_);
        drone->updateRole(swarm_);
        
        // Execute role-specific behavior
        switch (drone->getRole()) {
            case DroneRole::LEADER:
                // Leaders maintain position near cluster center
                break;
            
            case DroneRole::SCOUT:
                // Scouts explore boundaries
                break;
            
            case DroneRole::WORKER:
                // Workers execute tasks
                break;
            
            case DroneRole::RELAY:
                // Relays maintain communication links
                break;
            
            case DroneRole::STANDBY:
                // Standby drones minimize movement
                drone->setTargetVelocity(Eigen::Vector3d::Zero());
                break;
        }
        
        // Update battery
        drone->updateBatteryLevel(dt);
    }
}

void DAMESAlgorithm::manageEnergyDistribution() {
    // Novel: Energy-based role swapping
    std::vector<int> low_energy_drones;
    std::vector<int> high_energy_drones;
    
    for (const auto& drone : swarm_) {
        if (drone->getState().battery_level < 30.0 && 
            drone->getRole() != DroneRole::STANDBY) {
            low_energy_drones.push_back(drone->getId());
        } else if (drone->getState().battery_level > 70.0) {
            high_energy_drones.push_back(drone->getId());
        }
    }
    
    // Swap roles between low and high energy drones
    for (size_t i = 0; i < low_energy_drones.size() && i < high_energy_drones.size(); i++) {
        DroneRole temp_role = swarm_[low_energy_drones[i]]->getRole();
        swarm_[low_energy_drones[i]]->setRole(swarm_[high_energy_drones[i]]->getRole());
        swarm_[high_energy_drones[i]]->setRole(temp_role);
    }
}

// ===== CORE ALGORITHM METHODS =====

void DAMESAlgorithm::update(double dt) {
    // LAYER 1: Macro
    formSubSwarms();
    calculateGlobalFitness();
    
    // LAYER 2: Meso
    electLeaders();
    maintainFormations(dt);
    coordinateSubSwarms();
    
    // LAYER 3: Micro
    executeDroneBehaviors(dt);
    avoidCollisions();
    manageEnergyDistribution();
    
    // Update all drone positions
    for (auto& drone : swarm_) {
        drone->updatePosition(dt);
    }
    
    generation_count_++;
    
    // Evolve parameters every 100 generations
    if (generation_count_ % 100 == 0) {
        evolveParameters();
    }
}

void DAMESAlgorithm::evolveParameters() {
    // Novel: Self-adaptive parameter evolution
    if (fitness_history_.size() < 2) return;
    
    double fitness_improvement = overall_fitness_ - fitness_history_[fitness_history_.size() - 2];
    
    if (fitness_improvement > 0) {
        // Good performance: reduce mutation
        mutation_rate_ *= 0.95;
    } else {
        // Poor performance: increase exploration
        mutation_rate_ *= 1.05;
    }
    
    mutation_rate_ = std::max(0.01, std::min(0.2, mutation_rate_));
}

std::vector<std::vector<double>> DAMESAlgorithm::exportTrainingData() {
    std::vector<std::vector<double>> data;
    
    for (const auto& drone : swarm_) {
        const auto& history = drone->getStateHistory();
        for (const auto& state : history) {
            std::vector<double> row;
            row.push_back(state.position.x());
            row.push_back(state.position.y());
            row.push_back(state.position.z());
            row.push_back(state.velocity.x());
            row.push_back(state.velocity.y());
            row.push_back(state.velocity.z());
            row.push_back(state.battery_level);
            row.push_back(state.fitness_score);
            row.push_back(static_cast<double>(state.current_role));
            
            data.push_back(row);
        }
    }
    
    return data;
}