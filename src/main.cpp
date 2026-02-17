#include "DAMESAlgorithm.h"
#include <iostream>
#include <fstream>
#include <chrono>

int main(int argc, char* argv[]) {
    std::cout << "=== DAMES: Dynamic Adaptive Multi-tier Evolutionary Swarm ===" << std::endl;
    std::cout << "BTech CSE Final Year Project" << std::endl;
    std::cout << "Novel Drone Swarm Algorithm with ML Integration\n" << std::endl;
    
    // Simulation parameters
    int num_drones = 20;
    double simulation_time = 30.0;  // seconds
    double dt = 0.1;  // time step
    
    if (argc > 1) {
        num_drones = std::atoi(argv[1]);
    }
    
    // Define workspace
    Eigen::Vector3d workspace_min(-50, -50, 0);
    Eigen::Vector3d workspace_max(50, 50, 30);
    
    // Create algorithm instance
    std::cout << "Initializing DAMES algorithm with " << num_drones << " drones..." << std::endl;
    DAMESAlgorithm dames(num_drones, workspace_min, workspace_max);

    std::vector<Task> tasks;
    for (int i = 0; i < 5; i++) {
        Task task;
        task.id = i;
        task.location = Eigen::Vector3d(
            (rand() / (double)RAND_MAX) * 100 - 50,
            (rand() / (double)RAND_MAX) * 100 - 50,
            (rand() / (double)RAND_MAX) * 30
        );
        task.type = "search";
        task.priority = (rand() / (double)RAND_MAX);
        task.energy_requirement = 20.0;
        task.assigned_drone_id = -1;
        task.completed = false;
        
        tasks.push_back(task);
        dames.addTask(task);
    }
    
    std::cout << "Added " << tasks.size() << " tasks" << std::endl;
    std::cout << "Starting simulation...\n" << std::endl;
    
    // Run simulation
    auto start_time = std::chrono::high_resolution_clock::now();
    
    int num_steps = static_cast<int>(simulation_time / dt);
    std::ofstream output_file("simulation_results.csv");
    output_file << "time,global_fitness,avg_battery,num_leaders,num_workers,num_scouts\n";
    
    for (int step = 0; step < num_steps; step++) {
        // Update algorithm
        dames.update(dt);
        
        // Calculate metrics
        double global_fitness = dames.getOverallFitness();
        
        const auto& swarm = dames.getSwarm();
        double avg_battery = 0.0;
        int num_leaders = 0, num_workers = 0, num_scouts = 0;
        
        for (const auto& drone : swarm) {
            avg_battery += drone->getState().battery_level;
            
            switch (drone->getRole()) {
                case DroneRole::LEADER:
                    num_leaders++;
                    break;
                case DroneRole::WORKER:
                    num_workers++;
                    break;
                case DroneRole::SCOUT:
                    num_scouts++;
                    break;
                default:
                    break;
            }
        }
        avg_battery /= swarm.size();
        
        // Log data
        output_file << (step * dt) << ","
                   << global_fitness << ","
                   << avg_battery << ","
                   << num_leaders << ","
                   << num_workers << ","
                   << num_scouts << "\n";
        
        // Print progress
        if (step % 100 == 0) {
            std::cout << "Time: " << (step * dt) << "s | "
                     << "Fitness: " << global_fitness << " | "
                     << "Avg Battery: " << avg_battery << "% | "
                     << "Leaders: " << num_leaders << std::endl;
        }
    }