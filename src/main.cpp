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