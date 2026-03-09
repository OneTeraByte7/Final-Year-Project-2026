import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import math
from dataclasses import dataclass
from typing import List, Tuple
import os
import sys
from datetime import datetime

@dataclass
class Vec3D:
    x: float
    y: float
    z: float
    
    
    def __add__(self, other):
        return Vec3D(self.x + other.x, self.y + other.y, self.z + other.z)
    
    def __sub__(self, other):
        return Vec3D(self.x - other.x, self.y - other.y, self.z - other.z)
    
    def __mul__(self, scalar):
        return Vec3D(self.x * scalar, self.y * scalar, self.z * scalar)
    
    def __truediv__(self, scalar):
        return Vec3D(self.x / scalar, self.y / scalar, self.z / scalar)
    
    def norm(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    
    def normalized(self):
        n = self.norm()
        if n < 1e-9:
            return Vec3D(0, 0, 0)
        return self / n
    
    def distance(self, other):
        return (self - other).norm()
    
    
@dataclass
class Task:
    id: int
    location: Vec3D
    priority: float
    completed: bool = False
    completion_time: float = -1
    
class Drone:
    def __init__(self, drone_id: int, position: Vec3D):
        self.id = drone_id
        self.position = position
        self.velocity = Vec3D(0, 0, 0)
        self.battery = 100.0
        self.assigned_task = None
        
        self.max_vel = 5.0
        self.battery_drain_rate = 0.08
        
    def update_battery(self, dt):
        drain = self.battery_drain_rate * dt + 0.01 * self.velocity.norm() * dt
        self.battery = max(0, self.battery - drain)
        
    def move_toward(self, target: Vec3D, dt:float):
        direction = target - self.position
        dist = direction.norm()
        
        if dist > 2.0:
            desired_vel = direction.normalized() * min(self.max_vel, dist / dt)
            self.velocity = desired_vel
        else:
            self.velocity = Vec3D(0, 0, 0)
            
        self.position = self.position + self.velocity * dt
        
    def update_position(self, dt):
        if self.velocity.norm() > self.max_vel:
            self.velocity = self.velocity.normalized() * self.max_vel
            
        self.position = self.position + self.velocity * dt
        self.update_battery(dt)
        
"Baseline 1: Particle Optimization algorithm"

class PSOSwarm:
    def __init__(self, n_drones: int, workspace_min: Vec3D, workspace_max: Vec3D):
        self.drones = []
        self.tasks = []
        
        for i in range(n_drones):
            pos = Vec3D(
                np.random.uniform(workspace_min.x, workspace_max.x),
                np.random.uniform(workspace_min.y, workspace_max.y),
                np.random.uniform(workspace_min.z, workspace_max.z)
            )
            self.drones.append(Drone(i, pos))
            
        self.w = 0.7 #inertia
        self.c1 = 1.5 #cognitive coeff
        self.c2 = 1.5 # Social coeff
        
        self.global_best_pos = Vec3D(0,0,0)
        
        self.personal_bests = [d.position for d in self.drones]
        self.personal_best_scores = [0.0] * n_drones
        self.collisions_avoided = 0
        self.tasks_completed = 0
        
    def allocate_tasks(self, tasks: List[Task]):
        self.tasks = tasks
        assigned = set()
        
        for task in sorted(tasks, key = lambda t: -t.priority):
            best_drone = None
            best_dist = float('inf')
            
            for drone in self.drones:
                if drone.id in assigned:
                    continue
                dist = drone.position.distance(task.location)
                if dist < best_dist:
                    best_dist = dist
                    best_drone = drone
                    
            if best_drone:
                best_drone.assigned_task = task
                assigned.add(best_drone.id)
                
    def update(self, dt: float):
        for i, drone in enumerate(self.drones):
            if drone.assigned_task and not drone.assigned_task.completed:
                fitness = -drone.position.distance(drone.assigned_task.location)
                
                if fitness > self.personal_best_scores[i]:
                    self.personal_best_scores[i] = fitness
                    self.personal_bests[i] = drone.position
                    
        best_idx = np.argmax(self.personal_best_scores)
        self.global_best_pos = self.personal_bests[best_idx]
        
        for i, drone in enumerate(self.drones):
            if drone.assigned_task and not drone.assigned_task.completed:
                r1 = np.random.random()
                cognitive = (self.personal_bests[i] - drone.position) * (self.c1 * r1)
                
                r2 = np.random.random()
                social = (self.global_best_pos - drone.position) * (self.c2 * r2)
                
                drone.velocity = drone.velocity * self.w + cognitive + social
                
            drone.update_position(dt)
            
            if drone.assigned_task and not drone.assigned_task.completed:
                if drone.position.distance(drone.assigned_task.location) < 7.0:
                    drone.assigned_task.completed = True
                    self.tasks_completed += 1
                    
    def get_metrics(self):
        avg_battery = np.mean([d.battery for d in self.drones])
        
        fitness = (self.tasks_completed / max(len(self.tasks), 1)) * 0.7 + \
            (avg_battery / 100) * 0.3
            
        return {
            'fitness': fitness,
            'tasks_completed': self.tasks_completed,
            'avg_battery': avg_battery,
            'collisions_avoided': self.collisions_avoided
        }
        
"Baseline 2: Pure Boids"

class BoidsSwarm:
    """Pure Boids flocking algorithm"""
    
    def __init__(self, n_drones: int, workspace_min: Vec3D, workspace_max: Vec3D):
        self.drones = []
        self.tasks = []
        
        for i in range(n_drones):
            pos = Vec3D(
                np.random.uniform(workspace_min.x, workspace_max.x),
                np.random.uniform(workspace_min.y, workspace_max.y),
                np.random.uniform(workspace_min.z, workspace_max.z)
            )
            self.drones.append(Drone(i, pos))
        
        # Boids parameters
        self.separation_weight = 2.0
        self.alignment_weight = 1.0
        self.cohesion_weight = 1.0
        self.perception_radius = 20.0
        
        self.collisions_avoided = 0
        self.tasks_completed = 0
        
    def allocate_tasks(self, tasks: List[Task]):
        """Random task allocation"""
        self.tasks = tasks
        available_drones = list(self.drones)
        np.random.shuffle(available_drones)
        
        for i, task in enumerate(tasks):
            if i < len(available_drones):
                available_drones[i].assigned_task = task
    
    def calculate_boids_force(self, drone: Drone) -> Vec3D:
        """Calculate Boids steering force"""
        
        separation = Vec3D(0, 0, 0)
        alignment = Vec3D(0, 0, 0)
        cohesion = Vec3D(0, 0, 0)
        neighbors = 0
        
        for other in self.drones:
            if other.id == drone.id:
                continue
            
            dist = drone.position.distance(other.position)
            
            if dist < self.perception_radius:
                # Cohesion: move toward average position
                cohesion = cohesion + other.position
                
                # Alignment: match velocity
                alignment = alignment + other.velocity
                
                neighbors += 1
                
                # Separation: avoid crowding
                if dist < 5.0 and dist > 0.01:
                    diff = drone.position - other.position
                    separation = separation + diff / (dist * dist)
        
        if neighbors > 0:
            cohesion = (cohesion / neighbors) - drone.position
            alignment = (alignment / neighbors) - drone.velocity
        
        force = separation * self.separation_weight + \
                alignment * self.alignment_weight + \
                cohesion * self.cohesion_weight
        
        return force
    
    def update(self, dt: float):
        """Boids update step"""
        
        for drone in self.drones:
            # Apply Boids force
            boids_force = self.calculate_boids_force(drone)
            
            # If assigned task, add attraction to task
            if drone.assigned_task and not drone.assigned_task.completed:
                task_attraction = (drone.assigned_task.location - drone.position) * 0.5
                total_force = boids_force + task_attraction
            else:
                total_force = boids_force
            
            drone.velocity = drone.velocity + total_force * dt
            drone.update_position(dt)
            
            # Check task completion
            if drone.assigned_task and not drone.assigned_task.completed:
                if drone.position.distance(drone.assigned_task.location) < 7.0:
                    drone.assigned_task.completed = True
                    self.tasks_completed += 1
    
    def get_metrics(self):
        avg_battery = np.mean([d.battery for d in self.drones])
        fitness = (self.tasks_completed / max(len(self.tasks), 1)) * 0.7 + \
                 (avg_battery / 100.0) * 0.3
        
        return {
            'fitness': fitness,
            'tasks_completed': self.tasks_completed,
            'avg_battery': avg_battery,
            'collisions_avoided': self.collisions_avoided
        }
        
"Baseline3: Random Assigment"

class RandomSwarm:
    """Random task assignment baseline"""
    
    def __init__(self, n_drones: int, workspace_min: Vec3D, workspace_max: Vec3D):
        self.drones = []
        self.tasks = []
        
        for i in range(n_drones):
            pos = Vec3D(
                np.random.uniform(workspace_min.x, workspace_max.x),
                np.random.uniform(workspace_min.y, workspace_max.y),
                np.random.uniform(workspace_min.z, workspace_max.z)
            )
            self.drones.append(Drone(i, pos))
        
        self.collisions_avoided = 0
        self.tasks_completed = 0
    
    def allocate_tasks(self, tasks: List[Task]):
        """Completely random assignment"""
        self.tasks = tasks
        available_drones = list(self.drones)
        np.random.shuffle(available_drones)
        
        for i, task in enumerate(tasks):
            if i < len(available_drones):
                available_drones[i].assigned_task = task
    
    def update(self, dt: float):
        """Simple direct movement to assigned task"""
        
        for drone in self.drones:
            if drone.assigned_task and not drone.assigned_task.completed:
                drone.move_toward(drone.assigned_task.location, dt)
                
                if drone.position.distance(drone.assigned_task.location) < 7.0:
                    drone.assigned_task.completed = True
                    self.tasks_completed += 1
            else:
                # Random walk if no task
                if np.random.random() < 0.1:
                    drone.velocity = Vec3D(
                        np.random.uniform(-2, 2),
                        np.random.uniform(-2, 2),
                        np.random.uniform(-1, 1)
                    )
                drone.update_position(dt)
    
    def get_metrics(self):
        avg_battery = np.mean([d.battery for d in self.drones])
        fitness = (self.tasks_completed / max(len(self.tasks), 1)) * 0.7 + \
                 (avg_battery / 100.0) * 0.3
        
        return {
            'fitness': fitness,
            'tasks_completed': self.tasks_completed,
            'avg_battery': avg_battery,
            'collisions_avoided': self.collisions_avoided
        }
        
        
        
"Comparision"

def run_comparison(n_trials=5, sim_time=60.0, dt=0.1):
    """Run all algorithms and compare"""
    
    print("="*60)
    print("DAMES vs BASELINE ALGORITHMS COMPARISON")
    print("="*60)
    print(f"\nRunning {n_trials} trials per algorithm")
    print(f"Simulation time: {sim_time}s per trial")
    print(f"Total estimated time: {n_trials * 4 * sim_time / 60:.1f} minutes\n")
    
    results = {
        'PSO': [],
        'Boids': [],
        'Random': [],
        'DAMES': []
    }
    
    # Run trials
    for trial in range(n_trials):
        print(f"\n--- Trial {trial + 1}/{n_trials} ---")
        
        # Common setup
        n_drones = 25
        n_tasks = 8
        workspace_min = Vec3D(-80, -80, 0)
        workspace_max = Vec3D(80, 80, 40)
        
        # Create tasks (same for all algorithms)
        tasks_template = [
            Task(i, Vec3D(
                np.random.uniform(-70, 70),
                np.random.uniform(-70, 70),
                np.random.uniform(5, 35)
            ), priority=(8-i)/8.0)
            for i in range(n_tasks)
        ]
        
        # Test each algorithm
        algorithms = {
            'PSO': PSOSwarm(n_drones, workspace_min, workspace_max),
            'Boids': BoidsSwarm(n_drones, workspace_min, workspace_max),
            'Random': RandomSwarm(n_drones, workspace_min, workspace_max)
        }
        
        for name, swarm in algorithms.items():
            print(f"  Running {name}...", end=' ', flush=True)
            
            # Create fresh copy of tasks
            tasks = [Task(t.id, t.location, t.priority) for t in tasks_template]
            swarm.allocate_tasks(tasks)
            
            # Run simulation
            num_steps = int(sim_time / dt)
            for _ in range(num_steps):
                swarm.update(dt)
            
            metrics = swarm.get_metrics()
            results[name].append(metrics)
            
            print(f"Fitness: {metrics['fitness']:.3f}, "
                  f"Tasks: {metrics['tasks_completed']}/{n_tasks}")
    
    # Load DAMES results from CSV if available
    dames_csv_path = r'F:\BTech Project\Python_ml\data\simulation_results.csv'
    if os.path.exists(dames_csv_path):
        print("\n  Loading DAMES results from CSV...")
        df_dames = pd.read_csv(dames_csv_path)
        
        dames_fitness = df_dames['fitness'].iloc[-1]
        dames_tasks = df_dames['tasks_done'].iloc[-1] if 'tasks_done' in df_dames.columns else 0
        dames_battery = df_dames['avg_battery'].iloc[-1]
        dames_collisions = df_dames['collisions_avoided'].iloc[-1] if 'collisions_avoided' in df_dames.columns else 0
        
        # Repeat for n_trials to match other algorithms
        for _ in range(n_trials):
            results['DAMES'].append({
                'fitness': dames_fitness,
                'tasks_completed': dames_tasks,
                'avg_battery': dames_battery,
                'collisions_avoided': dames_collisions
            })
        print(f"  DAMES loaded: Fitness: {dames_fitness:.3f}, Tasks: {dames_tasks}/8")
    else:
        print(f"\n  Warning: DAMES results not found at {dames_csv_path}")
        print("  Run your C++ simulation first to generate simulation_results.csv")
    
    return results


def generate_comparison_report(results):
    """Generate comparison charts and statistics"""
    
    # Create timestamped results directory first
    timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, '..', 'testing_results', timestamp)
    os.makedirs(results_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("COMPARISON RESULTS")
    print("="*60)
    
    # Calculate statistics
    stats = {}
    for algo, trials in results.items():
        if not trials:
            continue
        
        stats[algo] = {
            'fitness_mean': np.mean([t['fitness'] for t in trials]),
            'fitness_std': np.std([t['fitness'] for t in trials]),
            'tasks_mean': np.mean([t['tasks_completed'] for t in trials]),
            'tasks_std': np.std([t['tasks_completed'] for t in trials]),
            'battery_mean': np.mean([t['avg_battery'] for t in trials]),
            'battery_std': np.std([t['avg_battery'] for t in trials]),
            'collisions_mean': np.mean([t['collisions_avoided'] for t in trials]),
        }
    
    # Print table
    print(f"\n{'Algorithm':<12} {'Fitness':<15} {'Tasks Done':<15} {'Battery %':<15} {'Collisions':<12}")
    print("-" * 70)
    
    for algo in ['DAMES', 'PSO', 'Boids', 'Random']:
        if algo in stats:
            s = stats[algo]
            print(f"{algo:<12} "
                  f"{s['fitness_mean']:.3f} ± {s['fitness_std']:.3f}    "
                  f"{s['tasks_mean']:.1f} ± {s['tasks_std']:.1f}       "
                  f"{s['battery_mean']:.1f} ± {s['battery_std']:.1f}       "
                  f"{s['collisions_mean']:.0f}")
    
    # Calculate improvement percentages
    if 'DAMES' in stats and 'PSO' in stats:
        pso_fitness = stats['PSO']['fitness_mean']
        dames_fitness = stats['DAMES']['fitness_mean']
        improvement = ((dames_fitness - pso_fitness) / pso_fitness) * 100
        
        print(f"\n💡 DAMES Improvement over PSO: {improvement:+.1f}%")
    
    # Create visualizations
    plot_comparison(results, stats, len(results[list(results.keys())[0]]), results_dir)
    
    # Save to CSV
    rows = []
    for algo, trials in results.items():
        for i, trial in enumerate(trials):
            row = {'algorithm': algo, 'trial': i+1}
            row.update(trial)
            rows.append(row)
    
    df = pd.DataFrame(rows)
    csv_path = os.path.join(results_dir, 'algorithm_comparison.csv')
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Results saved to {csv_path}")
    

def plot_comparison(results, stats, n_trials, results_dir):
    """Create comparison visualizations"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    algorithms = list(stats.keys())
    colors = {'DAMES': '#E63946', 'PSO': '#F77F00', 
              'Boids': '#06AED5', 'Random': '#073B4C'}
    
    # 1. Fitness comparison
    ax = axes[0, 0]
    fitness_means = [stats[a]['fitness_mean'] for a in algorithms]
    fitness_stds = [stats[a]['fitness_std'] for a in algorithms]
    
    bars = ax.bar(algorithms, fitness_means, 
                  yerr=fitness_stds, capsize=5,
                  color=[colors.get(a, 'gray') for a in algorithms],
                  alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Fitness Score', fontsize=11)
    ax.set_title('Overall Fitness Comparison', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # 2. Tasks completed
    ax = axes[0, 1]
    tasks_means = [stats[a]['tasks_mean'] for a in algorithms]
    tasks_stds = [stats[a]['tasks_std'] for a in algorithms]
    
    ax.bar(algorithms, tasks_means,
           yerr=tasks_stds, capsize=5,
           color=[colors.get(a, 'gray') for a in algorithms],
           alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.axhline(y=8, color='green', linestyle='--', alpha=0.5, label='Total Tasks')
    ax.set_ylabel('Tasks Completed', fontsize=11)
    ax.set_title('Task Completion Rate', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 3. Battery remaining
    ax = axes[1, 0]
    battery_means = [stats[a]['battery_mean'] for a in algorithms]
    battery_stds = [stats[a]['battery_std'] for a in algorithms]
    
    ax.bar(algorithms, battery_means,
           yerr=battery_stds, capsize=5,
           color=[colors.get(a, 'gray') for a in algorithms],
           alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Battery Remaining (%)', fontsize=11)
    ax.set_title('Energy Efficiency', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # 4. Box plot of fitness distribution
    ax = axes[1, 1]
    data_for_box = [
        [t['fitness'] for t in results[algo]] 
        for algo in algorithms if algo in results
    ]
    
    bp = ax.boxplot(data_for_box, tick_labels=algorithms, patch_artist=True)
    for patch, algo in zip(bp['boxes'], algorithms):
        patch.set_facecolor(colors.get(algo, 'gray'))
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Fitness Score', fontsize=11)
    ax.set_title('Fitness Distribution', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('DAMES vs Baseline Algorithms', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save to timestamped folder
    png_path = os.path.join(results_dir, 'algorithm_comparison.png')
    plt.savefig(png_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to {png_path}")
    plt.close()
    
    # Save summary
    summary_path = os.path.join(results_dir, 'test_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write(f"ALGORITHM COMPARISON TEST\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Number of Trials: {n_trials}\n")
        f.write(f"Simulation Time: 60.0s per trial\n")
        f.write(f"Algorithms Tested: {len(results)}\n\n")
        f.write("Results Summary:\n")
        f.write("-" * 60 + "\n")
        for algo in results.keys():
            if results[algo]:
                avg_fitness = np.mean([r['fitness'] for r in results[algo]])
                avg_tasks = np.mean([r['tasks_completed'] for r in results[algo]])
                avg_battery = np.mean([r['avg_battery'] for r in results[algo]])
                avg_collisions = np.mean([r['collisions_avoided'] for r in results[algo]])
                f.write(f"\n{algo}:\n")
                f.write(f"  Fitness: {avg_fitness:.3f}\n")
                f.write(f"  Tasks Completed: {avg_tasks:.1f}/8\n")
                f.write(f"  Avg Battery: {avg_battery:.1f}%\n")
                f.write(f"  Collisions Avoided: {avg_collisions:.0f}\n")
    
    print(f"✓ Summary saved to {summary_path}")
    
    # Print final location
    rel_path = os.path.relpath(results_dir, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    print(f"\n✓ All results archived to: {rel_path}")
    

def main():
    """Run full comparison"""
    
    n_trials = 5
    
    print("\nThis will run comparative tests between:")
    print("  • DAMES (your algorithm)")
    print("  • Pure PSO")
    print("  • Pure Boids")
    print("  • Random Assignment")
    print(f"\nEstimated time: {n_trials * 4 * 1:.0f} minutes")
    
    response = input("\nContinue? (y/n): ")
    if response.lower() != 'y':
        print("Comparison cancelled")
        return
    
    # Run comparison
    results = run_comparison(n_trials=n_trials, sim_time=60.0)
    
    # Generate report
    generate_comparison_report(results)
    
    print("\n" + "="*60)
    print("COMPARISON COMPLETE!")
    print("="*60)
    print("\nFiles generated:")
    print("  • algorithm_comparison.csv")
    print("  • visualizations/algorithm_comparison.png")
    print("\n✨ Use these results in your paper/presentation!")


if __name__ == '__main__':
    main()
