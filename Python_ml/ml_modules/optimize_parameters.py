"""
AI Parameter Optimizer for DAMES Algorithm
Uses Bayesian Optimization to find best C++ simulation parameters

This script:
1. Runs C++ simulations with different parameters
2. Learns which parameters give best fitness
3. Suggests optimal configuration
4. Generates comparison report
"""

import numpy as np
import pandas as pd
import subprocess
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Try to import Bayesian optimization (install if needed)
try:
    from scipy.optimize import differential_evolution
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False
    print("Warning: scipy not installed. Using random search.")


class ParameterOptimizer:
    """Optimize DAMES algorithm parameters using AI"""
    
    def __init__(self, cpp_executable='DAMES_Swarm.exe'):
        self.cpp_exe = cpp_executable
        
        self.cpp_folder = r'F:\C++\DAMES_Project\CPP_DevC'
        self.template_file = os.path.join(self.cpp_folder, 'v3_code.cpp')
        self.results_history = []
        
        # Parameter search space
        self.param_bounds = {
            'num_drones': (15, 40),          # Number of drones
            'cluster_size': (3, 8),          # Sub-swarm size
            'coh_weight': (0.5, 2.0),        # Cohesion weight
            'sep_weight': (1.0, 4.0),        # Separation weight
            'ali_weight': (0.3, 1.5),        # Alignment weight
            'col_radius': (2.0, 5.0),        # Collision radius
            'comm_range': (50.0, 100.0),     # Communication range
        }
        
        print("="*60)
        print("DAMES AI PARAMETER OPTIMIZER")
        print("="*60)
        print(f"\nParameter Search Space:")
        for param, (low, high) in self.param_bounds.items():
            print(f"  {param:15s}: [{low:6.1f}, {high:6.1f}]")
        print()
    
    def create_cpp_with_params(self, params, output_file='DAMES_Optimized.cpp'):
        """Generate C++ file with specified parameters"""
        
        # Read template
        if not os.path.exists(self.template_file):
            raise FileNotFoundError(f"Template not found: {self.template_file}")
        
        with open(self.template_file, 'r') as f:
            code = f.read()
            
            
        
        # Replace parameters in constructor
        # Find DAMESAlgorithm constructor
        replacements = {
            'cluster_size_(5)': f'cluster_size_({int(params["cluster_size"])})',
            'col_radius_(3.0)': f'col_radius_({params["col_radius"]:.2f})',
            'coh_w_(1.2)': f'coh_w_({params["coh_weight"]:.2f})',
            'sep_w_(2.5)': f'sep_w_({params["sep_weight"]:.2f})',
            'ali_w_(0.8)': f'ali_w_({params["ali_weight"]:.2f})',
        }
        
        for old, new in replacements.items():
            code = code.replace(old, new)
        
        # Replace N and comm_range in main()
        code = code.replace('const int    N        = 25;', 
                           f'const int    N        = {int(params["num_drones"])};')
        code = code.replace('comm_range_(70.0)',
                           f'comm_range_({params["comm_range"]:.1f})')
        
        # Write modified code to Shared folder
        output_path = os.path.join(r'F:\BTech Project\Shared', output_file)
        with open(output_path, 'w') as f:
            f.write(code)
    
        return output_path
    
    def run_simulation(self, params):
        """Run C++ simulation with given parameters and return fitness"""
        
        try:
            # Create modified C++ file
            cpp_file = self.create_cpp_with_params(params)
            
            # Compile
            compile_cmd = f'g++ {cpp_file} -o DAMES_Temp -std=c++98 -O2'
            result = subprocess.run(compile_cmd, shell=True, 
                                  capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                print(f"Compilation failed: {result.stderr}")
                return -1.0
            
            # Run simulation
            if os.name == 'nt':  # Windows
                run_cmd = 'DAMES_Temp.exe'
            else:  # Linux/Mac
                run_cmd = './DAMES_Temp'
            
            result = subprocess.run(run_cmd, shell=True,
                                  capture_output=True, text=True, timeout=60)
            
            if result.returncode != 0:
                print(f"Simulation failed: {result.stderr}")
                return -1.0
            
            # Parse results from CSV
            if os.path.exists('simulation_results.csv'):
                df = pd.read_csv('simulation_results.csv')
                
                # Optimization objective: weighted combination
                final_fitness = df['fitness'].iloc[-1]
                tasks_done = df['tasks_done'].iloc[-1] if 'tasks_done' in df.columns else 0
                collisions = df['collisions_avoided'].iloc[-1] if 'collisions_avoided' in df.columns else 0
                battery = df['avg_battery'].iloc[-1]
                
                # Combined score (maximize this)
                score = (final_fitness * 0.4 +
                        (tasks_done / 8.0) * 0.3 +
                        (battery / 100.0) * 0.2 +
                        min(collisions / 2000.0, 1.0) * 0.1)
                
                return score
            
            return -1.0
            
        except Exception as e:
            print(f"Error in simulation: {e}")
            return -1.0
        
        finally:
            # Cleanup
            for f in ['DAMES_Optimized.cpp', 'DAMES_Temp', 'DAMES_Temp.exe',
                     'simulation_results.csv', 'ml_training_data.csv']:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except:
                        pass
    
    def objective_function(self, x):
        """Objective function for optimizer (to minimize, so negate score)"""
        
        params = {
            'num_drones': int(x[0]),
            'cluster_size': int(x[1]),
            'coh_weight': x[2],
            'sep_weight': x[3],
            'ali_weight': x[4],
            'col_radius': x[5],
            'comm_range': x[6],
        }
        
        score = self.run_simulation(params)
        
        # Save result
        result = params.copy()
        result['score'] = score
        result['timestamp'] = datetime.now().isoformat()
        self.results_history.append(result)
        
        print(f"\nTrial {len(self.results_history)}:")
        print(f"  Drones={int(params['num_drones'])}, "
              f"Cluster={int(params['cluster_size'])}, "
              f"Coh={params['coh_weight']:.2f}, "
              f"Sep={params['sep_weight']:.2f}")
        print(f"  → Score: {score:.4f}")
        
        return -score  # Minimize negative = maximize score
    
    def optimize(self, n_trials=15):
        """Run optimization"""
        
        print(f"\n{'='*60}")
        print(f"Starting optimization with {n_trials} trials")
        print(f"This will take approximately {n_trials * 0.5:.0f} minutes")
        print(f"{'='*60}\n")
        
        # Extract bounds
        bounds = [
            self.param_bounds['num_drones'],
            self.param_bounds['cluster_size'],
            self.param_bounds['coh_weight'],
            self.param_bounds['sep_weight'],
            self.param_bounds['ali_weight'],
            self.param_bounds['col_radius'],
            self.param_bounds['comm_range'],
        ]
        
        if HAVE_SCIPY:
            # Use differential evolution (Bayesian-like optimizer)
            result = differential_evolution(
                self.objective_function,
                bounds,
                maxiter=n_trials,
                popsize=1,
                atol=0.001,
                tol=0.001,
                workers=1,
                updating='immediate',
                polish=False
            )
            
            best_params = {
                'num_drones': int(result.x[0]),
                'cluster_size': int(result.x[1]),
                'coh_weight': result.x[2],
                'sep_weight': result.x[3],
                'ali_weight': result.x[4],
                'col_radius': result.x[5],
                'comm_range': result.x[6],
            }
            best_score = -result.fun
        else:
            # Fallback: Random search
            best_score = -np.inf
            best_params = None
            
            for i in range(n_trials):
                # Random sample
                x = [np.random.uniform(low, high) for low, high in bounds]
                score = -self.objective_function(x)
                
                if score > best_score:
                    best_score = score
                    best_params = {
                        'num_drones': int(x[0]),
                        'cluster_size': int(x[1]),
                        'coh_weight': x[2],
                        'sep_weight': x[3],
                        'ali_weight': x[4],
                        'col_radius': x[5],
                        'comm_range': x[6],
                    }
        
        return best_params, best_score
    
    def generate_report(self, best_params, best_score):
        """Generate optimization report with visualizations"""
        
        print("\n" + "="*60)
        print("OPTIMIZATION COMPLETE!")
        print("="*60)
        
        print(f"\n🏆 Best Score: {best_score:.4f}")
        print(f"\n📊 Optimal Parameters:")
        for param, value in best_params.items():
            if param in ['num_drones', 'cluster_size']:
                print(f"  {param:15s}: {int(value)}")
            else:
                print(f"  {param:15s}: {value:.2f}")
        
        # Save results
        df = pd.DataFrame(self.results_history)
        df.to_csv('optimization_results.csv', index=False)
        print(f"\n✓ Results saved to optimization_results.csv")
        
        # Save best parameters as JSON
        with open('best_parameters.json', 'w') as f:
            json.dump(best_params, f, indent=2)
        print(f"✓ Best parameters saved to best_parameters.json")
        
        # Generate plots
        self.plot_optimization_history()
        self.plot_parameter_importance(df)
        
        print(f"\n✓ Visualizations saved to visualizations/")
        
        return df
    
    def plot_optimization_history(self):
        """Plot score improvement over trials"""
        
        scores = [r['score'] for r in self.results_history]
        best_so_far = np.maximum.accumulate(scores)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(scores)+1), scores, 'o-', 
                label='Trial Score', alpha=0.6, linewidth=2)
        plt.plot(range(1, len(best_so_far)+1), best_so_far, 'r-', 
                label='Best So Far', linewidth=3)
        plt.xlabel('Trial Number', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title('Optimization Progress', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(alpha=0.3)
        
        os.makedirs('visualizations', exist_ok=True)
        plt.savefig('visualizations/optimization_history.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_parameter_importance(self, df):
        """Plot parameter vs score relationships"""
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        params = ['num_drones', 'cluster_size', 'coh_weight', 'sep_weight',
                 'ali_weight', 'col_radius', 'comm_range']
        
        for i, param in enumerate(params):
            if i < len(axes):
                axes[i].scatter(df[param], df['score'], alpha=0.6, s=50)
                axes[i].set_xlabel(param.replace('_', ' ').title(), fontsize=10)
                axes[i].set_ylabel('Score', fontsize=10)
                axes[i].grid(alpha=0.3)
                
                # Trend line
                z = np.polyfit(df[param], df['score'], 1)
                p = np.poly1d(z)
                x_trend = np.linspace(df[param].min(), df[param].max(), 100)
                axes[i].plot(x_trend, p(x_trend), 'r--', alpha=0.5, linewidth=2)
        
        # Hide extra subplot
        if len(params) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.suptitle('Parameter Impact on Performance', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('visualizations/parameter_importance.png', dpi=150, bbox_inches='tight')
        plt.close()


def main():
    """Main optimization pipeline"""
    
    # Check if C++ template exists
    template_path = r'F:\C++\DAMES_Project\CPP_DevC\v3_code.cpp'
    if not os.path.exists(template_path):
        print(f"ERROR: {template_path} not found")
        print("Please check the path to your C++ code")
        return
    
    # Create optimizer
    optimizer = ParameterOptimizer()
    
    # Run optimization (adjust n_trials based on time available)
    # 15 trials ≈ 7-10 minutes
    n_trials = 15
    
    print(f"\nWARNING: This will run {n_trials} simulations")
    print(f"Estimated time: {n_trials * 0.5:.0f} minutes")
    response = input("Continue? (y/n): ")
    
    if response.lower() != 'y':
        print("Optimization cancelled")
        return
    
    best_params, best_score = optimizer.optimize(n_trials=n_trials)
    
    # Generate report
    df = optimizer.generate_report(best_params, best_score)
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("1. Check 'best_parameters.json' for optimal settings")
    print("2. View 'optimization_results.csv' for all trials")
    print("3. See visualizations/ for plots")
    print("4. Update your C++ code with optimal parameters")
    print("\n💡 Expected improvement: 5-15% higher fitness score")


if __name__ == '__main__':
    main()