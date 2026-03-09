"""
Simple Parameter Suggestions for DAMES Algorithm
Generates parameter combinations to test manually
"""
import os
import numpy as np
import json
from datetime import datetime

# Parameter search space
PARAM_BOUNDS = {
    'num_drones': (20, 30),          # Number of drones
    'cluster_size': (4, 6),          # Sub-swarm size
    'coh_weight': (0.8, 1.5),        # Cohesion weight
    'sep_weight': (2.0, 3.5),        # Separation weight
    'ali_weight': (0.5, 1.2),        # Alignment weight
    'col_radius': (2.5, 4.0),        # Collision radius
    'comm_range': (60.0, 85.0),      # Communication range
}

def generate_parameter_sets(n_sets=10):
    """Generate diverse parameter combinations"""
    
    print("=" * 60)
    print("DAMES PARAMETER SUGGESTIONS")
    print("=" * 60)
    print(f"\nGenerating {n_sets} parameter combinations to test...\n")
    
    param_sets = []
    
    # Include baseline (current settings)
    baseline = {
        'name': 'Baseline',
        'num_drones': 25,
        'cluster_size': 5,
        'coh_weight': 1.2,
        'sep_weight': 2.5,
        'ali_weight': 0.8,
        'col_radius': 3.0,
        'comm_range': 70.0,
    }
    param_sets.append(baseline)
    print(f"Set 1 (Baseline - Current Settings):")
    print(f"  Drones: {baseline['num_drones']}")
    print(f"  Cluster Size: {baseline['cluster_size']}")
    print(f"  Cohesion: {baseline['coh_weight']:.2f}, Separation: {baseline['sep_weight']:.2f}, Alignment: {baseline['ali_weight']:.2f}")
    print(f"  Collision Radius: {baseline['col_radius']:.2f}, Comm Range: {baseline['comm_range']:.1f}")
    print()
    
    # Generate random variations
    for i in range(n_sets - 1):
        params = {
            'name': f'Variant_{i+1}',
            'num_drones': int(np.random.uniform(*PARAM_BOUNDS['num_drones'])),
            'cluster_size': int(np.random.uniform(*PARAM_BOUNDS['cluster_size'])),
            'coh_weight': round(np.random.uniform(*PARAM_BOUNDS['coh_weight']), 2),
            'sep_weight': round(np.random.uniform(*PARAM_BOUNDS['sep_weight']), 2),
            'ali_weight': round(np.random.uniform(*PARAM_BOUNDS['ali_weight']), 2),
            'col_radius': round(np.random.uniform(*PARAM_BOUNDS['col_radius']), 2),
            'comm_range': round(np.random.uniform(*PARAM_BOUNDS['comm_range']), 1),
        }
        param_sets.append(params)
        
        print(f"Set {i+2} (Variant {i+1}):")
        print(f"  Drones: {params['num_drones']}")
        print(f"  Cluster Size: {params['cluster_size']}")
        print(f"  Cohesion: {params['coh_weight']:.2f}, Separation: {params['sep_weight']:.2f}, Alignment: {params['ali_weight']:.2f}")
        print(f"  Collision Radius: {params['col_radius']:.2f}, Comm Range: {params['comm_range']:.1f}")
        print()
    
    # Create timestamped results directory
    timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    results_dir = os.path.join('F:/BTech Project/testing_results', timestamp)
    os.makedirs(results_dir, exist_ok=True)
    
    # Save to file
    output = {
        'generated_at': datetime.now().isoformat(),
        'parameter_sets': param_sets,
        'instructions': 'Manually update v3_code.cpp with each set and record results'
    }
    
    json_path = os.path.join(results_dir, 'parameter_suggestions.json')
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print("=" * 60)
    print("INSTRUCTIONS:")
    print("=" * 60)
    print("1. For each parameter set above:")
    print("   - Open v3_code.cpp in Dev-C++")
    print("   - Update the parameters in DAMESAlgorithm constructor:")
    print("     • cluster_size_(X)")
    print("     • col_radius_(X.X)")
    print("     • coh_w_(X.X)")
    print("     • sep_w_(X.X)")
    print("     • ali_w_(X.X)")
    print("     • comm_range_(XX.X)")
    print("   - Update N in main(): const int N = XX;")
    print("   - Compile and run")
    print("   - Note the final fitness score")
    print()
    print("2. Compare results to find best configuration")
    print()
    print(f"✓ Parameter sets saved to: {json_path}")
    print()
    
    # Create a comparison table template
    create_results_template(param_sets, results_dir)

def create_results_template(param_sets, results_dir):
    """Create a template for recording results"""
    
    txt_path = os.path.join(results_dir, 'parameter_test_results.txt')
    with open(txt_path, 'w') as f:
        f.write("DAMES Parameter Testing Results\n")
        f.write("=" * 80 + "\n\n")
        f.write("Record your results for each parameter set:\n\n")
        
        for params in param_sets:
            f.write(f"\n{params['name']}:\n")
            f.write(f"  Drones: {params['num_drones']}, Cluster: {params['cluster_size']}\n")
            f.write(f"  Coh: {params['coh_weight']:.2f}, Sep: {params['sep_weight']:.2f}, Ali: {params['ali_weight']:.2f}\n")
            f.write(f"  Col Radius: {params['col_radius']:.2f}, Comm: {params['comm_range']:.1f}\n")
            f.write(f"  Final Fitness: _______\n")
            f.write(f"  Tasks Done: ___ / 8\n")
            f.write(f"  Battery Left: _____%\n")
            f.write(f"  Collisions Avoided: _____\n")
            f.write(f"  Notes: ________________________________________________\n")
    
    print(f"✓ Results template saved to: {txt_path}")
    print(f"\n✓ All files saved to: testing_results/{os.path.basename(results_dir)}/")
    print()

if __name__ == '__main__':
    np.random.seed(42)  # For reproducibility
    generate_parameter_sets(n_sets=10)
