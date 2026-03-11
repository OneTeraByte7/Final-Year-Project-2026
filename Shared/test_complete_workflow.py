"""Test the complete compilation and execution flow"""
import subprocess
import os
import time

print("="*70)
print("Complete Workflow Test")
print("="*70)

# Setup
gpp_path = r'D:\MinGW\bin\g++.exe'
cpp_file = r'F:\BTech Project\Shared\DAMES_Optimized.cpp'
temp_exe = r'F:\BTech Project\Shared\DAMES_Temp.exe'

compile_cmd = [
    gpp_path,
    '-g',
    cpp_file,
    '-o',
    temp_exe,
    '-std=gnu++98',
    '-O2'
]

env = os.environ.copy()
env['PATH'] = r'D:\MinGW\bin;' + env.get('PATH', '')

# Test 1: Compilation
print("\n[Step 1] Testing compilation...")
start = time.time()

try:
    result = subprocess.run(compile_cmd, 
                          capture_output=True, text=True, 
                          timeout=120, env=env)
    
    compile_time = time.time() - start
    print(f"  Compilation took {compile_time:.1f}s")
    
    if result.returncode == 0 and os.path.exists(temp_exe):
        size = os.path.getsize(temp_exe)
        print(f"  ✓ Success! ({size:,} bytes)")
    else:
        print(f"  ✗ Failed (return code: {result.returncode})")
        if result.stderr:
            print(f"  Error: {result.stderr[:200]}")
        exit(1)
        
except subprocess.TimeoutExpired:
    print("  ✗ Compilation timeout!")
    exit(1)

# Test 2: Execution
print("\n[Step 2] Testing execution...")
start = time.time()

try:
    result = subprocess.run([temp_exe],
                          capture_output=True, text=True, 
                          timeout=90,
                          cwd=r'F:\BTech Project\Shared',
                          env=env)
    
    exec_time = time.time() - start
    print(f"  Execution took {exec_time:.1f}s")
    
    if result.returncode == 0:
        print(f"  ✓ Success!")
        
        # Check if CSV was created
        csv_path = r'F:\BTech Project\Shared\simulation_results.csv'
        if os.path.exists(csv_path):
            print(f"  ✓ simulation_results.csv created")
            
            # Quick parse
            import pandas as pd
            df = pd.read_csv(csv_path)
            final_fitness = df['fitness'].iloc[-1]
            print(f"  ✓ Final fitness: {final_fitness:.4f}")
        else:
            print(f"  ✗ CSV file not created at expected location")
    else:
        print(f"  ✗ Failed (return code: {result.returncode})")
        if result.stderr:
            print(f"  Error: {result.stderr[:200]}")
        if result.stdout:
            print(f"  Output: {result.stdout[:200]}")
        exit(1)
        
except subprocess.TimeoutExpired:
    print("  ✗ Execution timeout!")
    exit(1)

print("\n" + "="*70)
print("✓✓✓ ALL TESTS PASSED ✓✓✓")
print("="*70)
print("\nYour optimization script should now work correctly!")
print("Run: python Python_ml/ml_modules/optimize_parameters.py")
