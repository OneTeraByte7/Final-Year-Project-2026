import subprocess
import os

os.chdir(r'F:\BTech Project\Shared')

# Try without -O2 first (optimization can hide errors)
cmd = r'D:\MinGW\bin\g++.exe DAMES_Optimized.cpp -o Test.exe -std=c++98'

print(f"Running: {cmd}\n")
print("="*60)

# Use Popen to capture all output
process = subprocess.Popen(
    cmd,
    shell=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)

stdout, stderr = process.communicate()

print(f"Return code: {process.returncode}\n")

print("STDOUT:")
print(repr(stdout))
print(f"Length: {len(stdout)}")
print(stdout if stdout else "(empty)")

print("\nSTDERR:")
print(repr(stderr))
print(f"Length: {len(stderr)}")
print(stderr if stderr else "(empty)")

# Also try to redirect to file
print("\n" + "="*60)
print("Trying with output redirect to file...")
os.system(r'D:\MinGW\bin\g++.exe DAMES_Optimized.cpp -o Test.exe -std=c++98 2> compile_errors.txt')

if os.path.exists('compile_errors.txt'):
    with open('compile_errors.txt', 'r') as f:
        errors = f.read()
        print(f"Errors from file ({len(errors)} chars):")
        print(errors[:2000])

if os.path.exists('Test.exe'):
    print("\n✓ Test.exe created successfully!")
else:
    print("\n✗ Test.exe NOT created")
