
import time
import subprocess
import sys
import platform
import statistics
import csv
from pathlib import Path

# Number of benchmark trials
TRIALS = 5
results = []

# Project directory
ROOT = Path(__file__).resolve().parent

print("AIP-04 Pipeline Performance Test")
print("=" * 45)

print("Operating System:", platform.platform())
print("Processor:", platform.processor())
print("Python Version:", platform.python_version())

for trial in range(1, TRIALS + 1):

    print(f"\nRunning Trial {trial}...")

    start = time.perf_counter()

    subprocess.run(
        [sys.executable, "main.py"],
        cwd=ROOT,
        check=True
    )

    end = time.perf_counter()

    elapsed = end - start
    results.append(elapsed)

    print(f"Trial {trial}: {elapsed:.4f} seconds")

# Calculate actual statistics
mean_time = statistics.mean(results)
median_time = statistics.median(results)
std_time = statistics.stdev(results)

print("\n" + "=" * 45)
print("PERFORMANCE TEST RESULTS")
print("=" * 45)

print(f"Mean: {mean_time:.4f} seconds")
print(f"Median: {median_time:.4f} seconds")
print(f"Minimum: {min(results):.4f} seconds")
print(f"Maximum: {max(results):.4f} seconds")
print(f"Standard Deviation: {std_time:.4f} seconds")

# Save actual measured results
output = ROOT / "outputs" / "tables"
output.mkdir(parents=True, exist_ok=True)

with open(
    output / "processing_time.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["trial", "seconds"])

    for index, elapsed in enumerate(results, 1):
        writer.writerow([index, elapsed])

print("\nResults saved to processing_time.csv")
