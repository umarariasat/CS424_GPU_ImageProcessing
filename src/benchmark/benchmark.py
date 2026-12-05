
import cv2
import numpy as np
import time
import os
import csv
import sys
from pathlib import Path

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.cpu.grayscale import grayscale_cpu
from src.gpu.grayscale_metal import grayscale_gpu

INPUT_IMAGE = ROOT / "assets/input/test.png"
RESULT_FILE = ROOT / "results/grayscale_benchmark.csv"

WARMUP_RUNS = 3
BENCHMARK_RUNS = 10


def measure_cpu(image):
    start = time.perf_counter()
    result, _ = grayscale_cpu(image)
    elapsed = time.perf_counter() - start
    return result, elapsed

def measure_gpu(image):
    start = time.perf_counter()
    result, _ = grayscale_gpu(image)
    elapsed = time.perf_counter() - start
    return result, elapsed

def benchmark():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {INPUT_IMAGE}")

    height, width = image.shape[:2]
    total_pixels = height * width

    print("\n========== PERFORMANCE BENCHMARK ==========")
    print(f"Image dimensions: {width} x {height}")
    print(f"Total pixels: {total_pixels:,}")
    print(f"Warm-up runs: {WARMUP_RUNS}")
    print(f"Benchmark runs: {BENCHMARK_RUNS}")

    # Warm-up both implementations
    print("\nWarming up CPU and GPU...")

    for _ in range(WARMUP_RUNS):
        measure_cpu(image)
        measure_gpu(image)

    cpu_times = []
    gpu_times = []

    print("Running CPU benchmark...")

    for _ in range(BENCHMARK_RUNS):
        _, elapsed = measure_cpu(image)
        cpu_times.append(elapsed)

    print("Running GPU benchmark...")

    for _ in range(BENCHMARK_RUNS):
        _, elapsed = measure_gpu(image)
        gpu_times.append(elapsed)

    cpu_median = float(np.median(cpu_times))
    gpu_median = float(np.median(gpu_times))

    speedup = cpu_median / gpu_median

    cpu_throughput = total_pixels / cpu_median / 1_000_000
    gpu_throughput = total_pixels / gpu_median / 1_000_000

    print("\n========== BENCHMARK RESULTS ==========")
    print(f"CPU median time: {cpu_median:.6f} seconds")
    print(f"GPU median time: {gpu_median:.6f} seconds")
    print(f"Speedup (CPU/GPU): {speedup:.3f}x")
    print(f"CPU throughput: {cpu_throughput:.2f} MPixels/sec")
    print(f"GPU throughput: {gpu_throughput:.2f} MPixels/sec")

    if speedup > 1:
        print("Result: GPU is faster.")
    elif speedup < 1:
        print("Result: CPU is faster.")
    else:
        print("Result: Both have equal median execution time.")

    print("=======================================")

    # Save results
    os.makedirs(RESULT_FILE.parent, exist_ok=True)

    with open(RESULT_FILE, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Implementation",
            "Median Time (seconds)",
            "Throughput (MPixels/sec)"
        ])

        writer.writerow(["CPU", cpu_median, cpu_throughput])
        writer.writerow(["GPU Metal", gpu_median, gpu_throughput])

    print(f"\nResults saved to: {RESULT_FILE}")


if __name__ == "__main__":
    benchmark()

