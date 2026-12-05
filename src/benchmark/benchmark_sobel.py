
import cv2
import numpy as np
import time
import os
import csv
import statistics

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.cpu.sobel import sobel_cpu
from src.gpu.sobel_metal import sobel_gpu
INPUT_PATH = "assets/input/test.png"
CSV_PATH = "results/sobel_benchmark.csv"

WARMUP_RUNS = 3
MEASURED_RUNS = 10


def benchmark_function(function, image):
    times = []
    result = None

    for _ in range(MEASURED_RUNS):
        start = time.perf_counter()
        result, _ = function(image)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return result, statistics.median(times)


if __name__ == "__main__":

    image = cv2.imread(INPUT_PATH)

    if image is None:
        raise FileNotFoundError(f"Image not found: {INPUT_PATH}")

    print("\n========== SOBEL PERFORMANCE BENCHMARK ==========")
    print("Image dimensions:", image.shape)
    print("Warm-up runs:", WARMUP_RUNS)
    print("Measured runs:", MEASURED_RUNS)

    # Warm-up both implementations
    for _ in range(WARMUP_RUNS):
        sobel_cpu(image)
        sobel_gpu(image)

    # Measure CPU
    cpu_result, cpu_time = benchmark_function(sobel_cpu, image)

    # Measure GPU
    gpu_result, gpu_time = benchmark_function(sobel_gpu, image)

    # Verify correctness
    identical = np.array_equal(cpu_result, gpu_result)
    max_difference = int(np.max(cv2.absdiff(cpu_result, gpu_result)))

    # Calculate performance metrics
    total_pixels = image.shape[0] * image.shape[1]

    speedup = cpu_time / gpu_time
    cpu_throughput = (total_pixels / cpu_time) / 1_000_000
    gpu_throughput = (total_pixels / gpu_time) / 1_000_000

    print("\n--------------- RESULTS ----------------")
    print(f"CPU median time: {cpu_time:.6f} seconds")
    print(f"GPU median time: {gpu_time:.6f} seconds")
    print(f"Speedup: {speedup:.2f}x")
    print(f"CPU throughput: {cpu_throughput:.2f} MPixels/second")
    print(f"GPU throughput: {gpu_throughput:.2f} MPixels/second")
    print("Maximum pixel difference:", max_difference)
    print("Identical outputs:", identical)

    if not identical:
        print("WARNING: CPU and GPU outputs do not match.")

    # Save benchmark results
    os.makedirs("results", exist_ok=True)

    with open(CSV_PATH, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Operation",
            "Image Width",
            "Image Height",
            "CPU Median (seconds)",
            "GPU Median (seconds)",
            "Speedup",
            "CPU Throughput (MPixels/s)",
            "GPU Throughput (MPixels/s)",
            "Maximum Pixel Difference",
            "Identical Outputs"
        ])

        writer.writerow([
            "Sobel",
            image.shape[1],
            image.shape[0],
            cpu_time,
            gpu_time,
            speedup,
            cpu_throughput,
            gpu_throughput,
            max_difference,
            identical
        ])

    print("\nBenchmark saved:", CSV_PATH)
    print("==========================================")
