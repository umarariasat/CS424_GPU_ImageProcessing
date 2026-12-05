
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

from src.cpu.resize import resize_cpu
from src.gpu.resize_metal import resize_gpu

INPUT_PATH = "assets/input/test.png"
CSV_PATH = "results/resize_benchmark.csv"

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

    print("\n========== RESIZING PERFORMANCE BENCHMARK ==========")
    print("Original dimensions:", image.shape)
    print("Output dimensions: 640 x 426")
    print("Warm-up runs:", WARMUP_RUNS)
    print("Measured runs:", MEASURED_RUNS)

    # Warm-up
    for _ in range(WARMUP_RUNS):
        resize_cpu(image)
        resize_gpu(image)

    # Benchmark CPU and GPU
    cpu_result, cpu_time = benchmark_function(resize_cpu, image)
    gpu_result, gpu_time = benchmark_function(resize_gpu, image)

    # Output comparison
    diff = cv2.absdiff(cpu_result, gpu_result)

    max_difference = int(np.max(diff))
    average_difference = float(np.mean(diff))
    differing_percentage = float(
        np.count_nonzero(diff) / diff.size * 100
    )

    # Performance metrics
    output_pixels = cpu_result.shape[0] * cpu_result.shape[1]

    speedup = cpu_time / gpu_time

    cpu_throughput = (
        output_pixels / cpu_time
    ) / 1_000_000

    gpu_throughput = (
        output_pixels / gpu_time
    ) / 1_000_000

    print("\n--------------- RESULTS ----------------")
    print(f"CPU median time: {cpu_time:.6f} seconds")
    print(f"GPU median time: {gpu_time:.6f} seconds")
    print(f"Speedup: {speedup:.2f}x")
    print(f"CPU throughput: {cpu_throughput:.2f} MPixels/second")
    print(f"GPU throughput: {gpu_throughput:.2f} MPixels/second")

    print("\n----------- OUTPUT ACCURACY ------------")
    print("Maximum pixel difference:", max_difference)
    print("Average pixel difference:", average_difference)
    print("Differing values percentage:", differing_percentage)
    print("Identical outputs:", np.array_equal(cpu_result, gpu_result))

    # Save benchmark results
    os.makedirs("results", exist_ok=True)

    with open(CSV_PATH, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Operation",
            "Input Width",
            "Input Height",
            "Output Width",
            "Output Height",
            "CPU Median (seconds)",
            "GPU Median (seconds)",
            "Speedup",
            "CPU Throughput (MPixels/s)",
            "GPU Throughput (MPixels/s)",
            "Maximum Pixel Difference",
            "Average Pixel Difference",
            "Differing Values Percentage"
        ])

        writer.writerow([
            "Bilinear Resizing",
            image.shape[1],
            image.shape[0],
            cpu_result.shape[1],
            cpu_result.shape[0],
            cpu_time,
            gpu_time,
            speedup,
            cpu_throughput,
            gpu_throughput,
            max_difference,
            average_difference,
            differing_percentage
        ])

    print("\nBenchmark saved:", CSV_PATH)
    print("=========================================")
