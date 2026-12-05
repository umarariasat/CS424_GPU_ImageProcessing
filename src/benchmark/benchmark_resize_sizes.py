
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

WARMUP_RUNS = 3
MEASURED_RUNS = 10

# (width, height)
SIZES = [
    (320, 213),
    (640, 426),
    (1280, 853),
    (1920, 1280),
    (2560, 1706),
    (3840, 2560)
]


def benchmark_function(function, image, width, height):
    times = []
    result = None

    for _ in range(MEASURED_RUNS):
        start = time.perf_counter()

        result, _ = function(image, width, height)

        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return result, statistics.median(times)


if __name__ == "__main__":

    image = cv2.imread(INPUT_PATH)

    if image is None:
        raise FileNotFoundError(f"Image not found: {INPUT_PATH}")

    os.makedirs("results", exist_ok=True)
    output_dir = "assets/output/resize_benchmark_images"
    os.makedirs(output_dir, exist_ok=True)

    csv_path = "results/resize_size_comparison.csv"

    results = []

    print("\n========== RESIZING SIZE COMPARISON ==========")
    print("Original dimensions:", image.shape)
    print("Warm-up runs:", WARMUP_RUNS)
    print("Measured runs:", MEASURED_RUNS)

    for width, height in SIZES:

        print(f"\nTesting resolution: {width} x {height}")

        # Warm-up
        for _ in range(WARMUP_RUNS):
            resize_cpu(image, width, height)
            resize_gpu(image, width, height)

        # CPU benchmark
        cpu_result, cpu_time = benchmark_function(
            resize_cpu, image, width, height
        )

        # GPU benchmark
        gpu_result, gpu_time = benchmark_function(
            resize_gpu, image, width, height
        )

        # Accuracy comparison
        diff = cv2.absdiff(cpu_result, gpu_result)

        max_difference = int(np.max(diff))
        average_difference = float(np.mean(diff))
        differing_percentage = float(
            np.count_nonzero(diff) / diff.size * 100
        )

        # Performance metrics
        output_pixels = width * height

        speedup = cpu_time / gpu_time

        cpu_throughput = (
            output_pixels / cpu_time
        ) / 1_000_000

        gpu_throughput = (
            output_pixels / gpu_time
        ) / 1_000_000

        # Save images
        cv2.imwrite(
            f"{output_dir}/resize_cpu_{width}x{height}.png",
            cpu_result
        )

        cv2.imwrite(
            f"{output_dir}/resize_gpu_{width}x{height}.png",
            gpu_result
        )

        results.append([
            width,
            height,
            cpu_time,
            gpu_time,
            speedup,
            cpu_throughput,
            gpu_throughput,
            max_difference,
            average_difference,
            differing_percentage
        ])

        faster = "GPU" if speedup > 1 else "CPU"

        print(f"CPU median: {cpu_time:.6f} seconds")
        print(f"GPU median: {gpu_time:.6f} seconds")
        print(f"Speedup: {speedup:.2f}x")
        print(f"Faster: {faster}")
        print(f"Maximum pixel difference: {max_difference}")
        print(f"Average pixel difference: {average_difference:.6f}")
        print(f"Differing values: {differing_percentage:.2f}%")

    # Save CSV
    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Width",
            "Height",
            "CPU Median (seconds)",
            "GPU Median (seconds)",
            "Speedup",
            "CPU Throughput (MPixels/s)",
            "GPU Throughput (MPixels/s)",
            "Maximum Pixel Difference",
            "Average Pixel Difference",
            "Differing Values Percentage"
        ])

        writer.writerows(results)

    print("\n============== FINAL SUMMARY ==============")
    print(
        f"{'Resolution':<15}"
        f"{'CPU (ms)':<13}"
        f"{'GPU (ms)':<13}"
        f"{'Speedup':<12}"
        f"{'Faster'}"
    )

    for row in results:
        width, height = row[0], row[1]
        cpu_time, gpu_time, speedup = row[2], row[3], row[4]

        faster = "GPU" if speedup > 1 else "CPU"

        print(
            f"{width}x{height:<10}"
            f"{cpu_time * 1000:<13.3f}"
            f"{gpu_time * 1000:<13.3f}"
            f"{speedup:<12.2f}x"
            f"{faster}"
        )

    print("\nCSV saved:", csv_path)
    print("Output images saved:", output_dir)
    print("============================================")
