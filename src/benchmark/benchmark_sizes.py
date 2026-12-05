
import cv2
import numpy as np
import time
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.cpu.grayscale import grayscale_cpu
from src.gpu.grayscale_metal import grayscale_gpu

INPUT_IMAGE = ROOT / "assets/input/test.png"
RESULT_FILE = ROOT / "results/grayscale_size_comparison.csv"
OUTPUT_DIR = ROOT / "assets/output/benchmark_images"

WARMUP_RUNS = 3
BENCHMARK_RUNS = 10

# Image resolutions: width, height
IMAGE_SIZES = [
    (320, 213),
    (640, 426),
    (1280, 853),
    (1920, 1280)
]


def benchmark_size(image):
    height, width = image.shape[:2]

    # Warm-up
    for _ in range(WARMUP_RUNS):
        grayscale_cpu(image)
        grayscale_gpu(image)

    cpu_times = []
    gpu_times = []

    # CPU measurements
    for _ in range(BENCHMARK_RUNS):
        start = time.perf_counter()
        cpu_result, _ = grayscale_cpu(image)
        cpu_times.append(time.perf_counter() - start)

    # GPU measurements
    for _ in range(BENCHMARK_RUNS):
        start = time.perf_counter()
        gpu_result, _ = grayscale_gpu(image)
        gpu_times.append(time.perf_counter() - start)

    # Check correctness
    max_difference = np.max(cv2.absdiff(cpu_result, gpu_result))

    cpu_median = float(np.median(cpu_times))
    gpu_median = float(np.median(gpu_times))

    pixels = width * height

    return {
        "width": width,
        "height": height,
        "pixels": pixels,
        "cpu_time": cpu_median,
        "gpu_time": gpu_median,
        "speedup": cpu_median / gpu_median,
        "cpu_throughput": pixels / cpu_median / 1_000_000,
        "gpu_throughput": pixels / gpu_median / 1_000_000,
        "max_difference": int(max_difference),
        "cpu_image": cpu_result,
        "gpu_image": gpu_result
    }


def main():
    original = cv2.imread(str(INPUT_IMAGE))

    if original is None:
        raise FileNotFoundError(f"Image not found: {INPUT_IMAGE}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULT_FILE.parent, exist_ok=True)

    results = []

    print("\n========== IMAGE SIZE BENCHMARK ==========")

    for width, height in IMAGE_SIZES:
        resized = cv2.resize(original, (width, height))

        print(f"\nTesting {width} x {height}...")

        result = benchmark_size(resized)
        results.append(result)

        # Save CPU grayscale image
        cpu_path = OUTPUT_DIR / f"grayscale_cpu_{width}x{height}.png"
        cv2.imwrite(str(cpu_path), result["cpu_image"])

        # Save GPU grayscale image
        gpu_path = OUTPUT_DIR / f"grayscale_gpu_{width}x{height}.png"
        cv2.imwrite(str(gpu_path), result["gpu_image"])

        print(f"CPU time: {result['cpu_time']:.6f} seconds")
        print(f"GPU time: {result['gpu_time']:.6f} seconds")
        print(f"Speedup: {result['speedup']:.2f}x")
        print(f"Maximum pixel difference: {result['max_difference']}")
        print("CPU image saved:", cpu_path)
        print("GPU image saved:", gpu_path)

    # Save benchmark results to CSV
    csv_fields = [
        "width",
        "height",
        "pixels",
        "cpu_time",
        "gpu_time",
        "speedup",
        "cpu_throughput",
        "gpu_throughput",
        "max_difference"
    ]

    with open(RESULT_FILE, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()

        for result in results:
            writer.writerow({
                key: result[key] for key in csv_fields
            })

    print("\n========== FINAL SUMMARY ==========")

    for result in results:
        print(
            f"{result['width']}x{result['height']} | "
            f"CPU: {result['cpu_time']:.6f}s | "
            f"GPU: {result['gpu_time']:.6f}s | "
            f"Speedup: {result['speedup']:.2f}x"
        )

    print("\nCSV saved:", RESULT_FILE)
    print("All images saved in:", OUTPUT_DIR)
    print("===================================")


if __name__ == "__main__":
    main()
