
import taichi as ti
import numpy as np
import cv2
import time
import os

# Force Taichi to use Apple's Metal GPU
ti.init(arch=ti.metal)

@ti.kernel
def grayscale_kernel(
    image: ti.types.ndarray(dtype=ti.u8, ndim=3),
    output: ti.types.ndarray(dtype=ti.u8, ndim=2),
    height: ti.i32,
    width: ti.i32
):
    for y, x in ti.ndrange(height, width):
        blue = ti.cast(image[y, x, 0], ti.f32)
        green = ti.cast(image[y, x, 1], ti.f32)
        red = ti.cast(image[y, x, 2], ti.f32)

        gray = 0.114 * blue + 0.587 * green + 0.299 * red

        output[y, x] = ti.cast(ti.min(255.0, ti.max(0.0, gray)), ti.u8)


def grayscale_gpu(image):
    height, width, _ = image.shape
    output = np.zeros((height, width), dtype=np.uint8)

    ti.sync()
    start_time = time.perf_counter()

    grayscale_kernel(image, output, height, width)
    ti.sync()

    execution_time = time.perf_counter() - start_time

    return output, execution_time


if __name__ == "__main__":
    input_path = "assets/input/test.png"
    output_path = "assets/output/grayscale_gpu.png"

    image = cv2.imread(input_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {input_path}")

    result, execution_time = grayscale_gpu(image)

    os.makedirs("assets/output", exist_ok=True)
    cv2.imwrite(output_path, result)

    print("\n========== GPU IMAGE PROCESSING ==========")
    print("Backend: Apple Metal")
    print("GPU: Apple M1")
    print("Status: Successful")
    print("Image dimensions:", image.shape)
    print("Execution time:", execution_time, "seconds")
    print("Output saved:", output_path)
    print("==========================================")
