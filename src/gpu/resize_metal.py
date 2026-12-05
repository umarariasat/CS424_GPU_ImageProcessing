
import taichi as ti
import numpy as np
import cv2
import time
import os

ti.init(arch=ti.metal)


@ti.kernel
def resize_kernel(
    image: ti.types.ndarray(dtype=ti.u8, ndim=3),
    output: ti.types.ndarray(dtype=ti.u8, ndim=3),
    input_height: ti.i32,
    input_width: ti.i32,
    output_height: ti.i32,
    output_width: ti.i32
):
    for y, x, c in ti.ndrange(output_height, output_width, 3):

        # Map output coordinates to source image coordinates
        src_y = (
            (ti.cast(y, ti.f32) + 0.5)
            * input_height / output_height - 0.5
        )

        src_x = (
            (ti.cast(x, ti.f32) + 0.5)
            * input_width / output_width - 0.5
        )

        # Clamp source coordinates to image boundaries
        src_y = ti.max(
            0.0,
            ti.min(ti.cast(input_height - 1, ti.f32), src_y)
        )

        src_x = ti.max(
            0.0,
            ti.min(ti.cast(input_width - 1, ti.f32), src_x)
        )

        # Calculate neighboring pixel coordinates
        y0 = ti.cast(ti.floor(src_y), ti.i32)
        x0 = ti.cast(ti.floor(src_x), ti.i32)

        y1 = ti.min(y0 + 1, input_height - 1)
        x1 = ti.min(x0 + 1, input_width - 1)

        # Calculate interpolation weights
        dy = src_y - ti.cast(y0, ti.f32)
        dx = src_x - ti.cast(x0, ti.f32)

        # Read four neighboring pixels
        p00 = ti.cast(image[y0, x0, c], ti.f32)
        p01 = ti.cast(image[y0, x1, c], ti.f32)
        p10 = ti.cast(image[y1, x0, c], ti.f32)
        p11 = ti.cast(image[y1, x1, c], ti.f32)

        # Bilinear interpolation
        top = p00 * (1.0 - dx) + p01 * dx
        bottom = p10 * (1.0 - dx) + p11 * dx

        value = top * (1.0 - dy) + bottom * dy

        # Round to nearest integer
        rounded_value = ti.floor(value + 0.5)

        output[y, x, c] = ti.cast(
            ti.min(255.0, ti.max(0.0, rounded_value)),
            ti.u8
        )


def resize_gpu(image, output_width=640, output_height=426):

    input_height, input_width, channels = image.shape

    output = np.zeros(
        (output_height, output_width, channels),
        dtype=np.uint8
    )

    # Synchronize before timing
    ti.sync()

    start_time = time.perf_counter()

    resize_kernel(
        image,
        output,
        input_height,
        input_width,
        output_height,
        output_width
    )

    # Wait for GPU kernel completion
    ti.sync()

    execution_time = time.perf_counter() - start_time

    return output, execution_time


if __name__ == "__main__":

    input_path = "assets/input/test.png"
    output_path = "assets/output/resize_gpu.png"

    image = cv2.imread(input_path)

    if image is None:
        raise FileNotFoundError(
            f"Image not found: {input_path}"
        )

    result, execution_time = resize_gpu(image)

    os.makedirs("assets/output", exist_ok=True)

    cv2.imwrite(output_path, result)

    print("\n========== GPU IMAGE RESIZING ==========")
    print("Backend: Apple Metal")
    print("GPU: Apple M1")
    print("Status: Successful")
    print("Original dimensions:", image.shape)
    print("Resized dimensions:", result.shape)
    print("Interpolation: Bilinear")
    print("Execution time:", execution_time, "seconds")
    print("Output saved:", output_path)
    print("========================================")
