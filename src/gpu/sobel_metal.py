
import taichi as ti
import numpy as np
import cv2
import time
import os

ti.init(arch=ti.metal)


@ti.func
def reflect101(position, length):
    if position < 0:
        position = -position
    elif position >= length:
        position = 2 * length - position - 2
    return position


@ti.kernel
def sobel_kernel(
    image: ti.types.ndarray(dtype=ti.u8, ndim=2),
    output: ti.types.ndarray(dtype=ti.u8, ndim=2),
    height: ti.i32,
    width: ti.i32
):
    for y, x in ti.ndrange(height, width):

        # Apply OpenCV BORDER_REFLECT_101 behaviour
        y_top = reflect101(y - 1, height)
        y_bottom = reflect101(y + 1, height)
        x_left = reflect101(x - 1, width)
        x_right = reflect101(x + 1, width)

        # Sobel X gradient
        gx = (
            -int(image[y_top, x_left])
            + int(image[y_top, x_right])
            - 2 * int(image[y, x_left])
            + 2 * int(image[y, x_right])
            - int(image[y_bottom, x_left])
            + int(image[y_bottom, x_right])
        )

        # Sobel Y gradient
        gy = (
            -int(image[y_top, x_left])
            - 2 * int(image[y_top, x])
            - int(image[y_top, x_right])
            + int(image[y_bottom, x_left])
            + 2 * int(image[y_bottom, x])
            + int(image[y_bottom, x_right])
        )

        magnitude = ti.sqrt(
            ti.cast(gx * gx + gy * gy, ti.f32)
        )

        output[y, x] = ti.cast(
            ti.min(255.0, ti.max(0.0, magnitude)),
            ti.u8
        )


def sobel_gpu(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape
    output = np.zeros((height, width), dtype=np.uint8)

    ti.sync()
    start_time = time.perf_counter()

    sobel_kernel(gray, output, height, width)

    ti.sync()
    execution_time = time.perf_counter() - start_time

    return output, execution_time


if __name__ == "__main__":
    input_path = "assets/input/test.png"
    output_path = "assets/output/sobel_gpu.png"

    image = cv2.imread(input_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {input_path}")

    result, execution_time = sobel_gpu(image)

    os.makedirs("assets/output", exist_ok=True)
    cv2.imwrite(output_path, result)

    print("\n========== GPU SOBEL PROCESSING ==========")
    print("Backend: Apple Metal")
    print("GPU: Apple M1")
    print("Border handling: BORDER_REFLECT_101")
    print("Status: Successful")
    print("Image dimensions:", image.shape)
    print("Execution time:", execution_time, "seconds")
    print("Output saved:", output_path)
    print("==========================================")
