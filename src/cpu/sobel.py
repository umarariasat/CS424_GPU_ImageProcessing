
import cv2
import numpy as np
import time
import os


def sobel_cpu(image):
    start_time = time.perf_counter()

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Calculate horizontal and vertical gradients
    gradient_x = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3
    )

    gradient_y = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3
    )

    # Calculate edge magnitude
    magnitude = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    # Convert result to 8-bit image
    edges = np.clip(magnitude, 0, 255).astype(np.uint8)

    execution_time = time.perf_counter() - start_time

    return edges, execution_time


if __name__ == "__main__":
    input_path = "assets/input/test.png"
    output_path = "assets/output/sobel_cpu.png"

    image = cv2.imread(input_path)

    if image is None:
        raise FileNotFoundError(
            f"Image not found: {input_path}"
        )

    result, execution_time = sobel_cpu(image)

    os.makedirs("assets/output", exist_ok=True)
    cv2.imwrite(output_path, result)

    print("\n========== CPU SOBEL PROCESSING ==========")
    print("Status: Successful")
    print("Image dimensions:", image.shape)
    print("Execution time:", execution_time, "seconds")
    print("Output saved:", output_path)
    print("==========================================")
