
import cv2
import numpy as np
import time
import os


def grayscale_cpu(image):

    start_time = time.perf_counter()

    # Extract BGR channels
    blue = image[:, :, 0].astype(np.float32)
    green = image[:, :, 1].astype(np.float32)
    red = image[:, :, 2].astype(np.float32)

    # Convert color pixels into grayscale
    gray = (
        0.114 * blue +
        0.587 * green +
        0.299 * red
    )

    gray = np.clip(gray, 0, 255).astype(np.uint8)

    execution_time = time.perf_counter() - start_time

    return gray, execution_time


if __name__ == "__main__":

    input_path = "assets/input/test.png"
    output_path = "assets/output/grayscale_cpu.png"

    # Load image
    image = cv2.imread(input_path)

    if image is None:
        raise FileNotFoundError(
            f"Image not found or unreadable: {input_path}"
        )

    # Process image
    result, execution_time = grayscale_cpu(image)

    # Save result
    os.makedirs("assets/output", exist_ok=True)
    cv2.imwrite(output_path, result)

    print("\n========== CPU IMAGE PROCESSING ==========")
    print("Status: Successful")
    print("Image dimensions:", image.shape)
    print("Execution time:", execution_time, "seconds")
    print("Output saved:", output_path)
    print("==========================================")
