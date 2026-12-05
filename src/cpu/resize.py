
import cv2
import time
import os


def resize_cpu(image, output_width=640, output_height=426):
    start_time = time.perf_counter()

    resized = cv2.resize(
        image,
        (output_width, output_height),
        interpolation=cv2.INTER_LINEAR
    )

    execution_time = time.perf_counter() - start_time

    return resized, execution_time


if __name__ == "__main__":
    input_path = "assets/input/test.png"
    output_path = "assets/output/resize_cpu.png"

    image = cv2.imread(input_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {input_path}")

    result, execution_time = resize_cpu(image)

    os.makedirs("assets/output", exist_ok=True)
    cv2.imwrite(output_path, result)

    print("\n========== CPU IMAGE RESIZING ==========")
    print("Status: Successful")
    print("Original dimensions:", image.shape)
    print("Resized dimensions:", result.shape)
    print("Interpolation: Bilinear")
    print("Execution time:", execution_time, "seconds")
    print("Output saved:", output_path)
    print("========================================")
