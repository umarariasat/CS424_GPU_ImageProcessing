from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="GPU Image Processing | CS-424",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ------------------------------------------------------------
# LOAD PROCESSING FUNCTIONS
# ------------------------------------------------------------
try:
    from src.cpu.grayscale import grayscale_cpu
    from src.gpu.grayscale_metal import grayscale_gpu
    from src.cpu.sobel import sobel_cpu
    from src.gpu.sobel_metal import sobel_gpu
    from src.cpu.resize import resize_cpu
    from src.gpu.resize_metal import resize_gpu
except Exception as exc:
    st.error("The image-processing modules could not be imported.")
    st.exception(exc)
    st.stop()

# ------------------------------------------------------------
# STYLE
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    [data-testid="stHeader"] { background: rgba(245, 247, 251, 0.92); }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }
    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: linear-gradient(115deg, #172554, #312e81 65%, #5b21b6);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {
        color: white; font-size: 2rem; margin: 0 0 .35rem 0;
        font-weight: 750;
    }
    .hero p { color: #e0e7ff; margin: 0; font-size: 1rem; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e5eaf3;
        padding: 13px 15px; border-radius: 13px;
    }
    .section-note { color: #64748b; font-size: .92rem; }
    div.stButton > button[kind="primary"] {
        min-height: 3rem; font-weight: 650; border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def load_image(uploaded_file):
    """Return a BGR uint8 image from upload or the project default."""
    if uploaded_file is not None:
        raw = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)

    default_path = PROJECT_ROOT / "assets" / "input" / "test.png"
    if default_path.exists():
        return cv2.imread(str(default_path), cv2.IMREAD_COLOR)
    return None


def image_to_png_bytes(image: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("OpenCV could not encode this result as PNG.")
    return encoded.tobytes()


def call_cpu(operation, image, output_width, output_height):
    if operation == "Grayscale":
        result, reported_seconds = grayscale_cpu(image)
    elif operation == "Sobel Edge Detection":
        result, reported_seconds = sobel_cpu(image)
    else:
        result, reported_seconds = resize_cpu(image, output_width, output_height)
    return np.asarray(result), float(reported_seconds)


def call_gpu(operation, image, output_width, output_height):
    if operation == "Grayscale":
        result, reported_seconds = grayscale_gpu(image)
    elif operation == "Sobel Edge Detection":
        result, reported_seconds = sobel_gpu(image)
    else:
        result, reported_seconds = resize_gpu(image, output_width, output_height)
    return np.asarray(result), float(reported_seconds)


def run_operation(operation, image, output_width, output_height):
    cpu_result, cpu_seconds = call_cpu(operation, image, output_width, output_height)
    gpu_result, gpu_seconds = call_gpu(operation, image, output_width, output_height)
    return cpu_result, cpu_seconds, gpu_result, gpu_seconds


def validate_pair(cpu_result, gpu_result):
    if cpu_result.shape != gpu_result.shape:
        raise ValueError(
            f"CPU/GPU output dimensions differ: {cpu_result.shape} vs {gpu_result.shape}"
        )
    if cpu_result.dtype != gpu_result.dtype:
        raise ValueError(
            f"CPU/GPU output dtypes differ: {cpu_result.dtype} vs {gpu_result.dtype}"
        )
    if cpu_result.size == 0:
        raise ValueError("Processing returned an empty image.")


def format_time(seconds):
    return f"{seconds * 1000:.3f} ms"


def describe_performance(cpu_seconds, gpu_seconds):
    if cpu_seconds <= 0 or gpu_seconds <= 0:
        return "Speed comparison unavailable because a measured time was zero."
    ratio = cpu_seconds / gpu_seconds
    if ratio > 1:
        return f"GPU was {ratio:.2f}× faster based on the selected timing statistic."
    if ratio < 1:
        return f"CPU was {1 / ratio:.2f}× faster based on the selected timing statistic."
    return "CPU and GPU timings were equal."


def pixel_metrics(cpu_result, gpu_result):
    diff = cv2.absdiff(cpu_result, gpu_result)
    return {
        "max_difference": int(np.max(diff)),
        "mean_difference": float(np.mean(diff)),
        "differing_percentage": float(np.count_nonzero(diff) / diff.size * 100),
        "identical": bool(np.array_equal(cpu_result, gpu_result)),
    }


def benchmark(operation, image, output_width, output_height, warmups, repetitions):
    """
    Repeatedly call the project's CPU/GPU wrappers.

    The returned wrapper-reported durations are used for the primary comparison,
    because these functions already return execution times. Wall-clock durations
    are also collected around calls for transparency. Whether the wrappers' own
    timers include transfers/synchronization depends on their implementation.
    """
    cpu_reported, gpu_reported = [], []
    cpu_wall, gpu_wall = [], []
    cpu_output = gpu_output = None

    # Warm-up is deliberately separate and excluded from reported sample arrays.
    for _ in range(warmups):
        cpu_output, _ = call_cpu(operation, image, output_width, output_height)
        gpu_output, _ = call_gpu(operation, image, output_width, output_height)

    # Alternate execution order to reduce consistent order bias.
    for i in range(repetitions):
        if i % 2 == 0:
            t0 = time.perf_counter()
            cpu_output, cpu_t = call_cpu(operation, image, output_width, output_height)
            cpu_wall.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            gpu_output, gpu_t = call_gpu(operation, image, output_width, output_height)
            gpu_wall.append(time.perf_counter() - t0)
        else:
            t0 = time.perf_counter()
            gpu_output, gpu_t = call_gpu(operation, image, output_width, output_height)
            gpu_wall.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            cpu_output, cpu_t = call_cpu(operation, image, output_width, output_height)
            cpu_wall.append(time.perf_counter() - t0)

        cpu_reported.append(float(cpu_t))
        gpu_reported.append(float(gpu_t))

    validate_pair(cpu_output, gpu_output)
    metrics = pixel_metrics(cpu_output, gpu_output)

    rows = []
    for i, (ct, gt, cw, gw) in enumerate(
        zip(cpu_reported, gpu_reported, cpu_wall, gpu_wall), start=1
    ):
        rows.append({
            "Run": i,
            "CPU reported (ms)": ct * 1000,
            "GPU reported (ms)": gt * 1000,
            "CPU wrapper wall (ms)": cw * 1000,
            "GPU wrapper wall (ms)": gw * 1000,
            "Reported speedup (CPU/GPU)": ct / gt if gt > 0 else np.nan,
        })

    return cpu_output, gpu_output, pd.DataFrame(rows), metrics


def summary_stats(samples):
    arr = np.asarray(samples, dtype=float)
    return {
        "Median (ms)": float(np.median(arr) * 1000),
        "Mean (ms)": float(np.mean(arr) * 1000),
        "Min (ms)": float(np.min(arr) * 1000),
        "Max (ms)": float(np.max(arr) * 1000),
        "Std dev (ms)": float(np.std(arr, ddof=1) * 1000) if len(arr) > 1 else 0.0,
    }


# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>GPU-Based Parallel Image Processing</h1>
        <p>CPU vs Apple Metal GPU · Taichi · CS-424 Parallel and Distributed Computing</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write(
    "Run image-processing operations and compare CPU and Apple Metal GPU "
    "outputs, timing, and numerical accuracy."
)

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Processing Setup")
    operation = st.selectbox(
        "Processing operation",
        ["Grayscale", "Sobel Edge Detection", "Image Resizing"],
    )
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="If no image is uploaded, uses assets/input/test.png.",
    )

    output_width, output_height = 640, 426
    if operation == "Image Resizing":
        st.divider()
        st.subheader("Output dimensions")
        output_width = st.number_input(
            "Width (pixels)", min_value=1, max_value=7680, value=640, step=1
        )
        output_height = st.number_input(
            "Height (pixels)", min_value=1, max_value=4320, value=426, step=1
        )

    st.divider()
    execution_mode = st.radio(
        "Execution mode",
        ["Single Run", "Benchmark Mode"],
        help="Single Run demonstrates one execution. Benchmark Mode performs warm-ups and repeated measured calls.",
    )

    warmups = 2
    repetitions = 10
    if execution_mode == "Benchmark Mode":
        warmups = st.number_input(
            "Warm-up runs (excluded)", min_value=0, max_value=10, value=2, step=1
        )
        repetitions = st.number_input(
            "Measured repetitions", min_value=3, max_value=50, value=10, step=1
        )

    st.divider()
    st.subheader("Execution environment")
    st.markdown(
        """
        **Device:** Apple M1  
        **GPU backend:** Metal  
        **GPU framework:** Taichi  
        **CPU library:** OpenCV / NumPy
        """
    )
    st.caption(
        "GPU wrapper timing accuracy depends on its synchronization and timing boundaries. "
        "Warm-up excludes initial calls, not necessarily recurring allocation/dispatch costs."
    )

# ------------------------------------------------------------
# INPUT IMAGE
# ------------------------------------------------------------
image = load_image(uploaded_file)
if image is None:
    st.warning(
        "No readable input image found. Upload an image or place test.png in assets/input/."
    )
    st.stop()

if image.ndim != 3 or image.shape[2] != 3:
    st.error("Input could not be decoded as a 3-channel color image.")
    st.stop()

image_height, image_width = image.shape[:2]
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

st.subheader("Input image")
m1, m2, m3 = st.columns(3)
m1.metric("Width", f"{image_width:,} px")
m2.metric("Height", f"{image_height:,} px")
m3.metric("Total pixels", f"{image_width * image_height:,}")

input_col, details_col = st.columns([1.6, 1], vertical_alignment="center")
with input_col:
    st.image(image_rgb, caption="Original input", width="stretch")
with details_col:
    st.markdown("**Selected operation**")
    st.markdown(f"### {operation}")
    if operation == "Grayscale":
        st.write("Converts the color image into a single-channel grayscale image.")
    elif operation == "Sobel Edge Detection":
        st.write("Highlights edges using horizontal and vertical intensity gradients.")
    else:
        st.write(
            f"Resizes the image to **{int(output_width)} × {int(output_height)}** pixels."
        )
    st.info("Both implementations process the same source image.")

# Fingerprint settings/input so stale results are not misrepresented.
input_signature = (
    operation,
    image.shape,
    int(output_width),
    int(output_height),
    hash(image.tobytes()),
    execution_mode,
)

# ------------------------------------------------------------
# RUN
# ------------------------------------------------------------
st.divider()
run_col, note_col = st.columns([1, 2], vertical_alignment="center")
with run_col:
    run_clicked = st.button(
        "▶ Run Processing",
        type="primary",
        use_container_width=True,
    )
with note_col:
    if execution_mode == "Single Run":
        st.caption("Runs each implementation once; timings are a demonstration, not statistics.")
    else:
        st.caption(
            f"{int(warmups)} warm-up pair(s), followed by {int(repetitions)} measured CPU/GPU calls."
        )

if run_clicked:
    try:
        with st.spinner("Executing CPU and Metal GPU processing..."):
            if execution_mode == "Single Run":
                cpu_result, cpu_seconds, gpu_result, gpu_seconds = run_operation(
                    operation, image, int(output_width), int(output_height)
                )
                validate_pair(cpu_result, gpu_result)
                metrics = pixel_metrics(cpu_result, gpu_result)
                run_df = pd.DataFrame([{
                    "Run": 1,
                    "CPU reported (ms)": cpu_seconds * 1000,
                    "GPU reported (ms)": gpu_seconds * 1000,
                    "CPU wrapper wall (ms)": np.nan,
                    "GPU wrapper wall (ms)": np.nan,
                    "Reported speedup (CPU/GPU)": cpu_seconds / gpu_seconds
                    if gpu_seconds > 0 else np.nan,
                }])
                payload = {
                    "cpu_result": cpu_result,
                    "gpu_result": gpu_result,
                    "cpu_samples": [cpu_seconds],
                    "gpu_samples": [gpu_seconds],
                    "run_df": run_df,
                    "metrics": metrics,
                    "mode": execution_mode,
                }
            else:
                cpu_result, gpu_result, run_df, metrics = benchmark(
                    operation,
                    image,
                    int(output_width),
                    int(output_height),
                    int(warmups),
                    int(repetitions),
                )
                payload = {
                    "cpu_result": cpu_result,
                    "gpu_result": gpu_result,
                    "cpu_samples": run_df["CPU reported (ms)"].to_numpy() / 1000,
                    "gpu_samples": run_df["GPU reported (ms)"].to_numpy() / 1000,
                    "run_df": run_df,
                    "metrics": metrics,
                    "mode": execution_mode,
                }

        payload["operation"] = operation
        payload["input_signature"] = input_signature
        payload["input_shape"] = image.shape
        st.session_state["latest_result"] = payload

    except Exception as exc:
        st.error("Processing failed. Check the traceback.")
        st.exception(exc)

# ------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------
result = st.session_state.get("latest_result")
if result is not None:
    if result.get("input_signature") != input_signature:
        st.info("Input or settings changed. Run processing again to refresh results.")
    else:
        cpu_result = result["cpu_result"]
        gpu_result = result["gpu_result"]
        cpu_samples = np.asarray(result["cpu_samples"], dtype=float)
        gpu_samples = np.asarray(result["gpu_samples"], dtype=float)
        metrics = result["metrics"]

        st.divider()
        st.subheader("Processed outputs")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**CPU output**")
            st.image(cpu_result, clamp=True, width="stretch")
        with c2:
            st.markdown("**Apple Metal GPU output**")
            st.image(gpu_result, clamp=True, width="stretch")

        st.divider()
        st.subheader("Performance summary")
        cpu_stat = summary_stats(cpu_samples)
        gpu_stat = summary_stats(gpu_samples)
        cpu_median = float(np.median(cpu_samples))
        gpu_median = float(np.median(gpu_samples))
        speedup = cpu_median / gpu_median if gpu_median > 0 else None

        k1, k2, k3 = st.columns(3)
        k1.metric(
            "CPU median",
            format_time(cpu_median),
            help="Median of the wrapper-reported execution durations.",
        )
        k2.metric("GPU median", format_time(gpu_median))
        k3.metric("Median speedup (CPU/GPU)", f"{speedup:.2f}×" if speedup else "N/A")
        st.write(describe_performance(cpu_median, gpu_median))

        if result["mode"] == "Benchmark Mode":
            st.caption(
                "Warm-up calls are excluded from the recorded samples. Reported times come "
                "from the processing functions' returned durations. Wrapper wall times are "
                "also logged in the run table but include Python call overhead. Inspect the "
                "CPU/GPU function implementations to verify whether reported timers include "
                "allocation, transfers, and explicit Metal/Taichi synchronization."
            )
            st.markdown("**CPU timing statistics**")
            st.dataframe(pd.DataFrame([cpu_stat]), use_container_width=True, hide_index=True)
            st.markdown("**GPU timing statistics**")
            st.dataframe(pd.DataFrame([gpu_stat]), use_container_width=True, hide_index=True)

            chart_df = result["run_df"].set_index("Run")[
                ["CPU reported (ms)", "GPU reported (ms)"]
            ]
            st.markdown("**Per-run reported execution time**")
            st.line_chart(chart_df)
            st.markdown("**Per-run timing distribution**")
            st.bar_chart(chart_df)

            csv_bytes = result["run_df"].to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download benchmark CSV",
                data=csv_bytes,
                file_name=f"{operation.lower().replace(' ', '_')}_benchmark.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()
        st.subheader("Output accuracy")
        a1, a2, a3 = st.columns(3)
        a1.metric("Maximum pixel difference", metrics["max_difference"])
        a2.metric("Mean absolute difference", f'{metrics["mean_difference"]:.6f}')
        a3.metric("Differing values", f'{metrics["differing_percentage"]:.2f}%')

        if metrics["identical"]:
            st.success("CPU and GPU outputs are pixel-for-pixel identical.")
        else:
            st.warning(
                "Outputs differ at some pixel values. This can result from rounding, "
                "interpolation, or implementation-specific numerical behavior."
            )

        st.divider()
        st.subheader("Download processed images")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "⬇ Download CPU result",
                data=image_to_png_bytes(cpu_result),
                file_name=f"{operation.lower().replace(' ', '_')}_cpu.png",
                mime="image/png",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "⬇ Download GPU result",
                data=image_to_png_bytes(gpu_result),
                file_name=f"{operation.lower().replace(' ', '_')}_metal_gpu.png",
                mime="image/png",
                use_container_width=True,
            )

# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------
st.divider()
st.caption(
    "CS-424 · Parallel and Distributed Computing · "
    "Parallel Image Processing using Apple Metal GPU and Taichi"
)
