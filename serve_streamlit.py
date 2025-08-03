import shlex
import subprocess
from pathlib import Path
import modal

# Paths
STREAMLIT_LOCAL = Path(__file__).parent / "app.py"
STREAMLIT_REMOTE = "/root/app.py"
MODEL_LOCAL = Path(__file__).parent / "bikes_vs_cars_efficientnet.keras"
MODEL_REMOTE = "/root/bikes_vs_cars_efficientnet.keras"

# Build the image with the needed Python packages and add local files
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "streamlit",           # matches Modal example base versioning
        "tensorflow",  # adjust if your model requires a specific TF version
        "Pillow",
        "numpy"
    )
    .add_local_file(STREAMLIT_LOCAL, STREAMLIT_REMOTE)
    .add_local_file(MODEL_LOCAL, MODEL_REMOTE)
)

# Name the app (optional name)
app = modal.App(name="bikes-vs-cars-classifier", image=image)

# Expose Streamlit as a web server on port 8000
@app.function()
@modal.concurrent(max_inputs=100)
@modal.web_server(8000)
def run():
    # Streamlit must bind to 0.0.0.0 to be reachable externally. Disable CORS/XSRF if needed.
    cmd = (
        f"streamlit run {shlex.quote(STREAMLIT_REMOTE)} "
        "--server.port 8000 "
        "--server.address 0.0.0.0 "
        "--server.enableCORS=false "
        "--server.enableXsrfProtection=false"
    )
    subprocess.Popen(cmd, shell=True)
