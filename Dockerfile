FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime


RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    swig \
    ffmpeg \
    xvfb \
    git \
    build-essential \
    libgl1 \
    libegl1 \
    libgl1-mesa-glx \
    libosmesa6 \
    libglew-dev \
    libglfw3 \
    libx11-dev \
    mesa-utils \
    mesa-utils-extra \
    mesa-common-dev \
    libgl1-mesa-dri \
    libegl-mesa0 \
    libegl1-mesa-dev \
    pkg-config \
    libglvnd-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


RUN mkdir -p /app/logs /app/videos /app/models /app/tensorboard_logs /app/src /app/checkpoints /usr/share/glvnd/egl_vendor.d


RUN echo '{ \
    "file_format_version" : "1.0.0", \
    "ICD" : { \
        "library_path" : "libEGL_nvidia.so.0" \
    } \
    }' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json


ENV MUJOCO_GL=egl
ENV PYOPENGL_PLATFORM=egl
ENV NVIDIA_DRIVER_CAPABILITIES=all

ENV LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu/dri:/usr/lib/dri:${LD_LIBRARY_PATH}"
ENV PYTHONUNBUFFERED=1

# Copy all required source files
COPY src/SAC.py /app/src/SAC.py
COPY src/TQC.py /app/src/TQC.py
COPY src/train.py /app/src/train.py
COPY src/replay_buffer.py /app/src/replay_buffer.py
COPY src/utils.py /app/src/utils.py

# Set command to run the training script with TQC agent
CMD ["python3", "src/train.py", "--agent", "tqc"]

# Build using
# hare build -t agt53/sac .
# Run using
# hare run --rm --gpus device=7 -v "$(pwd)":/app --workdir /app     -e NVIDIA_DRIVER_CAPABILITIES=all,graphics     agt53/sac