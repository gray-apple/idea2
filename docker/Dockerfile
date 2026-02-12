# Trellis2 generator with vLLM for image edit selection
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

LABEL name="trellis2-gen" maintainer="404gen"

# Install docker dependencies
# Installing python 3.11, enabling channel
RUN apt update -y &&  \
    apt-get install software-properties-common -y &&  \
    apt update -y &&  \
    add-apt-repository ppa:deadsnakes/ppa -y &&  \
    apt update -y  &&\
    apt install -y wget gnupg curl

# Add NVIDIA repo for CUDA 12.8
RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    rm cuda-keyring_1.1-1_all.deb

RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    cmake \
    lld \
    zstd \
    ninja-build \
    python3.11  \
    python3.11-venv \
    python3.11-dev \
    python3-pip  \
    python3-wheel \
    python3-pybind11 \
    pybind11-dev \
    libjpeg-dev  \
    zlib1g-dev \
    cuda-toolkit-12-8 \
    cuda-nvcc-12-8 \
    cuda-libraries-dev-12-8 \
    cuda-nvtx-12-8 \
    cuda-compat-12-8 \
    && rm -rf /var/lib/apt/lists/*

# rebinding names for python, pip, gcc, g++
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 120 &&  \
    update-alternatives --install /usr/bin/python python /usr/bin/python3 120

# Set environment variables
ENV LD_LIBRARY_PATH=/usr/lib64:$LD_LIBRARY_PATH

# Set CUDA environment variables
# Add cuda-compat to LD_LIBRARY_PATH for PTX compatibility
ENV CUDA_HOME=/usr/local/cuda-12.8
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/compat:$LD_LIBRARY_PATH
ENV TORCH_CUDA_ARCH_LIST="8.9;9.0;10.0;12.0"
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Upgrade pip
RUN python -m ensurepip --upgrade && python -m pip install --upgrade pip

# --- VLLM ENVIRONMENT (ISOLATED) ---
# Create virtual environment at /opt/vllm-env
RUN python3.11 -m venv /opt/vllm-env

# Install vLLM requirements in isolated environment
RUN /opt/vllm-env/bin/pip install --upgrade pip
COPY docker/requirements.vllm.txt /tmp/requirements.vllm.txt
RUN /opt/vllm-env/bin/pip install --no-build-isolation -r /tmp/requirements.vllm.txt

# --- BASE ENVIRONMENT (For Trellis2) ---
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt /app/
RUN wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl && \
    pip install flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl && \
    rm flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
RUN pip install -r requirements.txt

# Install OpenAI client for vLLM API calls from main app
RUN pip install openai==2.9.0 httpx==0.28.1

# Install utils3d
RUN pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

# Install Kaolin
RUN pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.8.0_cu128.html

# Install CuMesh (pinned to specific commit for reproducibility)
RUN git clone https://github.com/JeffreyXiang/CuMesh.git /tmp/CuMesh --recursive && \
    cd /tmp/CuMesh && git checkout c4ad6125924fcedfd13f0bd61520ca2d24eb7a87 && cd /app && \
    pip install /tmp/CuMesh --no-build-isolation && \
    rm -rf /tmp/CuMesh

# Install FlexGEMM (pinned to specific commit for reproducibility)
RUN git clone https://github.com/JeffreyXiang/FlexGEMM.git /tmp/FlexGEMM --recursive && \
    cd /tmp/FlexGEMM && git checkout 6a184e957e1d3d18763221513b3e810ac1e7c8e8 && cd /app && \
    pip install /tmp/FlexGEMM --no-build-isolation && \
    rm -rf /tmp/FlexGEMM

# Copy o-voxel and install with eigen
COPY o-voxel /tmp/o-voxel
RUN git clone https://gitlab.com/libeigen/eigen.git /tmp/o-voxel/third_party/eigen && \
    cd /tmp/o-voxel/third_party/eigen && git checkout 3147391d946bb4b6c68edd901f2add6ac1f31f8c && cd /app && \
    pip install /tmp/o-voxel --no-build-isolation && \
    rm -rf /tmp/o-voxel

# Copy application source
COPY . /app

# Make start script executable
RUN chmod +x /app/start.sh

# Expose ports: 10006 for main app, 8095 for vLLM
EXPOSE 10006 8095

# Use start.sh to launch both vLLM and main service
CMD ["./start.sh"]
