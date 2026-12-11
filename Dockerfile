# Small image: the agent is pure Python plus nvidia-ml-py (a ctypes wrapper). The NVIDIA
# container runtime mounts libnvidia-ml.so.1 at run time, so no CUDA base image is needed.
FROM python:3.12-slim
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir '.[nvml]' && rm -rf /src
USER 0
ENTRYPOINT ["sentry-gpu-agent"]
CMD ["run", "--config", "/etc/sentry-gpu-agent/config.toml"]
