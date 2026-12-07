FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ cmake libpcl-dev nlohmann-json3-dev python3 python3-venv \
    python3-numpy python3-scipy python3-matplotlib python3-yaml ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv --system-site-packages /opt/lab-env \
    && /opt/lab-env/bin/pip install --no-cache-dir mcap==1.7.0 mcap-ros2-support==0.7.0 plotly==6.5.0
COPY backend /opt/ndt-source
RUN cmake -S /opt/ndt-source -B /opt/ndt-build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/ndt-build -j2 \
    && cp /opt/ndt-build/ndt_worker /usr/local/bin/ndt_worker
ENV PATH="/opt/lab-env/bin:${PATH}"
WORKDIR /work
CMD ["python", "run.py", "--help"]
