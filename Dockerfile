FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp OMP_NUM_THREADS=2
LABEL org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/CrimsonMartin/ascii-guard"
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu' \
    && pip install --no-cache-dir numpy==2.2.6 safetensors==0.5.3
WORKDIR /app
COPY models/ models/
COPY smoke.py LICENSE ./
USER 65532:65532
CMD ["python", "smoke.py"]
