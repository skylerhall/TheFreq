# The Freq — container build for Railway (or any Docker host).
#
# Excludes the neural backend (requirements-neural.txt) deliberately:
# torch + MusicGen weights are large and want more RAM/CPU than
# Railway's free/hobby tiers comfortably give. The app runs fully
# without it — Samples mode and Hybrid-without-neural-bed work,
# "Neural" mode just reports unavailable. Add a RUN pip install line
# for requirements-neural.txt if you upgrade to a bigger plan.

FROM python:3.12-slim

WORKDIR /app

# System dependencies:
#   ffmpeg                       — mp3/m4a decoding, URL ingestion via yt-dlp
#   build-essential, libsndfile1 — numba/llvmlite and soundfile need these
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    build-essential \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY server.py .

# Railway injects PORT at runtime; 8756 is just the local-testing default.
ENV PORT=8756
EXPOSE 8756

CMD ["python", "server.py"]
