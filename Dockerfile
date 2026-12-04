FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Create writable user for Hugging Face Spaces
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

COPY requirements.txt pyproject.toml README.md ./
COPY config ./config
COPY src ./src

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install --no-deps -e . && \
    mkdir -p /app/.scichain_checkpoints && \
    chown -R user:user /app /home/user

USER user

EXPOSE 7860

CMD ["streamlit", "run", "src/scichain/app.py", "--server.port=7860", "--server.address=0.0.0.0"]
