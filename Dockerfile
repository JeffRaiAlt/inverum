FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False
ARG TORCH_BACKEND=cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url "https://download.pytorch.org/whl/${TORCH_BACKEND}" "torch>=2.4"

# Install dependencies separately so editing Python code does not reinstall the ML stack.
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import tomllib; p=tomllib.load(open('pyproject.toml','rb'))['project']; print(*p['dependencies'], *p['optional-dependencies']['ui'], sep='\n')" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

COPY README.md ./
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps . && pip check
COPY configs/ configs/
COPY prompts/ prompts/
COPY templates/ templates/
EXPOSE 8000
CMD ["inverum", "serve", "-c", "docker"]
