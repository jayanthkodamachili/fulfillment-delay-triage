FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml Makefile LICENSE README.md CHANGELOG.md ./
COPY config/ ./config/
COPY sql/ ./sql/
COPY scripts/ ./scripts/
COPY src/ ./src/
COPY tests/ ./tests/
COPY experiments/ ./experiments/
COPY tools/ ./tools/
COPY docs/ ./docs/
COPY assets/ ./assets/

RUN pip install --no-cache-dir numpy scipy PyYAML matplotlib Pillow

ENTRYPOINT ["make"]
CMD ["verify"]
