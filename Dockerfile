FROM python:3.13

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/performance_tool ./src/performance_tool
COPY conf ./conf
COPY templates ./templates
COPY tests/*.py ./tests/
COPY run_tests.py ./run_tests.py

RUN apt-get update && apt-get install libgfortran5

RUN pip install --no-cache-dir uv && \
	uv pip install --system .

ENV PYTHONPATH=/app/src

CMD ["python", "-m", "performance_tool.main"]

