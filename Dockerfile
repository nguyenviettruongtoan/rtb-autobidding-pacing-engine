FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir setuptools wheel numpy scipy pandas matplotlib pytest \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY . .
RUN PYTHONPATH=src python -m rtb.build_cpp && PYTHONPATH=src python -m pytest -v
ENV MPLBACKEND=Agg
CMD ["sh", "-c", "PYTHONPATH=src python -m experiments.run_all && PYTHONPATH=src python -m experiments.render_artifacts"]
