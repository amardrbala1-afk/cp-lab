FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home lab
COPY climatelab climatelab
COPY data/indices.json data/indices.json
COPY web web
COPY index.html .
RUN mkdir -p /app/.cache && chown lab /app/.cache
ENV PORT=3000 MPLBACKEND=Agg
USER lab
EXPOSE 3000
CMD ["python", "-m", "climatelab"]
