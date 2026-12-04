FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt index.html ./
COPY climatelab climatelab
COPY data/indices.json data/indices.json
COPY web web
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home lab \
    && chmod -R a+rX climatelab data web index.html \
    && install -d -o lab -g lab /app/.cache
ENV PORT=3000 MPLBACKEND=Agg
USER lab
EXPOSE 3000
CMD ["python", "-m", "climatelab"]
