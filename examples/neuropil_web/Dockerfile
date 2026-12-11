FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
USER 1000
EXPOSE 7860
CMD ["gunicorn","--bind","0.0.0.0:7860","--workers","1","--threads","4","--timeout","120","server:app"]
