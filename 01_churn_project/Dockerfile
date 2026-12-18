FROM python:3.11-slim

WORKDIR /app

# Bağımlılıklar kodtan önce kopyalanır: kod değişince bu katman cache'ten gelir, paketler yeniden inmez
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY data ./data

# Model image'ın içinde, build sırasında aynı paket sürümleriyle eğitilir
RUN python -m src.train

# Servis root yetkisiyle çalışmasın
RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# 0.0.0.0: container dışından gelen isteği de dinle (localhost sadece container'ın kendisidir)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
