FROM python:3.11-slim

WORKDIR /app
RUN useradd -m -u 1000 user
COPY --chown=user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user . /app
USER user
ENV PORT=7860
EXPOSE 7860
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "7860"]
