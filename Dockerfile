FROM python:3.11-slim

# Run as a normal user, not root.
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .

EXPOSE 7860
# Render sets $PORT; one worker, because the free plan has 512 MB.
CMD uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1
