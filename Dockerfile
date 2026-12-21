FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download public ONNX weights (~445 MB total) so startup is instant & offline-ready.
ENV HF_HOME=/app/.hf_cache
RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('AswanthCManoj/campplus-gender-classifier', 'config.json'); hf_hub_download('AswanthCManoj/campplus-gender-classifier', 'gender_classifier.onnx'); hf_hub_download('AlphaAvatar/persona-speaker-attribute-onnx', 'model.onnx'); hf_hub_download('kawshikbuet17/realtime-language-detection-onnx', 'whisper-tiny-language-id/model.onnx'); hf_hub_download('kawshikbuet17/realtime-language-detection-onnx', 'whisper-tiny-language-id/labels.json')"

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
