import os
import sys
import time
import subprocess
import requests

GGUF_URL = "https://modelscope.cn/models/lmstudio-community/Qwen2.5-7B-Instruct-GGUF/resolve/master/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
MODEL_DIR = r"E:\OllamaModels"
GGUF_PATH = os.path.join(MODEL_DIR, "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
MODELFILE_PATH = os.path.join(MODEL_DIR, "Modelfile.qwen25")
OLLAMA_HOST = "127.0.0.1:11435"
MODEL_TAG = "qwen2.5:7b"

def check_already_loaded():
    try:
        r = requests.get(f"http://{OLLAMA_HOST}/api/tags", timeout=5)
        if r.status_code == 200:
            names = [m["name"] for m in r.json().get("models", [])]
            if MODEL_TAG in names:
                print(f"[OK] {MODEL_TAG} already exists in E-drive Ollama ({OLLAMA_HOST}).")
                return True
    except Exception:
        pass
    return False

def download_gguf():
    os.makedirs(MODEL_DIR, exist_ok=True)
    existing = os.path.getsize(GGUF_PATH) if os.path.exists(GGUF_PATH) else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"Resuming download from {existing / 1024**3:.2f} GB...")

    with requests.get(GGUF_URL, headers=headers, stream=True, timeout=30) as r:
        if r.status_code == 416:
            print("File already completely downloaded.")
            return
        r.raise_for_status()
        mode = "ab" if r.status_code == 206 else "wb"
        if mode == "wb":
            existing = 0
        total = int(r.headers.get("Content-Length", 0)) + existing
        downloaded = existing
        last_pct = -1
        t0 = time.time()
        with open(GGUF_PATH, mode) as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 5:
                        last_pct = pct
                        speed = (downloaded - existing) / max(time.time() - t0, 0.1) / 1024**2
                        print(f"Downloading Qwen2.5-7B GGUF to E:\\OllamaModels: {pct}% ({downloaded/1024**3:.2f}/{total/1024**3:.2f} GB, {speed:.1f} MB/s)", flush=True)

def import_to_ollama():
    modelfile_content = f"""FROM {GGUF_PATH}
PARAMETER temperature 0.1
PARAMETER num_ctx 4096
"""
    with open(MODELFILE_PATH, "w", encoding="utf-8") as f:
        f.write(modelfile_content)
    env = os.environ.copy()
    env["OLLAMA_HOST"] = OLLAMA_HOST
    env["OLLAMA_MODELS"] = MODEL_DIR
    print("Importing GGUF into E-drive Ollama server...", flush=True)
    subprocess.run(["ollama", "create", MODEL_TAG, "-f", MODELFILE_PATH], env=env, check=True)

    print("Testing local inference on RTX 4060...", flush=True)
    resp = requests.post(
        f"http://{OLLAMA_HOST}/api/chat",
        json={
            "model": MODEL_TAG,
            "messages": [{"role": "user", "content": "请以JSON格式返回：{\"status\": \"ok\"}"}],
            "format": "json",
            "stream": False,
        },
        timeout=60,
    )
    resp.raise_for_status()
    print("Inference test response:", resp.json().get("message", {}).get("content"))

    # Remove raw temporary gguf after Ollama stores blob in E:\OllamaModels\blobs
    if os.path.exists(GGUF_PATH):
        os.remove(GGUF_PATH)
        print("Cleaned up temporary raw GGUF file to save E-drive space.")

if __name__ == "__main__":
    if not check_already_loaded():
        download_gguf()
        import_to_ollama()
