"""Prepara una caché exclusiva de GrantMatch. Después, HF_HUB_OFFLINE=1 basta para servir."""
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from src import contrato as C

REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


def main():
    # La caché dedicada permite que el pipeline heredado abra su ID habitual en modo offline.
    cache = Path(os.environ["HF_HUB_CACHE"])
    ruta = Path(snapshot_download(
        C.MODELO_EMBEDDINGS, revision=REVISION, cache_dir=cache, token=False,
        allow_patterns=["*.json", "1_Pooling/config.json", "vocab.txt", "model.safetensors"],
        ignore_patterns=["onnx/*", "openvino/*"],
    ))
    referencia = ruta.parents[1] / "refs" / "main"
    referencia.parent.mkdir(exist_ok=True)
    referencia.write_text(REVISION, encoding="ascii")


if __name__ == "__main__":
    main()
