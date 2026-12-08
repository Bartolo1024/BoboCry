"""Download the pretrained AudioSet AST checkpoint used by the detector and reason encoder.

Pinned to an immutable Hugging Face revision; files land in models/pretrained/ast (ignored by Git).
"""

import argparse
from huggingface_hub import snapshot_download
from infant_cry.common import ROOT

MODELS = {
    "ast": ("MIT/ast-finetuned-audioset-10-10-0.4593", "f826b80d28226b62986cc218e5cec390b1096902"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=sorted(MODELS), default="ast")
    a = p.parse_args()
    repo, revision = MODELS[a.model]
    out = ROOT / "models/pretrained" / a.model
    snapshot_download(repo, revision=revision, local_dir=out,
                      allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
    print(f"{repo}@{revision[:10]} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
