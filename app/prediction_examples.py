"""Local playback of allowlisted validation examples; never arbitrary paths or test audio."""

import json
from functools import lru_cache
from pathlib import Path
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from app.explorer import local
from infant_cry.common import ROOT, checksum

router = APIRouter()
EXAMPLES = ROOT / "artifacts/expanded/enes_prediction_examples_v1"
MANIFEST = (
    ROOT / "artifacts/experiments/enes_ast_partial_permission_v1/split/split_manifest.parquet"
)
DATA_ROOT = ROOT / "data/raw"


@lru_cache(maxsize=1)
def catalog():
    report = json.loads((EXAMPLES / "examples.json").read_text())
    index = json.loads((EXAMPLES / "local_audio_index.json").read_text())
    manifest = pd.read_parquet(MANIFEST)
    allowed = manifest[manifest.partition.eq("validation")].set_index("sample_id")
    lookup = {}
    for row in index:
        if row["sample_id"] not in allowed.index:
            continue
        source = allowed.loc[row["sample_id"]]
        if isinstance(source, pd.DataFrame):
            raise ValueError("Ambiguous validation source")
        path = Path(row["audio_path"]).resolve()
        if path != Path(source.audio_path).resolve() or not path.is_relative_to(
            DATA_ROOT.resolve()
        ):
            raise ValueError("Example path outside validated inventory")
        lookup[row["case"]] = (path, source.sha256)
    return report, lookup


@router.get("/examples")
def page(request: Request):
    local(request)
    return FileResponse(
        ROOT / "app/templates/prediction_examples.html", headers={"Cache-Control": "no-store"}
    )


@router.get("/api/research/examples")
def examples(request: Request):
    local(request)
    try:
        report, lookup = catalog()
    except FileNotFoundError:
        raise HTTPException(503, "Prediction examples are not generated yet") from None
    rows = [
        {k: v for k, v in row.items() if k != "source_index"}
        for row in report["examples"]
        if row["case"] in lookup
    ]
    return {
        "examples": rows,
        "calibration": report["calibration"],
        "selection": report["selection"],
        "audio_stays_local": True,
    }


@router.get("/api/research/examples/{case}/audio")
def audio(request: Request, case: str):
    local(request)
    try:
        _, lookup = catalog()
        path, digest = lookup[case]
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "Unknown validation example") from None
    # Re-check symlinks, bytes and containment at request time.
    if not path.resolve().is_relative_to(DATA_ROOT.resolve()) or not path.is_file():
        raise HTTPException(403, "Invalid source path")
    if checksum(path) != digest:
        raise HTTPException(409, "Recording changed since validation")
    return FileResponse(
        path,
        media_type="audio/wav",
        filename=case + ".wav",
        content_disposition_type="inline",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )
