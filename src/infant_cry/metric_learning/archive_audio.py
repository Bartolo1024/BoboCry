"""Read immutable ZIP audio on demand without creating an extracted copy."""

import io
from pathlib import PurePosixPath
import zipfile
import numpy as np
import soundfile as sf


def read_zip_audio(archive, member, max_bytes=64 * 2**20):
    path = PurePosixPath(member)
    if path.is_absolute() or ".." in path.parts or "\\" in member:
        raise ValueError("Unsafe archive member")
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo(member)
        if info.file_size > max_bytes or info.is_dir():
            raise ValueError("Audio entry exceeds limit or is a directory")
        audio, sr = sf.read(io.BytesIO(z.read(info)), dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Invalid audio")
    return audio.mean(axis=1), sr
