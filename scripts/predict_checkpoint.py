from pathlib import Path
import argparse
from infant_cry.inference.engine import InferenceConfig, InferenceEngine
from infant_cry.common import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio", type=Path)
    p.add_argument("--reason-checkpoint", required=True)
    p.add_argument("--detector-checkpoint")
    p.add_argument("--output", type=Path, default=Path("artifacts/checkpoint_prediction.json"))
    a = p.parse_args()
    engine = InferenceEngine(
        InferenceConfig(
            reason_checkpoint=a.reason_checkpoint,
            detector_checkpoint=a.detector_checkpoint,
            mode="two_stage" if a.detector_checkpoint else "reason_only",
        )
    )
    if not engine.ready:
        p.error("Model unavailable: " + str(engine.errors))
    y, sr = engine.decode(a.audio.read_bytes())
    result = engine.predict(y, sr)
    write_json(a.output, result)
    print(a.output)


if __name__ == "__main__":
    main()
