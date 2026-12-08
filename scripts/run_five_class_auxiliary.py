"""Frozen shared-AST projection ablation: primary five classes, optional Enes head."""

import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.research.features import fingerprint
from infant_cry.metric_learning import LABELS
from infant_cry.metric_learning.model import SharedTaskModel, masked_multitask_loss
from infant_cry.metric_learning.sampling import PKSampler
from infant_cry.adaptation.sampling import HierarchicalSampler
from infant_cry.training.metrics import metrics
from infant_cry.training.tracking import MetricTracker


def main():
    root = ROOT / "artifacts/five_class_metric_learning/enes_auxiliary_v1"
    root.mkdir(parents=True, exist_ok=False)
    gates = json.loads((ROOT / "artifacts/expanded/eligibility/decisions.json").read_text())
    if not gates["enes_baby_cries"]["eligible"]:
        raise ValueError("Enes permissions not cleared")
    frame = pd.read_parquet(ROOT / "artifacts/data_centric/v1/features/metadata.parquet")
    x = np.load(ROOT / "artifacts/five_class_metric_learning/caches/original_ast/native.npy")
    train = frame.partition.eq("train").to_numpy()
    aux_all = pd.read_parquet(
        ROOT / "data/domain_adaptation/enes_permission_v1/enes_supervised_reserved.parquet"
    )
    aux = aux_all[aux_all.partition.eq("train")].reset_index(drop=True)
    assert set(aux.infant_id).isdisjoint(aux_all[aux_all.partition.ne("train")].infant_id)
    protected = pd.read_parquet(ROOT / "data/splits/controlled_ast_20261203.parquet")
    protected = protected[protected.partition.ne("train")]
    for key in ["sha256", "duplicate_group_id", "recording_id"]:
        assert set(aux[key]).isdisjoint(protected[key])
    cache = json.loads(
        (ROOT / "artifacts/experiments/enes_ast_frozen_permission_v1/ast_cache.json").read_text()
    )
    key = cache["encoder_fingerprint"]
    arrays = []
    for row in aux.itertuples():
        assert checksum(ROOT / row.audio_path) == row.sha256
        f = fingerprint({"file_sha256": row.sha256, "encoder": key})
        arrays.append(np.load(ROOT / "data/features/enes" / key / (f + ".npy")))
    ax = np.stack(arrays)
    scaler = StandardScaler().fit(x[train])  # Primary training only, shared fixed transform.
    tx = torch.tensor(scaler.transform(x), dtype=torch.float32)
    ta = torch.tensor(scaler.transform(ax), dtype=torch.float32)
    ty = torch.tensor([LABELS.index(k) for k in frame.normalized_label])
    ay = torch.tensor(
        [["hungry", "discomfort", "isolation"].index(k) for k in aux.normalized_label]
    )
    pi = np.flatnonzero(train)
    torch.set_num_threads(2)
    comparisons = {}
    with threadpool_limits(limits=2):
        for enabled in [False, True]:
            name = "primary_plus_enes" if enabled else "primary_only"
            out = root / name
            out.mkdir()
            torch.manual_seed(42)
            model = SharedTaskModel(768)
            torch.manual_seed(42)  # Matched post-construction primary initialization/dropout seed.
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
            sampler = PKSampler(frame[train].reset_index(drop=True), k=4)
            aux_indices = iter(HierarchicalSampler(aux, 4000, 42))
            seen_primary, seen_aux = set(), set()
            history = []
            started = time.monotonic()
            for step in range(600):
                index = pi[sampler.batch()]
                seen_primary.update(index.tolist())
                outputs, _ = model(tx[index])
                loss, _ = masked_multitask_loss(outputs, {"everyday_reason": ty[index]})
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                if enabled and step % 3 == 2:
                    ai = np.array([next(aux_indices) for _ in range(20)])
                    seen_aux.update(ai.tolist())
                    outputs, _ = model(ta[ai])
                    auxiliary_loss, _ = masked_multitask_loss(outputs, {"enes_context": ay[ai]})
                    optimizer.zero_grad()
                    (0.25 * auxiliary_loss).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                    optimizer.step()
                if (step + 1) % 20 == 0:
                    history.append({"step": step + 1, "primary_loss": float(loss.detach())})
            model.eval()
            with torch.inference_mode():
                logits, embedding = model(tx)
            val_logits = logits["everyday_reason"][~train].numpy()
            report = metrics(ty[~train].numpy(), val_logits, LABELS)
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "steps": 600},
                out / "checkpoint.pt",
            )
            np.save(out / "embeddings.npy", embedding.numpy())
            np.savez(out / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
            np.savez(out / "validation_logits.npz", logits=val_logits, labels=ty[~train].numpy())
            info = {
                "classification": report,
                "seconds": time.monotonic() - started,
                "device": "cpu",
                "peak_vram_mb": 0,
                "primary_samples_processed": len(seen_primary),
                "auxiliary_samples_processed": len(seen_aux),
                "auxiliary_source_infants": int(aux.iloc[sorted(seen_aux)].infant_id.nunique())
                if seen_aux
                else 0,
                "auxiliary_recording_groups": int(aux.iloc[sorted(seen_aux)].recording_id.nunique())
                if seen_aux
                else 0,
            }
            write_json(out / "results.json", info)
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            base = json.loads(
                (
                    ROOT
                    / "artifacts/experiments/controlled_ast_02_partial_control/split/best_model/metadata.json"
                ).read_text()
            )["config"]
            base["experiment"]["name"] = "five_class_" + name + "_v1"
            base["tracking"].update(backend="wandb", mode="online", run_id=None)
            base["model"]["transfer_learning"] = {"mode": "frozen_backbone"}
            tracker = MetricTracker(base, out, "primary_five_class")
            try:
                for r in history:
                    tracker.log(r)
                tracker.log(
                    {f"validation/{k}": report[k] for k in ["macro_f1", "balanced_accuracy", "nll"]}
                )
            finally:
                tracker.finish()
            comparisons[name] = info
            write_json(root / "comparisons.json", comparisons)
    write_json(
        root / "protocol.json",
        {
            "test_enabled": False,
            "primary_updates": 600,
            "primary_batch": 20,
            "auxiliary_updates": 200,
            "auxiliary_batch": 20,
            "auxiliary_loss_multiplier": 0.25,
            "model": "Frozen original AST; shared 256-dimensional projection and separate five-class/three-class heads",
            "primary_labels": LABELS,
            "auxiliary_labels": ["hungry", "discomfort", "isolation"],
            "selection": "Fixed predeclared budget; no validation-based hyperparameter selection",
            "auxiliary_pool": len(aux),
            "auxiliary_cache": key,
            "primary_crop": "natural center five seconds",
            "auxiliary_crop": "historical short segments padded to five seconds; auxiliary only",
            "limitation": "Cross-dataset infant identity unknown; checks cover known hash/recording equivalents; unchanged pins",
        },
    )


if __name__ == "__main__":
    main()
