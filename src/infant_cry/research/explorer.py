"""Local dataset catalog and append-only annotation review history."""

import json
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
import pandas as pd
from infant_cry.common import ROOT

STATUSES = (
    "unreviewed",
    "reviewed",
    "ambiguous",
    "poor_audio_quality",
    "conflicting_annotation",
    "needs_independent_verification",
    "excluded",
)


class ReviewStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (revision INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL, status TEXT NOT NULL, notes TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT,'History is immutable'); END"
            )
            db.execute(
                "CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT,'History is immutable'); END"
            )

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def history(self, sample_id):
        with self.connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM events WHERE sample_id=? ORDER BY revision", (sample_id,)
                )
            ]

    def latest(self):
        with self.connect() as db:
            return {
                r["sample_id"]: dict(r)
                for r in db.execute(
                    "SELECT * FROM events WHERE revision IN (SELECT MAX(revision) FROM events GROUP BY sample_id)"
                )
            }

    def append(self, sample_id, status, notes, expected_revision):
        if status not in STATUSES:
            raise ValueError("Unknown review status")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT COALESCE(MAX(revision),0) FROM events WHERE sample_id=?", (sample_id,)
            ).fetchone()[0]
            if current != expected_revision:
                raise ValueError("Review changed; reload before saving")
            stamp = datetime.now(timezone.utc).isoformat()
            cur = db.execute(
                "INSERT INTO events(sample_id,status,notes,created_at) VALUES (?,?,?,?)",
                (sample_id, status, notes, stamp),
            )
            revision = cur.lastrowid
            record = {
                "revision": revision,
                "sample_id": sample_id,
                "status": status,
                "notes": notes,
                "created_at": stamp,
            }
            # Immutable per-revision annotation manifest, separate from raw data.
            folder = self.path.parent / (self.path.stem + "_revisions")
            folder.mkdir(exist_ok=True)
            with (folder / f"{revision:08d}.json").open("x") as file:
                json.dump(record, file, indent=2)
        return record


class Explorer:
    def __init__(self, manifest=None, db=None, raw_root=None, pinned_manifest=None):
        self.raw_root = Path(raw_root or ROOT / "data/raw").resolve()
        self.frame = pd.read_parquet(manifest or ROOT / "data/manifests/unified.parquet")
        # Prefer reason rows, otherwise preserve other task records for provenance.
        self.frame = self.frame.sort_values(
            "task_type",
            key=lambda s: s.map(
                {
                    "cry_reason_classification": 0,
                    "cry_detection": 1,
                    "representation_learning": 2,
                    "medical_research": 3,
                }
            ).fillna(4),
        ).drop_duplicates("audio_path")
        split = Path(pinned_manifest or ROOT / "data/splits/controlled_ast_20261203.parquet")
        self.partitions = {}
        if split.exists():
            pinned = pd.read_parquet(split)
            self.partitions = dict(zip(pinned.audio_path, pinned.partition))
            held = pinned[pinned.partition == "test"]
            paths = set(held.audio_path)
            hashes = set(held.duplicate_group_id.dropna())
            recordings = set(held.recording_id.dropna())
            # Hide every equivalent recording, not just files explicitly listed in test.
            near = ROOT / "artifacts/data_centric/v1/provenance/near_matches.jsonl"
            links = []
            if near.exists():
                links = [
                    (g["a"]["pcm_sha256"], g["b"]["pcm_sha256"])
                    for g in map(json.loads, near.read_text().splitlines())
                ]
            while True:
                before = (len(hashes), len(recordings))
                for a, b in links:
                    if a in hashes or b in hashes:
                        hashes.update((a, b))
                matching = self.frame[
                    self.frame.audio_path.isin(paths)
                    | self.frame.duplicate_group_id.isin(hashes)
                    | self.frame.recording_id.isin(recordings)
                ]
                hashes.update(matching.duplicate_group_id.dropna())
                recordings.update(matching.recording_id.dropna())
                if before == (len(hashes), len(recordings)):
                    break
            self.frame = self.frame[
                ~self.frame.audio_path.isin(paths)
                & ~self.frame.duplicate_group_id.isin(hashes)
                & ~self.frame.recording_id.isin(recordings)
            ]
        self.frame = self.frame.set_index("sample_id", drop=False)
        conflict = (
            ROOT / "artifacts/data_centric/v1/provenance/conflict_groups_full_inventory.jsonl"
        )
        self.conflicts = {}
        if conflict.exists():
            for line in conflict.read_text().splitlines():
                item = json.loads(line)
                self.conflicts[item["duplicate_group_id"]] = item
        self.store = ReviewStore(db or ROOT / "data/annotations/reviews.sqlite")
        self.predictions = {}
        minority = ROOT / "artifacts/data_centric/v1/minority/records.json"
        if minority.exists():
            self.predictions = {r["sample_id"]: r for r in json.loads(minority.read_text())}
        self.neighbors = {}
        neighbors = ROOT / "artifacts/data_centric/v1/representations/neighbors.json"
        if neighbors.exists():
            self.neighbors = json.loads(neighbors.read_text())

    def row(self, sample_id):
        if sample_id not in self.frame.index:
            raise KeyError("Unknown or held-out sample")
        return json.loads(self.frame.loc[sample_id].to_json())

    def audio_path(self, sample_id):
        path = Path(self.row(sample_id)["audio_path"]).resolve()
        if not path.is_relative_to(self.raw_root) or not path.is_file():
            raise ValueError("Audio outside permitted dataset root")
        return path

    def list(self, dataset=None, label=None, status=None, conflicts_only=False, offset=0, limit=30):
        rows = self.frame
        if dataset:
            rows = rows[rows.dataset_name == dataset]
        if label:
            rows = rows[rows.normalized_label == label]
        if conflicts_only:
            rows = rows[rows.duplicate_group_id.isin(self.conflicts)]
        latest = self.store.latest()
        if status:
            rows = rows[
                [latest.get(i, {}).get("status", "unreviewed") == status for i in rows.index]
            ]
        result = []
        for item in json.loads(rows.iloc[offset : offset + limit].to_json(orient="records")):
            result.append(
                {
                    k: item[k]
                    for k in [
                        "sample_id",
                        "dataset_name",
                        "original_label",
                        "normalized_label",
                        "duration_seconds",
                    ]
                }
                | {
                    "status": latest.get(item["sample_id"], {}).get("status", "unreviewed"),
                    "conflict": item["duplicate_group_id"] in self.conflicts,
                }
            )
        return {
            "total": len(rows),
            "items": result,
            "datasets": sorted(self.frame.dataset_name.unique()),
            "labels": sorted(self.frame.normalized_label.dropna().unique()),
            "statuses": STATUSES,
        }

    def detail(self, sample_id):
        row = self.row(sample_id)
        group = row["duplicate_group_id"]
        peers = self.frame[
            (self.frame.duplicate_group_id == group)
            | (self.frame.recording_id == row["recording_id"])
        ]
        conflict = self.conflicts.get(group)
        return {
            "record": row,
            "partition": self.partitions.get(row["audio_path"], "not_in_pinned_split"),
            "duplicates": json.loads(
                peers[["sample_id", "dataset_name", "original_label", "normalized_label"]].to_json(
                    orient="records"
                )
            ),
            "conflict": conflict,
            "review_history": self.store.history(sample_id),
            "neighbors": self.neighbors.get(sample_id, []),
            "analysis": self.predictions.get(sample_id),
            "caution": "Listening alone cannot establish the true reason for crying. Review decisions never replace original annotations.",
        }
