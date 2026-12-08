"""Conservative grouping: duplicates and source identities never cross partitions."""

import hashlib
from collections import defaultdict


def prepare(rows, seed=42):
    rows = [dict(r) for r in rows if r.get("valid")]
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, r in enumerate(rows):
        keys = [("sha", r["sha256"]), ("pcm", r.get("pcm_sha256"))]
        for field in ("subject_group", "source_recording"):
            if r.get(field):
                keys.append((field, r.get("source_dataset", r["dataset"]) + ":" + r[field]))
        if not r.get("subject_group"):
            # Unknown identity is not assumed to be a new infant per file.
            keys.append(("unknown_subject_dataset", r.get("source_dataset", r["dataset"])))
        for key in keys:
            if key[1]:
                if key in seen:
                    parent[root(i)] = root(seen[key])
                seen[key] = i
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[root(i)].append(r)
    for members in groups.values():
        official = {r["official_split"] for r in members if r.get("official_split")}
        if not official <= {"train", "validation", "test"}:
            raise ValueError("Unknown official split")
        if len(official) > 1:
            raise ValueError(
                "Duplicate/identity overlap crosses official splits; resolve before training"
            )
        gid = min(r["id"] for r in members)
        value = int(hashlib.sha256(f"{seed}:{gid}".encode()).hexdigest()[:8], 16) / 2**32
        split = (
            next(iter(official))
            if official
            else ("test" if value < 0.2 else "validation" if value < 0.4 else "train")
        )
        for r in members:
            r["group"] = gid
            r["split"] = split
            r["quarantined"] = r["dataset"] in ("icsd", "donateacry_features") and r.get(
                "label_evidence", ""
            ).startswith("unresolved")
    return rows
