"""Five-class unsupervised UMAP from existing caches; no test data or GPU work."""

import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from umap import UMAP

from infant_cry.common import ROOT, checksum, write_json

LABELS = ['hungry', 'belly_pain', 'burping', 'discomfort', 'tired']
COLORS = dict(zip(LABELS, ['#3977bd', '#e59222', '#9c62b3', '#079b87', '#d2495c']))


def validate(rows, x, pinned):
    if not set(rows.partition).issubset({'train', 'validation'}):
        raise ValueError('Test or unknown partitions are forbidden')
    if set(rows.normalized_label) != set(LABELS):
        raise ValueError('All five reason classes are required')
    if rows.sample_id.duplicated().any():
        raise ValueError('Duplicate sample IDs in cache')
    if x.shape != (len(rows), 768) or not np.isfinite(x).all():
        raise ValueError('Invalid AST cache dimensions or values')
    expected = pinned[pinned.partition.isin(['train', 'validation'])].set_index('sample_id')
    actual = rows.set_index('sample_id')
    if set(expected.index) != set(actual.index):
        raise ValueError('Cache does not match pinned development samples')
    for key in ['partition', 'normalized_label', 'dataset_name', 'duplicate_group_id']:
        if not actual[key].sort_index().equals(expected[key].sort_index()):
            raise ValueError('Cache metadata mismatch: ' + key)


def style(ax):
    ax.set_xlabel('UMAP 1 (arbitrary units)')
    ax.set_ylabel('UMAP 2 (arbitrary units)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.12)
    ax.set_axisbelow(True)


def classes(ax, xy, rows, partition=None, highlight=None):
    mask = np.ones(len(rows), dtype=bool) if partition is None else rows.partition.eq(partition).to_numpy()
    if highlight:
        other = mask & rows.normalized_label.ne(highlight).to_numpy()
        ax.scatter(*xy[other].T, s=12, c='#d8dce2', alpha=.35, linewidths=0)
    # Majority first so smaller classes remain visible; preserve all samples.
    for label in LABELS:
        if highlight and label != highlight:
            continue
        for split, marker, size, alpha in [('train', 'o', 18, .45), ('validation', 'D', 35, .9)]:
            m = mask & rows.normalized_label.eq(label).to_numpy() & rows.partition.eq(split).to_numpy()
            ax.scatter(*xy[m].T, s=size, marker=marker, c=COLORS[label], alpha=alpha,
                       linewidths=.35 if split == 'validation' else 0,
                       edgecolors='white' if split == 'validation' else 'none')
    style(ax)


def save(fig, root, name):
    fig.savefig(root / (name + '.png'), dpi=180, bbox_inches='tight', facecolor='white')
    fig.savefig(root / (name + '.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='artifacts/research/five_class_umap_v1')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    pinned_path = ROOT / 'data/splits/controlled_ast_20261203.parquet'
    pinned = pd.read_parquet(pinned_path)
    sources = {
        'Frozen AudioSet AST': ('artifacts/data_centric/v1/features/metadata.parquet', 'artifacts/data_centric/v1/features/ast.npy'),
        'Earlier five-class fine-tuned AST': ('artifacts/research/embeddings_20261203/embedding_metadata.parquet', 'artifacts/research/embeddings_20261203/embeddings.npy'),
    }
    params = dict(n_components=2, n_neighbors=15, min_dist=.1, metric='cosine', random_state=42, transform_seed=42, n_jobs=1)
    provenance = {}
    projections = {}
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12})
    for name, (metadata, vectors) in sources.items():
        rows = pd.read_parquet(ROOT / metadata)
        x = np.load(ROOT / vectors)
        validate(rows, x, pinned)
        train = rows.partition.eq('train').to_numpy()
        reducer = UMAP(**params).fit(x[train])  # No labels passed to UMAP.
        xy = np.empty((len(rows), 2))
        xy[train] = reducer.embedding_
        xy[~train] = reducer.transform(x[~train])
        slug = 'frozen' if name.startswith('Frozen') else 'finetuned'
        frame = rows[['sample_id', 'normalized_label', 'dataset_name', 'partition']].copy()
        frame['umap_1'], frame['umap_2'] = xy.T
        frame.to_parquet(out / (slug + '_coordinates.parquet'), index=False)
        projections[name] = (xy, rows)
        provenance[name] = {'metadata': metadata, 'metadata_sha256': checksum(ROOT / metadata),
                            'vectors': vectors, 'vectors_sha256': checksum(ROOT / vectors),
                            'rows': len(rows), 'training': int(train.sum()), 'validation': int((~train).sum())}
        print(name, 'projected', len(rows), flush=True)
    name = 'Earlier five-class fine-tuned AST'
    xy, rows = projections[name]
    legend = [Line2D([0], [0], marker='o', color='none', markerfacecolor=COLORS[k], markeredgecolor='none', label=k.replace('_', ' ').title(), markersize=8) for k in LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    for ax, split in zip(axes, ['train', 'validation']):
        classes(ax, xy, rows, partition=split)
        ax.set_title(f'{split.title()} · {rows.partition.eq(split).sum()} samples')
    fig.suptitle('Five cry-reason classes · earlier fine-tuned AST embeddings', fontsize=16)
    fig.legend(handles=legend, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(.5, .04))
    fig.text(.5, .01, 'UMAP fitted without labels on training only; validation transformed afterward. Exploratory, not proof of separability.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .93))
    save(fig, out, 'umap_five_classes')
    fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharex=True, sharey=True)
    for ax, label in zip(axes, LABELS):
        classes(ax, xy, rows, highlight=label)
        counts = rows[rows.normalized_label.eq(label)].partition.value_counts()
        ax.set_title(label.replace('_', ' ').title() + f'\nTrain {counts.get("train",0)} · Val {counts.get("validation",0)}')
    fig.suptitle('Highlight each class on the same UMAP · grey points are other classes', fontsize=16)
    fig.text(.5, .01, 'Circles: training · Diamonds: validation. Duplicate versions remain; no verified infant identifiers are available.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .90))
    save(fig, out, 'umap_class_highlights')
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for i, (name, (xy, rows)) in enumerate(projections.items()):
        classes(axes[i, 0], xy, rows)
        axes[i, 0].set_title(name + '\nColor: cry-reason label')
        for ax, column, palette in [(axes[i, 1], 'dataset_name', ['#3977bd', '#e59222']), (axes[i, 2], 'partition', ['#9ca3af', '#079b87'])]:
            for k, color in zip(sorted(rows[column].unique()), palette):
                mask = rows[column].eq(k).to_numpy()
                ax.scatter(*xy[mask].T, s=15, alpha=.55, c=color, label=k)
            style(ax)
            ax.set_title('Color: ' + column.replace('_', ' '))
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle('Frozen vs earlier fine-tuned AST · separately fitted UMAP layouts', fontsize=16)
    fig.legend(handles=legend, loc='lower center', ncol=5, frameon=False)
    fig.text(.5, .045, 'Layouts have different axes: do not compare positions/distances across rows. Donate a Cry and Kaggle share source recordings.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .94))
    save(fig, out, 'umap_representation_source_split')
    write_json(out / 'method.json', {
        'sources': provenance, 'pinned_split_sha256': checksum(pinned_path), 'parameters': params,
        'preprocessing': 'Raw cached 768-dimensional embeddings; cosine metric; no new scaling',
        'labels_used_for_fitting': False, 'test_included': False,
        'fine_tuned_cache_provenance': json.loads((ROOT / 'artifacts/research/embeddings_20261203/method.json').read_text()),
        'limitations': ['Historical fine-tuned checkpoint, not the current Enes run or latest five-class comparison checkpoint', 'No verified infant identifiers', 'Within-partition duplicate versions retained', '2D proximity and density can distort high-dimensional structure', 'Class colors are annotations, not confirmed causes'],
    })
    print(out)


if __name__ == '__main__':
    main()
