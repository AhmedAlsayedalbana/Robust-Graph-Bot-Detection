"""Prepare the MGTAB followers-graph subset used in this project.

Reads the official MGTAB tensor files (downloaded from the MGTAB GitHub
repository's Google Drive link) with a restricted loader that never executes
pickle code, keeps the bot labels and ONE documented relationship type
(followers, edge_type 0), cleans the edge list, and writes plain subset files
that the notebook and experiment script use offline.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safe_pt import load_pt_tensors

RAW = Path(__file__).resolve().parents[2] / 'data_raw' / 'MGTAB'
OUT = Path(__file__).resolve().parents[1] / 'data'
OUT.mkdir(parents=True, exist_ok=True)

RELATION_NAMES = {0: 'followers', 1: 'friends', 2: 'mention', 3: 'reply',
                  4: 'quoted', 5: 'URL', 6: 'hashtag'}
RELATION = 0  # followers

edge_index = np.asarray(load_pt_tensors(str(RAW / 'edge_index.pt')))
edge_type = np.asarray(load_pt_tensors(str(RAW / 'edge_type.pt')))
edge_weight = np.asarray(load_pt_tensors(str(RAW / 'edge_weight.pt')))
features = np.asarray(load_pt_tensors(str(RAW / 'features.pt'))).astype(np.float32)
labels = np.asarray(load_pt_tensors(str(RAW / 'labels_bot.pt'))).astype(int)

print('raw edge_index', edge_index.shape, '| features', features.shape, '| labels', labels.shape)
vals, counts = np.unique(edge_type, return_counts=True)
print('edge types:', {RELATION_NAMES[int(v)]: int(c) for v, c in zip(vals, counts)})
print('bot label counts:', {int(v): int(c) for v, c in zip(*np.unique(labels, return_counts=True))})

mask = edge_type == RELATION
src, dst, w = edge_index[0][mask], edge_index[1][mask], edge_weight[mask].astype(float)
print(f'{RELATION_NAMES[RELATION]} edges raw: {len(src)}')

edges = pd.DataFrame({'source': src, 'target': dst, 'weight': w})
n_self = int((edges.source == edges.target).sum())
edges = edges[edges.source != edges.target]
n_dup_before = len(edges)
edges = edges.groupby(['source', 'target'], as_index=False)['weight'].sum()
print(f'self-loops removed: {n_self} | duplicate directed edges merged: {n_dup_before - len(edges)}')
print(f'clean edges: {len(edges)}')

nodes = pd.DataFrame({'node_id': [f'U-{i:05d}' for i in range(len(labels))],
                      'node_index': np.arange(len(labels)),
                      'label_bot': labels})
nodes.to_csv(OUT / 'nodes.csv', index=False)
edges.to_csv(OUT / 'edges_followers.csv', index=False)
np.savez_compressed(OUT / 'features.npz', X=features)
print('saved:', sorted(p.name for p in OUT.iterdir()))
print('feature matrix:', features.shape, 'nan:', int(np.isnan(features).sum()))
