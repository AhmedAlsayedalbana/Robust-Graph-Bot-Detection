"""Core functions for the Robust Graph-Based Bot Detection project.

Models:
  * Graph-feature Logistic Regression (handcrafted directed graph features).
  * Two-layer GCN (Kipf & Welling) implemented in NumPy/SciPy so the project
    runs without a deep-learning framework. Gradients are analytic and were
    checked against finite differences (see check_gcn_gradients).

All randomness is seeded. Test labels are never used during training or
defense fitting; they are used only for final evaluation and post-hoc
interpretation.
"""
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

SEED = 42


# ---------------------------------------------------------------- data / graph
def load_subset(data_dir):
    nodes = pd.read_csv(f'{data_dir}/nodes.csv')
    edges = pd.read_csv(f'{data_dir}/edges_followers.csv')
    X = np.load(f'{data_dir}/features.npz')['X'].astype(np.float32)
    y = nodes['label_bot'].to_numpy(int)
    return nodes, edges, X, y


def build_digraph(n_nodes, edges):
    G = nx.DiGraph()
    G.add_nodes_from(range(n_nodes))
    G.add_weighted_edges_from(zip(edges.source.astype(int), edges.target.astype(int),
                                  edges.weight.astype(float)))
    return G


def graph_metrics(G, y):
    n, m = G.number_of_nodes(), G.number_of_edges()
    GU = G.to_undirected()
    indeg = np.array([d for _, d in G.in_degree()])
    outdeg = np.array([d for _, d in G.out_degree()])
    wcc = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    scc = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    same = sum(1 for u, v in G.edges() if y[u] == y[v])
    comms = nx.community.louvain_communities(GU, weight='weight', seed=SEED)
    mod = nx.community.modularity(GU, comms, weight='weight')
    comm = {}
    for i, c in enumerate(sorted(comms, key=len, reverse=True)):
        for node in c:
            comm[node] = i
    metrics = {
        'nodes': n, 'edges': m,
        'density': nx.density(G),
        'avg_total_degree': float((indeg + outdeg).mean()),
        'avg_in_degree': float(indeg.mean()), 'avg_out_degree': float(outdeg.mean()),
        'reciprocity': nx.reciprocity(G),
        'avg_clustering_undirected': nx.average_clustering(GU),
        'weak_components': len(wcc), 'largest_wcc': len(wcc[0]),
        'strong_components': len(scc), 'largest_scc': len(scc[0]),
        'isolated_nodes': int(sum(1 for d in (indeg + outdeg) if d == 0)),
        'same_label_edge_share': same / m,
        'communities': len(comms), 'modularity': float(mod),
        'bot_share': float(y.mean()),
        'bot_avg_out_degree': float(outdeg[y == 1].mean()),
        'human_avg_out_degree': float(outdeg[y == 0].mean()),
        'bot_avg_in_degree': float(indeg[y == 1].mean()),
        'human_avg_in_degree': float(indeg[y == 0].mean()),
    }
    return metrics, comm


# The followers relation in MGTAB has weight 1.0 on every edge, so weighted
# degree would duplicate plain degree; it is intentionally not a feature.
GRAPH_FEATURE_NAMES = ['in_degree', 'out_degree', 'total_degree',
                       'degree_ratio_out_in', 'local_clustering', 'pagerank',
                       'reciprocity', 'core_number', 'neighbor_mean_degree',
                       'ego_density']


def graph_features(G):
    """Handcrafted directed graph features for every node (labels not used)."""
    nodes = list(G.nodes())
    GU = G.to_undirected()
    indeg = dict(G.in_degree()); outdeg = dict(G.out_degree())
    clus = nx.clustering(GU)
    pr = nx.pagerank(G, alpha=0.85)
    rec = nx.reciprocity(G, nodes=nodes)
    core = nx.core_number(GU)
    rows = []
    for n in nodes:
        nb = set(GU.neighbors(n))
        deg = indeg[n] + outdeg[n]
        nb_deg = np.mean([indeg[v] + outdeg[v] for v in nb]) if nb else 0.0
        ego = GU.subgraph(nb | {n})
        ego_d = nx.density(ego) if ego.number_of_nodes() > 1 else 0.0
        rec_n = rec[n]
        if rec_n is None or (isinstance(rec_n, float) and np.isnan(rec_n)):
            rec_n = 0.0  # isolated nodes have no reciprocal ties
        rows.append([indeg[n], outdeg[n], deg,
                     outdeg[n] / (indeg[n] + 1.0), clus[n], pr[n], rec_n,
                     core[n], nb_deg, ego_d])
    return np.nan_to_num(np.array(rows, dtype=float), nan=0.0)


# ------------------------------------------------------------------- splitting
def fixed_split(y, seed=SEED):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    return tr, te


def eval_scores(y_true, scores, threshold=0.5):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        'accuracy': accuracy_score(y_true, pred),
        'precision': precision_score(y_true, pred, zero_division=0),
        'recall': recall_score(y_true, pred, zero_division=0),
        'f1': f1_score(y_true, pred, zero_division=0),
        'ap': average_precision_score(y_true, scores),
        'roc_auc': roc_auc_score(y_true, scores),
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
    }


# ------------------------------------------------------------------------- GCN
def normalized_adjacency(n_nodes, edges):
    """Symmetrized binary adjacency with self loops, D^-1/2 (A+I) D^-1/2."""
    s = edges.source.to_numpy(int); t = edges.target.to_numpy(int)
    rows = np.concatenate([s, t, np.arange(n_nodes)])
    cols = np.concatenate([t, s, np.arange(n_nodes)])
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_nodes, n_nodes))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    D = sparse.diags(d_inv_sqrt)
    return (D @ A @ D).tocsr()


class GCN:
    """Two-layer GCN with Adam, dropout, class-weighted cross-entropy."""

    def __init__(self, in_dim, hidden=64, lr=0.01, weight_decay=5e-4,
                 dropout=0.5, epochs=300, patience=30, seed=SEED):
        self.hidden, self.lr, self.wd = hidden, lr, weight_decay
        self.dropout, self.epochs, self.patience, self.seed = dropout, epochs, patience, seed
        rng = np.random.default_rng(seed)
        lim1 = np.sqrt(6.0 / (in_dim + hidden)); lim2 = np.sqrt(6.0 / (hidden + 2))
        self.W1 = rng.uniform(-lim1, lim1, (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.uniform(-lim2, lim2, (hidden, 2))
        self.b2 = np.zeros(2)
        self._adam_state = None

    def _forward(self, A, X, train=False, rng=None, AX=None):
        if AX is None:
            AX = A @ X
        Z1 = AX @ self.W1 + self.b1
        H1 = np.maximum(Z1, 0.0)
        mask = None
        if train and self.dropout > 0:
            mask = (rng.random(H1.shape) >= self.dropout) / (1.0 - self.dropout)
            H1d = H1 * mask
        else:
            H1d = H1
        AH = A @ H1d
        logits = AH @ self.W2 + self.b2
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        cache = (AX, Z1, H1, mask, H1d, AH, probs)
        return probs, cache

    def _loss_grads(self, A, X, y, train_idx, class_w, rng, AX=None):
        probs, (AX, Z1, H1, mask, H1d, AH, _) = self._forward(A, X, train=True, rng=rng, AX=AX)
        p = np.clip(probs[train_idx], 1e-12, 1.0)
        w = class_w[y[train_idx]]
        loss = -float(np.sum(w * np.log(p[np.arange(len(train_idx)), y[train_idx]])) / np.sum(w))
        loss += 0.5 * self.wd * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        dlogits = np.zeros_like(probs)
        d = p.copy()
        d[np.arange(len(train_idx)), y[train_idx]] -= 1.0
        dlogits[train_idx] = d * (w / np.sum(w))[:, None]
        dW2 = AH.T @ dlogits + self.wd * self.W2
        db2 = dlogits.sum(axis=0)
        dAH = dlogits @ self.W2.T
        dH1d = A.T @ dAH
        dH1 = dH1d * mask if mask is not None else dH1d
        dZ1 = dH1 * (Z1 > 0)
        dW1 = AX.T @ dZ1 + self.wd * self.W1
        db1 = dZ1.sum(axis=0)
        return loss, {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}

    def fit(self, A, X, y, train_idx, val_idx=None):
        rng = np.random.default_rng(self.seed + 1)
        counts = np.bincount(y[train_idx], minlength=2).astype(float)
        class_w = counts.sum() / (2.0 * counts)
        params = {'W1': self.W1, 'b1': self.b1, 'W2': self.W2, 'b2': self.b2}
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        best = {'f1': -1.0, 'epoch': 0, 'state': None}
        bad = 0
        AX = A @ X  # A and X are fixed during training; compute once
        for epoch in range(1, self.epochs + 1):
            _, grads = self._loss_grads(A, X, y, train_idx, class_w, rng, AX=AX)
            for k in params:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                mh = m[k] / (1 - 0.9 ** epoch); vh = v[k] / (1 - 0.999 ** epoch)
                params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
            self.W1, self.b1, self.W2, self.b2 = params['W1'], params['b1'], params['W2'], params['b2']
            if val_idx is not None and len(val_idx):
                s = self.predict_scores(A, X, AX=AX)[val_idx]
                f1 = f1_score(y[val_idx], (s >= 0.5).astype(int), zero_division=0)
                if f1 > best['f1'] + 1e-5:
                    best = {'f1': f1, 'epoch': epoch,
                            'state': {k: val.copy() for k, val in params.items()}}
                    bad = 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best['state'] is not None:
            self.W1, self.b1 = best['state']['W1'], best['state']['b1']
            self.W2, self.b2 = best['state']['W2'], best['state']['b2']
            self.best_epoch_, self.best_val_f1_ = best['epoch'], best['f1']
        else:
            self.best_epoch_, self.best_val_f1_ = self.epochs, float('nan')
        return self

    def predict_scores(self, A, X, AX=None):
        probs, _ = self._forward(A, X, train=False, AX=AX)
        return probs[:, 1]

    def hidden_embeddings(self, A, X):
        _, (_, _, H1, _, _, _, _) = self._forward(A, X, train=False)
        return H1


def check_gcn_gradients():
    """Finite-difference check of the analytic GCN gradients on a tiny graph."""
    rng = np.random.default_rng(0)
    n, d = 12, 5
    edges = pd.DataFrame({'source': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 3],
                          'target': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 5, 8]})
    A = normalized_adjacency(n, edges)
    X = rng.normal(size=(n, d)); y = (rng.random(n) > 0.5).astype(int)
    model = GCN(d, hidden=4, dropout=0.0, seed=1)
    tr = np.arange(9)
    cw = np.array([1.0, 1.0])
    _, grads = model._loss_grads(A, X, y, tr, cw, np.random.default_rng(2))
    max_err = 0.0
    for name in ['W1', 'W2']:
        P = getattr(model, name)
        for _ in range(6):
            i, j = rng.integers(0, P.shape[0]), rng.integers(0, P.shape[1])
            old = P[i, j]; eps = 1e-5
            P[i, j] = old + eps
            lp, _ = model._loss_grads(A, X, y, tr, cw, np.random.default_rng(2))
            P[i, j] = old - eps
            lm, _ = model._loss_grads(A, X, y, tr, cw, np.random.default_rng(2))
            P[i, j] = old
            max_err = max(max_err, abs((lp - lm) / (2 * eps) - grads[name][i, j]))
    return max_err


# ------------------------------------------------------------------ LR wrapper
def train_lr(X, y, train_idx, seed=SEED):
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight='balanced', max_iter=3000,
                                             random_state=seed))
    model.fit(X[train_idx], y[train_idx])
    return model


def lr_scores(model, X):
    return model.predict_proba(X)[:, 1]


def train_gcn(A, X, y, train_idx, seed=SEED):
    """Train GCN with a validation slice carved from the training set only."""
    fit_idx, val_idx = train_test_split(train_idx, test_size=0.15,
                                        stratify=y[train_idx], random_state=seed + 7)
    model = GCN(X.shape[1], seed=seed)
    model.fit(A, X, y, fit_idx, val_idx)
    return model


# --------------------------------------------------------------- perturbations
def perturb_edges(edges, n_nodes, rate, seed=SEED):
    """Delete rate/2 of the edges and add the same number of random non-edges."""
    rng = np.random.default_rng(seed)
    s = edges.source.to_numpy(int); t = edges.target.to_numpy(int)
    m = len(s)
    n_change = int(round(rate * m / 2))
    drop = rng.choice(m, size=n_change, replace=False)
    keep = np.ones(m, dtype=bool); keep[drop] = False
    existing = set(zip(s.tolist(), t.tolist()))
    added_s, added_t = [], []
    while len(added_s) < n_change:
        a = rng.integers(0, n_nodes, size=n_change * 2)
        b = rng.integers(0, n_nodes, size=n_change * 2)
        for u, v in zip(a.tolist(), b.tolist()):
            if u != v and (u, v) not in existing:
                added_s.append(u); added_t.append(v); existing.add((u, v))
                if len(added_s) >= n_change:
                    break
    new = pd.DataFrame({
        'source': np.concatenate([s[keep], added_s]),
        'target': np.concatenate([t[keep], added_t]),
        'weight': np.concatenate([edges.weight.to_numpy(float)[keep],
                                  np.ones(n_change)])})
    changed_nodes = set(s[drop].tolist()) | set(t[drop].tolist()) | set(added_s) | set(added_t)
    return new, {'deleted': n_change, 'added': n_change,
                 'changed_nodes': sorted(changed_nodes)}


def poison_labels(y, train_idx, rate, seed=SEED):
    """Flip a controlled share of TRAINING labels only; test labels untouched."""
    rng = np.random.default_rng(seed)
    y_p = y.copy()
    n_flip = int(round(rate * len(train_idx)))
    flip = rng.choice(train_idx, size=n_flip, replace=False)
    y_p[flip] = 1 - y_p[flip]
    return y_p, np.sort(flip)


# --------------------------------------------------------------------- defense
def validate_labels(X_node, G, y_given, train_idx, seed=SEED):
    """Cross-validated training-label validation (the Task 05 defense).

    Two independent signals must mostly agree before a training label is
    changed:
      * a node-feature Logistic Regression trained out-of-fold (5 folds on
        the training set only) assigns probability to the opposite class;
      * the node's labeled training neighbors mostly carry the opposite
        label (neighbor opposite-label share >= 0.70 with >= 3 neighbors).
    A label is flagged and relabeled when (neighbor share >= 0.70 and
    model opposite probability >= 0.50) or the model opposite probability
    is >= 0.97 on its own. Test labels are never used.
    """
    y_clean = y_given.copy()
    oof = np.zeros(len(train_idx))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pos = {node: i for i, node in enumerate(train_idx)}
    for tr_part, va_part in skf.split(X_node[train_idx], y_given[train_idx]):
        mdl = train_lr(X_node[train_idx][tr_part], y_given[train_idx][tr_part],
                       np.arange(len(tr_part)), seed=seed)
        oof[va_part] = mdl.predict_proba(X_node[train_idx][va_part])[:, 1]
    train_set = set(train_idx.tolist())
    GU = G.to_undirected()
    flagged = []
    for i, node in enumerate(train_idx):
        given = y_given[node]
        p_opp = (1 - oof[i]) if given == 1 else oof[i]
        nb_labels = [y_given[v] for v in GU.neighbors(node) if v in train_set]
        if nb_labels:
            opp_share = float(np.mean([1 - v for v in nb_labels])) if given == 1 \
                else float(np.mean(nb_labels))
        else:
            opp_share = 0.0
        if (opp_share >= 0.70 and len(nb_labels) >= 3 and p_opp >= 0.50) or p_opp >= 0.97:
            flagged.append(node)
    for node in flagged:
        y_clean[node] = 1 - y_clean[node]
    info = {'oof_scores': {int(n): float(oof[pos[n]]) for n in train_idx},
            'flagged': sorted(int(n) for n in flagged)}
    return y_clean, info
