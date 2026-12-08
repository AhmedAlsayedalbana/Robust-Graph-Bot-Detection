"""Run all experiments for the Robust Graph-Based Bot Detection project.

Tasks covered:
  01 graph preparation/analysis (+ Gephi GEXF exports)
  02 graph-feature Logistic Regression baseline and GCN detector
  03 test-time structural robustness (random edge changes, models fixed)
  04 training-label poisoning robustness (retrain, clean test)
  05 defense: cross-validated training-label validation, before/after compare
  06 interpretation data: false-positive cases, before/after graph views data

Outputs: results/*.csv, figures/*.png, gephi/*.gexf (Gephi projects/PNGs are
produced from these GEXF files with the Gephi toolkit exporter in code/).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import botlab

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG, GEPHI = ROOT / 'data', ROOT / 'results', ROOT / 'figures', ROOT / 'gephi'
for d in (RES, FIG, GEPHI):
    d.mkdir(parents=True, exist_ok=True)

t0 = time.time()
def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)

nodes, edges, X, y = botlab.load_subset(str(DATA))
n = len(y)
ids = nodes.node_id.to_numpy()
log(f'loaded {n} nodes, {len(edges)} followers edges, features {X.shape}')

# --------------------------------------------------------------- Task 01
G = botlab.build_digraph(n, edges)
metrics, comm = botlab.graph_metrics(G, y)
pd.DataFrame([metrics]).to_csv(RES / 'graph_metrics.csv', index=False)
log(f"metrics: density {metrics['density']:.4f}, reciprocity {metrics['reciprocity']:.3f}, "
    f"communities {metrics['communities']}, modularity {metrics['modularity']:.3f}")

comm_df = pd.DataFrame({'node_id': ids, 'community': [comm[i] for i in range(n)], 'label_bot': y})
comm_summary = comm_df.groupby('community').agg(size=('node_id', 'count'),
                                                bots=('label_bot', 'sum')).reset_index()
comm_summary['bot_rate'] = comm_summary.bots / comm_summary['size']
comm_summary = comm_summary.sort_values('size', ascending=False)
comm_df.to_csv(RES / 'community_assignments.csv', index=False)
comm_summary.to_csv(RES / 'community_summary.csv', index=False)

edge_comp = {}
for a, b, name in [(0, 0, 'human->human'), (0, 1, 'human->bot'), (1, 0, 'bot->human'), (1, 1, 'bot->bot')]:
    edge_comp[name] = int(((y[edges.source] == a) & (y[edges.target] == b)).sum())
pd.DataFrame([edge_comp]).to_csv(RES / 'edge_label_composition.csv', index=False)
log(f'edge label composition: {edge_comp}')

indeg = np.array([d for _, d in G.in_degree()]); outdeg = np.array([d for _, d in G.out_degree()])
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, deg, title in [(axes[0], indeg, 'In-degree'), (axes[1], outdeg, 'Out-degree')]:
    ax.hist(np.log10(deg[y == 0] + 1), bins=30, alpha=0.7, label='Human')
    ax.hist(np.log10(deg[y == 1] + 1), bins=30, alpha=0.7, label='Bot')
    ax.set_xlabel('log10(degree + 1)'); ax.set_ylabel('Accounts'); ax.set_title(title); ax.legend()
fig.suptitle('Degree distributions by label (post-hoc view)')
fig.tight_layout(); fig.savefig(FIG / 'Fig1_degree_distributions.png', dpi=200); plt.close(fig)

top_comm = comm_summary.head(12)
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.bar([f"C{int(c)}" for c in top_comm.community], top_comm.bot_rate * 100)
ax.axhline(y.mean() * 100, color='r', linestyle='--', label=f'Overall bot share {y.mean() * 100:.1f}%')
ax.set_ylabel('Bot share (%)'); ax.set_title('Bot share in the 12 largest Louvain communities')
ax.legend(); fig.tight_layout(); fig.savefig(FIG / 'Fig2_community_bot_rates.png', dpi=200); plt.close(fig)

Xg = botlab.graph_features(G)
np.save(RES / 'graph_features.npy', Xg)
pd.DataFrame(Xg, columns=botlab.GRAPH_FEATURE_NAMES).assign(node_id=ids).to_csv(
    RES / 'graph_features.csv', index=False)
log('graph features computed')

# --------------------------------------------------------------- Task 02
train_idx, test_idx = botlab.fixed_split(y)
pd.DataFrame({'node_id': ids[train_idx]}).to_csv(RES / 'train_ids.csv', index=False)
pd.DataFrame({'node_id': ids[test_idx]}).to_csv(RES / 'test_ids.csv', index=False)
log(f'split: train {len(train_idx)} (bots {y[train_idx].sum()}), test {len(test_idx)} (bots {y[test_idx].sum()})')

A = botlab.normalized_adjacency(n, edges)
rows = []

def record(model_name, condition, scores, extra=None):
    r = botlab.eval_scores(y[test_idx], scores[test_idx])
    r.update({'model': model_name, 'condition': condition})
    if extra:
        r.update(extra)
    rows.append(r)
    log(f"{model_name} | {condition}: F1 {r['f1']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} "
        f"FP {r['FP']} FN {r['FN']}")
    return r

lr = botlab.train_lr(Xg, y, train_idx)
s_lr = botlab.lr_scores(lr, Xg)
record('Logistic Regression (graph features)', 'Clean', s_lr)

gcn = botlab.train_gcn(A, X, y, train_idx)
s_gcn = gcn.predict_scores(A, X)
record('GCN (node features + graph)', 'Clean', s_gcn,
       {'gcn_best_epoch': gcn.best_epoch_, 'gcn_val_f1': round(gcn.best_val_f1_, 3)})
log(f'GCN best epoch {gcn.best_epoch_}, val F1 {gcn.best_val_f1_:.3f}')

coef = pd.DataFrame({'feature': botlab.GRAPH_FEATURE_NAMES,
                     'coefficient': lr.named_steps['logisticregression'].coef_[0]})
coef.sort_values('coefficient', ascending=False).to_csv(RES / 'lr_coefficients.csv', index=False)

np.savez(RES / 'clean_scores.npz', lr=s_lr, gcn=s_gcn, train_idx=train_idx, test_idx=test_idx)

# --------------------------------------------------------------- Task 03
perturbed_store = {}
for rate in [0.01, 0.05, 0.10]:
    e_p, info = botlab.perturb_edges(edges, n, rate, seed=botlab.SEED)
    G_p = botlab.build_digraph(n, e_p)
    Xg_p = botlab.graph_features(G_p)
    A_p = botlab.normalized_adjacency(n, e_p)
    s_lr_p = botlab.lr_scores(lr, Xg_p)
    s_gcn_p = gcn.predict_scores(A_p, X)
    record('Logistic Regression (graph features)', f'Structural {int(rate * 100)}%', s_lr_p)
    record('GCN (node features + graph)', f'Structural {int(rate * 100)}%', s_gcn_p)
    perturbed_store[rate] = {'edges': e_p, 'info': info, 'Xg': Xg_p, 'A': A_p,
                             's_lr': s_lr_p, 's_gcn': s_gcn_p}
    log(f'perturbation {rate}: deleted {info["deleted"]}, added {info["added"]}, '
        f'changed nodes {len(info["changed_nodes"])}')

# --------------------------------------------------------------- Task 04
poison_store = {}
for rate in [0.05, 0.10, 0.20]:
    y_p, flips = botlab.poison_labels(y, train_idx, rate, seed=botlab.SEED)
    lr_p = botlab.train_lr(Xg, y_p, train_idx)
    gcn_p = botlab.train_gcn(A, X, y_p, train_idx)
    record('Logistic Regression (graph features)', f'Poisoning {int(rate * 100)}%',
           botlab.lr_scores(lr_p, Xg))
    record('GCN (node features + graph)', f'Poisoning {int(rate * 100)}%',
           gcn_p.predict_scores(A, X), {'gcn_best_epoch': gcn_p.best_epoch_})
    poison_store[rate] = {'y': y_p, 'flips': flips, 'lr': lr_p, 'gcn': gcn_p}
    log(f'poisoning {rate}: flipped {len(flips)} training labels')

# --------------------------------------------------------------- Task 05
y_poisoned = poison_store[0.10]['y']; flips10 = set(poison_store[0.10]['flips'].tolist())
y_cleaned, dinfo = botlab.validate_labels(X, G, y_poisoned, train_idx)
flagged = set(dinfo['flagged'])
caught = len(flagged & flips10)
false_flags = len(flagged - flips10)
correct_relabels = sum(1 for node in flagged if y_cleaned[node] == y[node])
defense_stats = {
    'poisoned_labels': len(flips10), 'flagged': len(flagged),
    'poisoned_caught': caught, 'poisoned_catch_rate': caught / max(len(flips10), 1),
    'clean_labels_wrongly_flagged': false_flags,
    'clean_flag_rate': false_flags / max(len(train_idx) - len(flips10), 1),
    'flagged_relabelled_correctly': correct_relabels,
}
pd.DataFrame([defense_stats]).to_csv(RES / 'defense_cleaning_stats.csv', index=False)
log(f'defense cleaning: {defense_stats}')

lr_d = botlab.train_lr(Xg, y_cleaned, train_idx)
gcn_d = botlab.train_gcn(A, X, y_cleaned, train_idx)
record('Logistic Regression (graph features)', 'Poisoning 10% + Defense', botlab.lr_scores(lr_d, Xg))
record('GCN (node features + graph)', 'Poisoning 10% + Defense', gcn_d.predict_scores(A, X),
       {'gcn_best_epoch': gcn_d.best_epoch_})

# Defense-trained models under structural change (same 5% perturbed graph)
p5 = perturbed_store[0.05]
record('Logistic Regression (graph features)', 'Structural 5% + Defense',
       botlab.lr_scores(lr_d, p5['Xg']))
record('GCN (node features + graph)', 'Structural 5% + Defense',
       gcn_d.predict_scores(p5['A'], X))

# Defense applied to clean labels (does validation hurt clean training?)
y_clean_def, dinfo_clean = botlab.validate_labels(X, G, y, train_idx)
lr_cd = botlab.train_lr(Xg, y_clean_def, train_idx)
gcn_cd = botlab.train_gcn(A, X, y_clean_def, train_idx)
record('Logistic Regression (graph features)', 'Clean + Defense', botlab.lr_scores(lr_cd, Xg))
record('GCN (node features + graph)', 'Clean + Defense', gcn_cd.predict_scores(A, X),
       {'gcn_best_epoch': gcn_cd.best_epoch_})
log(f'clean-label validation flagged {len(dinfo_clean["flagged"])} clean training labels')

results = pd.DataFrame(rows)
order = ['Clean', 'Clean + Defense', 'Structural 1%', 'Structural 5%', 'Structural 10%',
         'Structural 5% + Defense', 'Poisoning 5%', 'Poisoning 10%', 'Poisoning 20%',
         'Poisoning 10% + Defense']
results['condition'] = pd.Categorical(results['condition'], categories=order, ordered=True)
results = results.sort_values(['model', 'condition'])
results.to_csv(RES / 'comparison_table.csv', index=False)
log('comparison table saved')

# --------------------------------------------------------------- figures
def pivot_metric(metric):
    return results.pivot(index='condition', columns='model', values=metric).reindex(order)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, conds, title in [
        (axes[0], ['Clean', 'Structural 1%', 'Structural 5%', 'Structural 10%'], 'Structural change'),
        (axes[1], ['Clean', 'Poisoning 5%', 'Poisoning 10%', 'Poisoning 20%', 'Poisoning 10% + Defense'], 'Label poisoning')]:
    for model in results.model.unique():
        sub = results[results.model == model].set_index('condition')
        ax.plot(conds, [sub.loc[c, 'f1'] for c in conds], marker='o', label=model)
    ax.set_title(title); ax.set_ylabel('F1 (bot class)'); ax.set_ylim(0, 1.02)
    ax.tick_params(axis='x', rotation=25); ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.suptitle('Robustness curves: F1 under structural change and label poisoning')
fig.tight_layout(); fig.savefig(FIG / 'Fig3_robustness_curves.png', dpi=200); plt.close(fig)

main_conds = ['Clean', 'Structural 5%', 'Poisoning 10%', 'Poisoning 10% + Defense']
fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
for i, model in enumerate(results.model.unique()):
    for j, cond in enumerate(main_conds):
        r = results[(results.model == model) & (results.condition == cond)].iloc[0]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        ax = axes[i, j]
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=2400)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, int(cm[a, b]), ha='center', va='center', fontsize=11,
                        fontweight='bold', color='white' if cm[a, b] > 1200 else '#16324f')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred human', 'Pred bot'], fontsize=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(['Human', 'Bot'], fontsize=7)
        ax.set_title(f"{'LR' if i == 0 else 'GCN'} — {cond}", fontsize=9)
fig.suptitle('Confusion matrices: clean, structural change, poisoning, poisoning + defense')
fig.tight_layout(); fig.savefig(FIG / 'Fig4_confusion_matrices.png', dpi=200); plt.close(fig)

# GCN hidden-embedding PCA (post-hoc labels for interpretation only)
from sklearn.decomposition import PCA
H = gcn.hidden_embeddings(A, X)
xy = PCA(n_components=2, random_state=botlab.SEED).fit_transform(H)
fig, ax = plt.subplots(figsize=(8, 5.5))
for v, c, name in [(0, '#2e6da4', 'Human (post-hoc)'), (1, '#c0392b', 'Bot (post-hoc)')]:
    m = y == v
    ax.scatter(xy[m, 0], xy[m, 1], c=c, s=6, alpha=0.5, label=name, edgecolors='none')
ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_title('GCN hidden embeddings — PCA projection')
ax.legend(); fig.tight_layout(); fig.savefig(FIG / 'Fig5_gcn_embedding_pca.png', dpi=200); plt.close(fig)

# --------------------------------------------------------------- Task 06 cases
def case_rows(scores, model_name, kind, k=3):
    pred = (scores[test_idx] >= 0.5).astype(int)
    yt = y[test_idx]
    if kind == 'FP':
        cand = test_idx[(yt == 0) & (pred == 1)]
        cand = cand[np.argsort(-scores[cand])][:k]
    else:
        cand = test_idx[(yt == 1) & (pred == 0)]
        cand = cand[np.argsort(scores[cand])][:k]
    GU = G.to_undirected()
    out = []
    for node in cand:
        nb = list(GU.neighbors(node))
        out.append({'model': model_name, 'case_type': kind, 'node_id': ids[node],
                    'score': float(scores[node]), 'in_degree': int(indeg[node]),
                    'out_degree': int(outdeg[node]), 'neighbors': len(nb),
                    'bot_neighbors_posthoc': int(y[nb].sum()) if nb else 0,
                    'community': int(comm[node])})
    return out

cases = (case_rows(s_gcn, 'GCN', 'FP') + case_rows(s_gcn, 'GCN', 'FN') +
         case_rows(s_lr, 'LR', 'FP') + case_rows(s_lr, 'LR', 'FN'))
pd.DataFrame(cases).to_csv(RES / 'error_cases.csv', index=False)
log(f'error cases: {cases}')

# --------------------------------------------------------------- Gephi GEXF
pr = nx.pagerank(G, alpha=0.85)
changed5 = set(p5['info']['changed_nodes'])
split_name = np.array(['test'] * n, dtype=object); split_name[train_idx] = 'train'
poison_flag = np.zeros(n, dtype=int); poison_flag[list(flips10)] = 1

def write_gexf(path, edge_df, node_attrs):
    H = nx.DiGraph()
    for i in range(n):
        attrs = {}
        for k, v in node_attrs.items():
            val = v[i]
            if isinstance(v, np.ndarray) and v.dtype.kind == 'f':
                attrs[k] = float(val)
            elif isinstance(v, np.ndarray) and v.dtype.kind in 'iu':
                attrs[k] = int(val)
            else:
                attrs[k] = str(val)
        H.add_node(ids[i], **attrs)
    for r in edge_df.itertuples(index=False):
        H.add_edge(ids[int(r.source)], ids[int(r.target)], weight=float(r.weight))
    nx.write_gexf(H, path)
    log(f'wrote {path.name}: {H.number_of_nodes()} nodes, {H.number_of_edges()} edges')

base_attrs = {'community': np.array([comm[i] for i in range(n)]),
              'pagerank': np.array([pr[i] for i in range(n)]),
              'label_bot': y, 'in_degree': indeg, 'out_degree': outdeg,
              'gcn_score': s_gcn, 'lr_score': s_lr,
              'split': split_name, 'poisoned_label': poison_flag,
              'changed_in_perturbation': np.array([1 if i in changed5 else 0 for i in range(n)])}
write_gexf(GEPHI / 'MGTAB_followers_clean.gexf', edges, base_attrs)
write_gexf(GEPHI / 'MGTAB_followers_perturbed5.gexf', p5['edges'], base_attrs)

log(f'done in {time.time() - t0:.0f}s')
print(results[['model', 'condition', 'precision', 'recall', 'f1', 'FP', 'FN']].to_string(index=False))
