# Robust Graph-Based Bot Detection in Social Networks

Final project for Social Network Computing in Cybersecurity — building a bot detector and testing how reliable it stays under attack.

## What was built
Two detectors on the MGTAB benchmark (followers graph, 10,199 accounts, 308,120 edges):
- **Graph-feature Logistic Regression** — 10 structural features (degree, clustering, PageRank, reciprocity, core number, ego density)
- **Graph Convolutional Network (GCN)** — 2-layer, implemented in NumPy/SciPy with analytic gradients

## Experiments
- **Clean performance** — fixed stratified 70/30 split, test labels hidden during training
- **Structural robustness** — random edge deletion/addition at 1%, 5%, 10% on a local copy, models fixed
- **Label poisoning** — 5%, 10%, 20% of training labels flipped, clean test set
- **Defense** — cross-validated training-label validation (out-of-fold predictions + neighbor label agreement), flagging and relabeling suspicious training labels

## Key results
- GCN is stronger clean (F1 0.729) but more fragile under structural change; poisoning mainly trades precision for recall
- The defense cuts training label errors from 714 to 524 and restores the LR baseline to clean-level performance
- Full numbers: `results/comparison_table.csv`

## Repository contents
- `SNC_Final_Project_Report.pdf` — full project report
- `code/` — data preparation, detectors, and experiment runners (Python)
- `results/` — comparison table, graph metrics, defense cleaning stats
- `figures/` — degree distributions, community bot rates, robustness curves, confusion matrices, GCN embedding

## Dataset
MGTAB (Multi-Relational Graph-Based Twitter Account Detection Benchmark), used offline under its CC BY-NC-ND 4.0 license: https://github.com/GraphDetec/MGTAB

Tools: Python (NumPy, SciPy, scikit-learn, NetworkX) and Gephi.
