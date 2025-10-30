import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

def generate_sbm(n, k, p_in, p_out, seed=None):
    if seed is not None:
        np.random.seed(seed)
    
    sizes = [n // k] * k
    for i in range(n % k):
        sizes[i] += 1
    
    p_matrix = np.full((k, k), p_out)
    np.fill_diagonal(p_matrix, p_in)
    
    G = nx.stochastic_block_model(sizes, p_matrix, seed=seed)
    
    true_labels = np.zeros(n, dtype=int)
    idx = 0
    for i, size in enumerate(sizes):
        true_labels[idx:idx + size] = i
        idx += size
    
    return G, true_labels

def compute_normalized_laplacian(G):
    A = nx.adjacency_matrix(G)
    n = A.shape[0]
    
    degrees = np.array(A.sum(axis=1)).flatten()
    
    degrees[degrees == 0] = 1
    
    D_inv_sqrt = csr_matrix(np.diag(1.0 / np.sqrt(degrees)))
    
    I = csr_matrix(np.eye(n))
    L = I - D_inv_sqrt @ A @ D_inv_sqrt
    
    return L

def spectral_clustering(G, k, max_iter=1000):
    L = compute_normalized_laplacian(G)
    
    eigenvalues, eigenvectors = eigsh(L, k=k, which='SM', maxiter=max_iter)
    
    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
    labels = kmeans.fit_predict(eigenvectors)
    
    return labels, eigenvalues, eigenvectors

def compute_full_spectrum(G, max_eigs):
    L = compute_normalized_laplacian(G)
    n = L.shape[0]
    k = min(max_eigs, n - 2)
    
    try:
        eigenvalues, _ = eigsh(L, k=k, which='SM', maxiter=2000)
        return np.sort(eigenvalues)
    except:
        L_dense = L.toarray()
        eigenvalues = np.linalg.eigvalsh(L_dense)
        return np.sort(eigenvalues)[:k]

def visualize_graph(G, labels, true_labels, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    pos = nx.spring_layout(G, seed=42, k=0.5, iterations=50)
    
    axes[0].set_title('Pronađeni klasteri (Spektralno klasterisanje)', fontsize=14, fontweight='bold')
    nx.draw(G, pos, node_color=labels, cmap='viridis', node_size=50, 
            with_labels=False, ax=axes[0], edge_color='gray', alpha=0.3)
    
    axes[1].set_title('Pravi klasteri (Ground Truth)', fontsize=14, fontweight='bold')
    nx.draw(G, pos, node_color=true_labels, cmap='viridis', node_size=50, 
            with_labels=False, ax=axes[1], edge_color='gray', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_spectrum(eigenvalues, output_path):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(eigenvalues) + 1), eigenvalues, 'o-', linewidth=2, markersize=6)
    plt.xlabel('Indeks sopstvene vrednosti', fontsize=12, fontweight='bold')
    plt.ylabel('Sopstvena vrednost', fontsize=12, fontweight='bold')
    plt.title('Spektar normalizovanog Laplasijana', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(
        description='Spektralno klasterisanje grafova pomoću stochastic block modela'
    )
    parser.add_argument('--n', type=int, default=200, help='Broj čvorova')
    parser.add_argument('--k', type=int, default=3, help='Broj zajednica/klastera')
    parser.add_argument('--p-in', type=float, default=0.15, help='Verovatnoća povezanosti unutar zajednice')
    parser.add_argument('--p-out', type=float, default=0.02, help='Verovatnoća povezanosti između zajednica')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--max-eigs-iter', type=int, default=1000, help='Maksimalan broj iteracija za eigsh')
    parser.add_argument('--outdir', type=str, default='outputs', help='Direktorijum za rezultate')
    
    args = parser.parse_args()
    
    output_dir = Path(args.outdir)
    output_dir.mkdir(exist_ok=True)
    
    print(f"{'='*60}")
    print(f"Spektralno klasterisanje grafova - Stochastic Block Model")
    print(f"{'='*60}")
    print(f"Parametri:")
    print(f"  Broj cvorova (n):           {args.n}")
    print(f"  Broj zajednica (k):         {args.k}")
    print(f"  Verovatnoca unutar (p_in):  {args.p_in}")
    print(f"  Verovatnoca izmedju (p_out): {args.p_out}")
    print(f"  Random seed:                {args.seed}")
    print(f"{'='*60}\n")
    
    print("[1] Generisanje stochastic block model grafa...")
    G, true_labels = generate_sbm(args.n, args.k, args.p_in, args.p_out, args.seed)
    num_edges = G.number_of_edges()
    print(f"   -> Graf kreiran: {args.n} cvorova, {num_edges} ivica\n")
    
    print("[2] Racunanje spektralnog klasterisanja...")
    predicted_labels, k_eigenvalues, eigenvectors = spectral_clustering(G, args.k, args.max_eigs_iter)
    print(f"   -> Izvuceno {args.k} sopstvenih vektora")
    print(f"   -> K-means klasterisanje zavrseno\n")
    
    print("[3] Racunanje metrika kvaliteta klasterisanja...")
    ari = adjusted_rand_score(true_labels, predicted_labels)
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    print(f"   -> ARI (Adjusted Rand Index):           {ari:.4f}")
    print(f"   -> NMI (Normalized Mutual Information): {nmi:.4f}\n")
    
    print("[4] Racunanje spektra (prvih 50 sopstvenih vrednosti)...")
    full_spectrum = compute_full_spectrum(G, 50)
    print(f"   -> Spektar izracunat: {len(full_spectrum)} sopstvenih vrednosti\n")
    
    print("[5] Kreiranje vizualizacija...")
    graph_output = output_dir / 'graph_clusters.png'
    visualize_graph(G, predicted_labels, true_labels, graph_output)
    print(f"   -> Graf sacuvan: {graph_output}")
    
    spectrum_output = output_dir / 'eigs_spectrum.png'
    visualize_spectrum(full_spectrum, spectrum_output)
    print(f"   -> Spektar sacuvan: {spectrum_output}\n")
    
    print("[6] Cuvanje rezultata...")
    metrics = {
        'parameters': {
            'n': args.n,
            'k': args.k,
            'p_in': args.p_in,
            'p_out': args.p_out,
            'seed': args.seed
        },
        'graph_stats': {
            'num_nodes': args.n,
            'num_edges': num_edges
        },
        'metrics': {
            'ARI': float(ari),
            'NMI': float(nmi)
        },
        'eigenvalues': {
            f'lambda_{i+1}': float(val) for i, val in enumerate(k_eigenvalues)
        }
    }
    
    metrics_output = output_dir / 'metrics.json'
    with open(metrics_output, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"   -> Metrike sacuvane: {metrics_output}\n")
    
    print(f"{'='*60}")
    print(">> Analiza uspesno zavrsena!")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()

