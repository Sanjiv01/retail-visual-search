### Models (phone-photo queries, exact search)

| Model | Dim | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Embed, CPU | Embed, GPU | Bulk embed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 | 512 | **62.5%** ± 2.4 | 75.9% | 79.0% | 0.683 | 39 ms | 10 ms | 226 img/s |
| SigLIP 2 B/16 | 768 | **81.5%** ± 2.0 | 91.1% | 92.5% | 0.858 | 123 ms | 15 ms | 120 img/s |
| DINOv2 ViT-B/14 | 768 | **48.7%** ± 2.5 | 61.4% | 66.1% | 0.542 | 161 ms | 16 ms | 97 img/s |

### Models x indexes (phone-photo queries)

| Model | Index | Recall@1 | Recall@10 | Top-10 agreement with exact | Search p50 | Search p95 | Query end-to-end, CPU | Build | Size |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 | FAISS Flat (exact) | 62.5% | 79.0% | 100.0% | 3.36 ms | 4.22 ms | 43 ms | 0.01 s | 20 MB |
| CLIP ViT-B/32 | FAISS HNSW | 61.3% | 77.3% | 99.3% | 0.57 ms | 0.88 ms | 40 ms | 0.39 s | 23 MB |
| CLIP ViT-B/32 | pgvector exact scan | 62.5% | 79.0% | 100.0% | 43.95 ms | 67.21 ms | 83 ms | (same table) | 29 MB table |
| CLIP ViT-B/32 | pgvector HNSW | 61.5% | 77.5% | 99.1% | 3.34 ms | 4.74 ms | 43 ms | 6.1 s | 29 MB table + 27 MB index |
| SigLIP 2 B/16 | FAISS Flat (exact) | 81.5% | 92.5% | 100.0% | 3.55 ms | 4.75 ms | 127 ms | 0.02 s | 31 MB |
| SigLIP 2 B/16 | FAISS HNSW | 80.9% | 91.7% | 99.5% | 0.71 ms | 1.07 ms | 124 ms | 1.15 s | 33 MB |
| SigLIP 2 B/16 | pgvector exact scan | 81.5% | 92.5% | 100.0% | 58.99 ms | 76.22 ms | 182 ms | (same table) | 42 MB table |
| SigLIP 2 B/16 | pgvector HNSW | 81.1% | 91.9% | 99.6% | 3.87 ms | 5.30 ms | 127 ms | 8.7 s | 42 MB table + 41 MB index |
| DINOv2 ViT-B/14 | FAISS Flat (exact) | 48.7% | 66.1% | 100.0% | 4.22 ms | 5.62 ms | 165 ms | 0.02 s | 31 MB |
| DINOv2 ViT-B/14 | FAISS HNSW | 48.6% | 65.8% | 99.7% | 0.44 ms | 0.80 ms | 162 ms | 0.86 s | 33 MB |
| DINOv2 ViT-B/14 | pgvector exact scan | 48.7% | 66.1% | 100.0% | 61.88 ms | 79.90 ms | 223 ms | (same table) | 42 MB table |
| DINOv2 ViT-B/14 | pgvector HNSW | 48.6% | 65.7% | 99.8% | 3.03 ms | 4.33 ms | 164 ms | 6.1 s | 42 MB table + 41 MB index |

### Clean crop vs raw phone photo (exact search)

| Model | Recall@1 cropped | Recall@1 phone | Recall@10 cropped | Recall@10 phone |
|---|---:|---:|---:|---:|
| CLIP ViT-B/32 | 63.4% | 62.5% | 80.4% | 79.0% |
| SigLIP 2 B/16 | 82.1% | 81.5% | 92.5% | 92.5% |
| DINOv2 ViT-B/14 | 49.4% | 48.7% | 66.1% | 66.1% |

### Scale benchmark (siglip, synthetic beyond 10k)

| Vectors | Index | True product in top 10 | Agreement with exact | Search p50 | Build | Memory |
|---:|---|---:|---:|---:|---:|---:|
| 10,000 | Flat (exact) | 92.5% | 100.0% | 2.85 ms | 0.0 s | 31 MB |
| 10,000 | HNSW | 91.7% | 99.5% | 0.55 ms | 0.7 s | 33 MB |
| 10,000 | IVF-PQ | 87.8% | 66.5% | 0.17 ms | 2.4 s | 1 MB |
| 100,000 | Flat (exact) | 92.5% | 100.0% | 10.38 ms | 0.1 s | 307 MB |
| 100,000 | HNSW | 91.9% | 99.5% | 1.03 ms | 18.6 s | 333 MB |
| 100,000 | IVF-PQ | 88.1% | 67.8% | 1.06 ms | 14.2 s | 7 MB |
| 1,000,000 | Flat (exact) | 92.0% | 100.0% | 122.62 ms | 5.9 s | 3,072 MB |
| 1,000,000 | HNSW | 76.8% | 84.7% | 1.10 ms | 418.3 s | 3,328 MB |
| 1,000,000 | IVF-PQ | 89.3% | 65.9% | 4.24 ms | 62.8 s | 72 MB |
