# Antisymmetric Transformer

Experimental byte-level autoregressive Transformer with signed XOR-character weight sharing.

For input width a=k*m, the linear layer uses W[i,j*m+t]=(-1)^popcount(i&j) V[i,t], for 0<=j<k. The symmetric control uses all positive signs. This reduces independent linear weights by k, not necessarily total model parameters by k.

## Historical V1 benchmark
Two blocks, four attention heads, context 48 bytes, 250 AdamW steps, one seed. Training uses the first 300 sorted Python source paths under /usr/lib/python3.*/ and a contiguous 90/10 byte split. Corpus contents depend on the machine.

| Model | Parameters | Validation perplexity |
|---|---:|---:|
| Dense | 119552 | 10.9691 |
| Signed k=4 | 45824 | 11.4027 |
| Unsigned k=4 | 45824 | 13.0957 |
| Small dense | 43056 | 11.8379 |

Signed model: 61.67% fewer independent parameters and 3.95% higher perplexity than dense. The small dense baseline has fewer parameters than the signed model. Single seed, tiny corpus, no generalization claim. Weight matrices are reconstructed during forward passes; no demonstrated inference memory or speed advantage. Weight sharing is known; novelty not established.

## Reproduce
Python 3 with PyTorch; run python train.py on a suitable Linux system. It writes checkpoints, corpus-info.txt and results.csv. Archived results are historical, not rerun on GitHub.

## Publication status
Code and benchmark results only. Trained checkpoints withheld pending corpus provenance and license review. No license grant is specified here.
