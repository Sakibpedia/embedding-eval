# embedding-eval

Similarity metrics for embeddings using only `math`: dot product, norm, cosine, nearest neighbours and a pairwise matrix.

```python
from embedding_eval import cosine, nearest

cosine([1, 0], [1, 0])  # 1.0
nearest([1, 0], {"a": [1, 0], "b": [0, 1]}, limit=1)
# [('a', 1.0)]
```

Zero vectors return `0.0` similarity instead of dividing by zero. Mismatched vector lengths raise `ValueError`.

`python -m unittest discover -s tests` — 4 tests. MIT licensed.
