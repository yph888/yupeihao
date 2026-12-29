| 设置（seed 0） | 参数量 | macro-F1 | accuracy |
| --- | --- | --- | --- |
| MLP-256 (baseline) | 0.671M | 0.4729 | 0.7501 |
| MLP-512 (widened) | 1.473M | 0.4549 | 0.7456 |
| CNN (baseline) | 0.647M | 0.5482 | 0.7691 |
| CNN border-only | 0.647M | 0.2579 | 0.6918 |
| CNN centre-only | 0.647M | 0.5187 | 0.7691 |
| ViT (baseline) | 0.544M | 0.5487 | 0.7761 |
| ViT pos_embed=0 | 0.544M | 0.5409 | 0.7576 |