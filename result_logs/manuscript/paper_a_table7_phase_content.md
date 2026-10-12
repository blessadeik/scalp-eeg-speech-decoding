**Table 14. Phase, connectivity and cross-frequency coupling on speech content. Three corpora, two ROI sets, and both the cross-subject and within-subject protocols.**

| feature family | validated on injected ground truth | cells | surviving FDR | largest lift | accuracy there | Wilcoxon p | q |
|---|---|---|---|---|---|---|---|
| connectivity (signed wPLI) | yes | 18 | 0 | +0.0165 | 0.2165 | 0.0345 | 0.8824 |
| cross-frequency coupling | yes | 18 | 0 | +0.0166 | 0.2666 | 0.0176 | 0.8824 |
| phase at a latency | no (exploratory) | 18 | 0 | +0.0175 | 0.1603 | 0.1446 | 0.9761 |

*The connectivity and coupling families are validated against injected ground truth before being run on real data (§4.10); the phase family is not, and its cells are exploratory. Benjamini-Hochberg is applied across the whole family of 54 cells.*

