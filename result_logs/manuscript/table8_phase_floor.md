**Table 15. What size of phase or coupling effect these features would have found. Same corpora, same folds, same features as Table 14.**

| corpus | injected effect | protocol | detection floor (k) | accuracy at floor | accuracy at k = 0 | chance |
|---|---|---|---|---|---|---|
| ds003626 | inter-ROI phase lag | within-subject | 0.1 | 0.3169 | 0.2483 | 0.2500 |
| ds003626 | inter-ROI phase lag | LOSO | 0.05 | 0.2921 | 0.2325 | 0.2500 |
| ds003626 | theta-beta coupling | within-subject | 0.1 | 0.2852 | 0.2610 | 0.2500 |
| ds003626 | theta-beta coupling | LOSO | 0.05 | 0.2762 | 0.2568 | 0.2500 |
| bcic2020 | inter-ROI phase lag | within-subject | 0.05 | 0.2410 | 0.2065 | 0.2000 |
| bcic2020 | inter-ROI phase lag | LOSO | 0.05 | 0.2477 | 0.1918 | 0.2000 |
| bcic2020 | theta-beta coupling | within-subject | 0.1 | 0.2240 | 0.2135 | 0.2000 |
| bcic2020 | theta-beta coupling | LOSO | 0.1 | 0.2218 | 0.2023 | 0.2000 |
| karaone | inter-ROI phase lag | within-subject | 0.05 | 0.2226 | 0.1400 | 0.1429 |
| karaone | inter-ROI phase lag | LOSO | 0.05 | 0.2291 | 0.1397 | 0.1429 |
| karaone | theta-beta coupling | within-subject | 0.05 | 0.1412 | 0.1283 | 0.1429 |
| karaone | theta-beta coupling | LOSO | 0.4 | 0.2035 | 0.1347 | 0.1429 |

*k is the mechanism, not an accuracy: for the phase lag it is the fraction of one ROI's in-band component replaced by a lagged copy of the other's, and for coupling it is the modulation depth of the beta envelope by theta phase. Neither changes any amplitude, and a band-power decoder over the same region detects neither at any k.*

