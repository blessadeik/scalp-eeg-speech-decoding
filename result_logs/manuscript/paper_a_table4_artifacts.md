**Table 7. Artifact controls. Within-subject throughout, so each row is the most favourable protocol for the effect being tested.**

| corpus / condition | channels or band | accuracy | sig. threshold | run_id |
|---|---|---|---|---|
| ds003626 PRONOUNCED | 128-ch scalp montage | 0.3422 | 0.330 | 20260731_100855_eegnet_inner_speech_within-subject-5fold |
| ds003626 PRONOUNCED | frontocentral/central ROI | 0.3574 | 0.330 | 20260731_125155_eegnet_inner_speech_within-subject-5fold |
| ds003626 PRONOUNCED | peripheral/temporal ring | 0.4038 | 0.330 | 20260731_125523_eegnet_inner_speech_within-subject-5fold |
| ds003626 PRONOUNCED | 8 EXG channels only | 0.6665 | 0.330 | 20260731_130042_eegnet_inner_speech_within-subject-5fold |
| ds003626 PRONOUNCED | 2 lip electrodes only | 0.6708 | 0.330 | 20260731_135236_eegnet_inner_speech_within-subject-5fold |
| KaraOne SPOKEN (bandpower_lr) | 8–30 Hz (mu/beta) | 0.1488 | 0.218 | 20260819_105708_bandpower_lr_karaone_within-subject-5fold |
| KaraOne SPOKEN (bandpower_lr) | 30–45 Hz | 0.1746 | 0.218 | 20260819_105720_bandpower_lr_karaone_within-subject-5fold |
| KaraOne SPOKEN (bandpower_lr) | 45–100 Hz | 0.2061 | 0.218 | 20260819_105733_bandpower_lr_karaone_within-subject-5fold |
| BCIC2020-3 IMAGINED | 8–13 Hz | 0.2638 | 0.235 | 20260820_141543_bandpower_lr_bcic2020_within-subject-5fold |
| BCIC2020-3 IMAGINED | 20–30 Hz | 0.3082 | 0.235 | 20260820_141626_bandpower_lr_bcic2020_within-subject-5fold |
| BCIC2020-3 IMAGINED | 30–45 Hz | 0.3560 | 0.235 | 20260820_141647_bandpower_lr_bcic2020_within-subject-5fold |
| BCIC2020-3 IMAGINED | 62–100 Hz | 0.3815 | 0.235 | 20260820_141927_bandpower_lr_bcic2020_within-subject-5fold |

*The discriminator is frequency and location. Neural speech-motor activity is a mu (8–13 Hz) / beta (13–30 Hz) power DECREASE over central sites; surface EMG is broadband from ~20 Hz upward, rising with contraction, and peripheral (Muthukumaraswamy 2013, Front Hum Neurosci 7:138). **Every corpus fails on one or both criteria: two lip electrodes beat the 128-channel scalp montage on ds003626 pronounced speech; KaraOne spoken and BCIC2020-3 imagined speech both rise monotonically with frequency.***

