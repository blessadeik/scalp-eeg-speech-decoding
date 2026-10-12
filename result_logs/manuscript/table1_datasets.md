**Table 1. The three corpora. All are covert (imagined) speech; conditions used for artifact controls are named in Table 6.**

| corpus | subjects | task | classes | channels | sampling | analysis window | trials | cache key |
|---|---|---|---|---|---|---|---|---|
| BCI Competition 2020, Track 3 | 15 | 5 imagined phrases | Hello / Help me / Stop / Thank you / Yes | 64 | 256→128 Hz | 0.0–3.1 s | 80/class/subject | bcic2020_imagined5_128.0hz_1.0-45.0 |
| ds003626 'Thinking out loud' | 10 | 4 inner-speech words | arriba / abajo / derecha / izquierda | 128 | 256→128 Hz | 1.0–3.5 s | ~56/class/subject | inner_speech_c1_action_128.0hz_1.0-45.0 |
| KaraOne | 14 | 4 imagined words / 11 prompts | gnaw / knew / pat / pot (+7 phonemes) | 62 (68 stored) | 1000→128 Hz | 0.0–5.0 s | ~12/class/subject | karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0 |

*ds003626 condition codes are `0=PRONOUNCED, 1=INNER, 2=visualized`; the loader had 0 and 1 transposed project-wide until 2026-07-30 (S0-PRE-A). KaraOne stores 68 channels, six of which are not cortical; all KaraOne results here use the 62 scalp channels re-referenced to their own mean.*

