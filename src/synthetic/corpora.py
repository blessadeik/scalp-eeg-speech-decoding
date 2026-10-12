"""
The three corpora the detection floor can be measured on.

WHY THIS EXISTS
---------------
`scripts/synthetic_floor.py` and `scripts/synthetic_floor_reference.py` were
written against ds003626 and hardcode its cache key, its sampling rate, its
epoch start and its channel order. That was defensible when it was the only
corpus with a montage the injector could place. It is not defensible now: the
manuscript generalises a single detection floor -- "nothing of this kind above
0.54 uV was there" -- across THREE corpora from a measurement made on one, and a
referee noticed.

Each corpus is a different instrument, not a different setting. The three differ
in class count (4 / 5 / 7), epoch length (2.5 / 3.1 / 5.0 s), channel count
(128 / 64 / 68), montage family, and -- most consequentially for a floor --
trials per class per subject, which spans a factor of twenty.

WHERE THE INJECTION WINDOW GOES, AND THE CHOICE THAT IS NOT NEUTRAL
-------------------------------------------------------------------
The effect is given a FIXED PHYSICAL DURATION of 1.5 s, starting at each
corpus's own epoch start. The alternative -- scaling the window to a fixed
FRACTION of the epoch -- was rejected because it would make the injected effect
1.5 s long on ds003626 and 3.0 s long on KaraOne, so a difference between their
floors could not be attributed to the corpus.

The cost of that choice is recorded rather than hidden: the effect covers 60% of
the ds003626 epoch, 48% of BCIC2020-3's and only 30% of KaraOne's, so a decoder
reading the whole epoch faces a more diluted effect on KaraOne. That dilution is
a real consequence of KaraOne's own 5 s epoching, which exists because its
thinking interval is ~4.985 s; a genuine speech effect there would be diluted
the same way. `epoch_fraction_covered` is reported on every cell so the
comparison is made with it in view.

WHAT IS DELIBERATELY NOT HERE
-----------------------------
No corpus is pooled with another and no classifier is transferred between them
(`docs/DATASETS.md` section 4). This registry exists so the same measurement can
be REPEATED on each, independently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from src.synthetic.injection import InjectionConfig

# The 1.5 s speech-motor window, the value the published ds003626 floor used.
INJECT_DURATION_S = 1.5


@dataclass(frozen=True)
class Corpus:
    """One instrument the detection floor can be measured on."""
    name: str
    dataset: str
    cache: str
    sfreq: float
    tmin_s: float                 # absolute epoch time of sample 0
    tmax_s: float
    n_classes: int
    n_trials: int
    channels: str                 # which registry supplies ch_names
    drop_emg_flagged: bool
    note: str

    @property
    def epoch_s(self) -> float:
        return self.tmax_s - self.tmin_s

    @property
    def epoch_fraction_covered(self) -> float:
        """Fraction of the epoch the 1.5 s injection window occupies."""
        return min(1.0, INJECT_DURATION_S / self.epoch_s)

    def ch_names(self) -> List[str]:
        """The cache's channel axis, in stored order, from its own registry."""
        if self.channels == "biosemi128":
            from src.preprocessing.channel_rois import BIOSEMI128_ORDER
            return list(BIOSEMI128_ORDER)
        if self.channels == "karaone68":
            from src.preprocessing.channels import KARAONE_CHANNELS
            return list(KARAONE_CHANNELS)
        if self.channels == "bcic64":
            from src.preprocessing.bcic2020_channels import BCIC_CHANNELS
            return list(BCIC_CHANNELS)
        raise ValueError(f"unknown channel registry {self.channels!r}")

    def injection_config(self, k: float, effect: str = "erd",
                         seed: int = 42, **overrides) -> InjectionConfig:
        """This corpus's config, with the injection window on its own epoch.

        `onset_s` and `duration_s` are set here rather than left at the
        dataclass defaults, which are ds003626's. Passing ds003626's onset of
        1.0 s to KaraOne would place the effect correctly by accident and to
        BCIC2020-3 incorrectly; passing it to a corpus whose epoch started later
        would place it outside the epoch entirely, and the envelope would
        silently be all zeros -- an injection of nothing, reported as an
        injection of k.
        """
        kw = dict(onset_s=self.tmin_s, duration_s=INJECT_DURATION_S)
        kw.update(overrides)
        return InjectionConfig(k=k, effect=effect, seed=seed, **kw)


CORPORA: Dict[str, Corpus] = {
    "ds003626": Corpus(
        name="ds003626",
        dataset="inner_speech",
        cache="inner_speech_c1_action_128.0hz_1.0-45.0",
        sfreq=128.0, tmin_s=1.0, tmax_s=3.5,
        n_classes=4, n_trials=2236,
        channels="biosemi128",
        # Reproduces the 2026-07-28 anchor runs, which predate the flag. cond1
        # carries 72 author EMG flags; keeping them is what makes the k=0 cell
        # bit-comparable to its anchor.
        drop_emg_flagged=False,
        note="INNER speech, 4 Spanish direction words. c1 = INNER (S0-PRE-A); "
             "the directory name encodes the old, wrong mapping. ~56 trials "
             "per class per subject over 10 subjects. This is the corpus the "
             "published 0.54 uV floor was measured on."),
    "bcic2020": Corpus(
        name="bcic2020",
        dataset="bcic2020",
        cache="bcic2020_imagined5_128.0hz_1.0-45.0",
        sfreq=128.0, tmin_s=0.0, tmax_s=3.10546875,
        n_classes=5, n_trials=6000,
        channels="bcic64",
        drop_emg_flagged=False,
        note="BCI Competition 2020 Track 3: 5 imagined phrases, 15 subjects, "
             "80 trials per class per subject -- by far the richest of the "
             "three, and the only one whose within-subject diagonal sits well "
             "above chance. No EOG/EMG/EKG channels exist on this montage."),
    "karaone": Corpus(
        name="karaone",
        dataset="karaone",
        cache="karaone_imagined_phonemes_t0.0-5.0_128.0hz_1.0-45.0",
        sfreq=128.0, tmin_s=0.0, tmax_s=5.0,
        n_classes=7, n_trials=1217,
        channels="karaone68",
        drop_emg_flagged=False,
        note="IMAGINED speech, the 7 phonemic prompts only. The four word "
             "prompts are excluded deliberately: word-vs-phoneme decodes at "
             "0.8371 across 14/14 subjects, so any 11-prompt contrast can "
             "score above chance on prompt type and duration alone. ~12 trials "
             "per class per subject, the scarcest of the three. Six of its 68 "
             "channels have no montage position and receive zero injection."),
    "karaone_state": Corpus(
        name="karaone_state",
        dataset="karaone",
        cache="karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0",
        sfreq=128.0, tmin_s=0.0, tmax_s=4.0,
        n_classes=2, n_trials=3826,
        channels="karaone68",
        drop_emg_flagged=False,
        note="SPEECH STATE, not content: rest (clearing) vs speech (thinking), "
             "14 subjects. NOT a detection-floor corpus -- it is the S15 "
             "implementation check. Band power reaches 0.6515 here after "
             "artifact and elapsed-time controls, so a feature family that "
             "CANNOT recover it is broken and nothing else it produces is "
             "interpretable. Read section 2.5 of docs/DATASETS.md before "
             "quoting any number from it: rest systematically precedes speech "
             "in the same continuous recording, so the contrast is confounded "
             "with elapsed time."),
}

# Content tasks only. `karaone_state` is a state contrast and does not belong on
# a detection-floor curve for speech CONTENT.
FLOOR_CORPORA = ("ds003626", "bcic2020", "karaone")


def get(name: str) -> Corpus:
    if name not in CORPORA:
        raise KeyError(f"unknown corpus {name!r}; have {sorted(CORPORA)}")
    return CORPORA[name]


def load(name: str):
    """The corpus's cache bundle, with X loaded."""
    from scripts.build_cache import load_cache
    c = get(name)
    return load_cache(c.cache, load_X=True, drop_emg_flagged=c.drop_emg_flagged)


def summary_row(c: Corpus) -> Tuple[str, ...]:
    return (c.name, c.cache, f"{c.n_trials}", f"{c.n_classes}",
            f"{c.tmin_s:g}-{c.tmax_s:g}s", f"{c.epoch_fraction_covered:.0%}")