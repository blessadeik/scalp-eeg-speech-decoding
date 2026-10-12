# sPreprocessing (band-pass, notch, ICA/ASR, CAR, epoching)
from pathlib import Path
import mne
from mne_bids import BIDSPath, read_raw_bids
from omegaconf import OmegaConf
from typing import Dict, Tuple

def preprocess_bids(bids_root, sfreq_target=256, l_freq=1.0, h_freq=45.0, notch=60.0,
                    ica_n_components=20, ica_reject_eog=True, reref="CAR",
                    tmin=-0.2, tmax=0.8):
    bids_root = Path(bids_root)
    subjects = sorted([p.name.split('-')[-1] for p in bids_root.glob("sub-*")])
    out = {}
    for sub in subjects:
        bids_path = BIDSPath(subject=sub, task=None, root=bids_root, datatype="eeg", suffix="eeg")
        raw = read_raw_bids(bids_path=bids_path, verbose=False)
        if sfreq_target:
            raw.resample(sfreq_target)
        raw.notch_filter(notch, verbose=False)
        raw.filter(l_freq, h_freq, verbose=False)
        if reref.upper()=="CAR":
            raw.set_eeg_reference('average', projection=False, verbose=False)
        # ICA (quick template)
        ica = mne.preprocessing.ICA(n_components=ica_n_components, random_state=42, max_iter='auto')
        ica.fit(raw)
        if ica_reject_eog:
            eog_inds, _ = ica.find_bads_eog(raw)
            ica.exclude = eog_inds
        raw = ica.apply(raw.copy())
        # Epoch (placeholder: assumes events already present)
        events = mne.find_events(raw, shortest_event=1, verbose=False)
        if len(events)==0:
            print(f"[WARN] No events for sub-{sub}. Add a custom event reader.")
            continue
        event_id = {str(e): e for e in set(events[:,2])}
        epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                            baseline=None, preload=True)
        out[sub] = epochs
    return out

def preprocess_all_datasets(data_cfg, prep_cfg) -> Tuple[Dict[str, mne.Epochs], Dict[str, str]]:
    """Return:
       - epochs_by_sub: key = '<dsname>_sub-<id>' -> Epochs (sessions concatenated)
       - domain_by_sub: key -> dataset name (for DANN / analysis)
    """
    epochs_by_sub, domain_by_sub = {}, {}

    for ds in data_cfg["datasets"]:
        if not ds.get("enabled", True):
            continue
        if ds["type"] != "bids":
            raise NotImplementedError("Only BIDS datasets handled here.")

        ep = preprocess_bids_dataset(
            bids_root=ds["root"],
            tasks=ds.get("tasks", []),
            sfreq_target=data_cfg["sfreq_target"],
            l_freq=prep_cfg["l_freq"],
            h_freq=prep_cfg["h_freq"],
            notch=prep_cfg["notch"],
            ica_n_components=prep_cfg["ica_n_components"],
            ica_reject_eog=prep_cfg["ica_reject_eog"],
            reref=prep_cfg["rereference"],
            tmin=data_cfg["tmin"],
            tmax=data_cfg["tmax"],
        )

        for subj, epochs in ep.items():
            key = f"{ds['name']}_sub-{subj}"
            epochs_by_sub[key] = epochs
            domain_by_sub[key] = ds["name"]

    if not epochs_by_sub:
        raise FileNotFoundError("No enabled datasets produced Epochs. Check paths/tasks.")
    return epochs_by_sub, domain_by_sub


if __name__ == "__main__":
    data_cfg = OmegaConf.load("configs/data.yaml")
    prep_cfg = OmegaConf.load("configs/preprocess.yaml")
    epochs_by_sub, domain_by_sub = preprocess_all_datasets(data_cfg, prep_cfg)
    print(f"Preprocessed {len(epochs_by_sub)} subjects across "
          f"{len(set(domain_by_sub.values()))} dataset(s).")



    # epochs_by_sub = preprocess_bids(
    #     data_cfg["bids_root"],
    #     sfreq_target=data_cfg["sfreq_target"],
    #     l_freq=prep_cfg["l_freq"],
    #     h_freq=prep_cfg["h_freq"],
    #     notch=prep_cfg["notch"],
    #     ica_n_components=prep_cfg["ica_n_components"],
    #     ica_reject_eog=prep_cfg["ica_reject_eog"],
    #     reref=prep_cfg["rereference"],
    #     tmin=data_cfg["tmin"],
    #     tmax=data_cfg["tmax"],
    # )
    # print(f"Preprocessed {len(epochs_by_sub)} subjects.")
