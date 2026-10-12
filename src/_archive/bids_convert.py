# import os
# from pathlib import Path
# import mne
# from mne_bids import BIDSPath, write_raw_bids

# def convert_karaone(kara_dir, bids_root):
#     kara_dir = Path(kara_dir)
#     cnt_files = list(kara_dir.rglob("*.cnt"))
#     assert cnt_files, "No .cnt files found. Place KaraOne .cnt under data/raw/karaone"
#     for cnt in cnt_files:
#         raw = mne.io.read_raw_cnt(cnt, preload=True, verbose=False)
#         raw.set_montage("standard_1020", on_missing="ignore")
#         # If KaraOne comes with event markers in a stim channel, adapt name below:
#         events = mne.find_events(raw, shortest_event=1, verbose=False)
#         bids_path = BIDSPath(subject=cnt.stem.split('_')[0],
#                              task="speech",
#                              root=bids_root,
#                              datatype="eeg",
#                              suffix="eeg")
#         write_raw_bids(raw, bids_path, events_data=events, overwrite=True, verbose=False)

# def convert_inner_speech(inner_dir, bids_root):
#     inner_dir = Path(inner_dir)
#     bdf_files = list(inner_dir.rglob("*.bdf"))
#     assert bdf_files, "No .bdf files found. Place Inner Speech .bdf under data/raw/inner_speech"
#     for bdf in bdf_files:
#         raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False)
#         raw.set_montage("standard_1020", on_missing="ignore")
#         events = mne.find_events(raw, shortest_event=1, verbose=False)
#         bids_path = BIDSPath(subject=bdf.stem.split('_')[0],
#                              task="innerspeech",
#                              root=bids_root,
#                              datatype="eeg",
#                              suffix="eeg")
#         write_raw_bids(raw, bids_path, events_data=events, overwrite=True, verbose=False)

# if __name__ == "__main__":
#     import omegaconf, os
#     from omegaconf import OmegaConf
#     cfg = OmegaConf.load("configs/data.yaml")
#     os.makedirs(cfg["bids_root"], exist_ok=True)
#     if os.path.isdir(cfg["karaone_dir"]):
#         convert_karaone(cfg["karaone_dir"], cfg["bids_root"])
#     if os.path.isdir(cfg["inner_speech_dir"]):
#         convert_inner_speech(cfg["inner_speech_dir"], cfg["bids_root"])
#     print("BIDS conversion complete.")
