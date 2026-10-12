# src/dataio/events.py
from __future__ import annotations
import numpy as np
import mne

MIN_EVENTS_PER_RUN = 10  # adjust 5–20 if needed

def events_from_raw(raw: mne.io.BaseRaw, stim_channel: str = "Status"):
    """Try annotations first, then BioSemi 'Status' with initial_event=True."""
    events, event_id = None, None

    # 1) annotations → events
    try:
        events, event_id = mne.events_from_annotations(raw, verbose=False)
    except Exception:
        events, event_id = None, None

    # 2) fallback: stim parsing (handles initial non-zero value like 65536)
    if events is None or events.size == 0:
        if stim_channel in raw.ch_names:
            try:
                events = mne.find_events(raw, stim_channel=stim_channel,
                                         shortest_event=1, initial_event=True, verbose=False)
                uniq = np.unique(events[:, 2])
                event_id = {str(int(k)): int(k) for k in uniq}
            except Exception:
                events, event_id = np.empty((0, 3), dtype=int), {}

    if events is None:
        events = np.empty((0, 3), dtype=int)
        event_id = {}

    return events, event_id

def is_valid_run(events: np.ndarray) -> bool:
    return events.shape[0] >= MIN_EVENTS_PER_RUN
