import numpy as np

def epochs_to_arrays(epochs_by_sub, domain_by_sub=None):
    Xs, ys, subj_ids, domain_ids = [], [], [], []
    for i, (sub_key, epochs) in enumerate(epochs_by_sub.items()):
        X = epochs.get_data()              # [n, ch, t]
        y = epochs.events[:, 2]
        Xs.append(X); ys.append(y)
        subj_ids.append(np.full_like(y, i))
        if domain_by_sub is not None:
            domain_ids.append(np.full_like(y, list(set(domain_by_sub.values())).index(domain_by_sub[sub_key])))
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    subjects = np.concatenate(subj_ids, axis=0)
    domains = np.concatenate(domain_ids, axis=0) if domain_by_sub is not None else None
    return X, y, subjects, domains