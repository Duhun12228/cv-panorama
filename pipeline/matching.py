import numpy as np


def pairwise_distances(da, db):
    d2 = (da ** 2).sum(1)[:, None] + (db ** 2).sum(1)[None, :] - 2.0 * da @ db.T
    return np.sqrt(np.maximum(d2, 0.0))


def match_descriptors(da, db, ratio=0.75):
    if len(da) == 0 or len(db) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    d = pairwise_distances(da, db)
    nn = np.argsort(d, axis=1)[:, :2]
    i = np.arange(len(da))
    d1 = d[i, nn[:, 0]]
    d2 = d[i, nn[:, 1]]
    keep = np.ones(len(da), bool) if ratio is None else d1 < ratio * d2
    return np.column_stack([i[keep], nn[keep, 0]]), d1[keep]
