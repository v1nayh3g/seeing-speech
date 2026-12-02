"""Five ways to choose which k frames an expert should annotate.

Every strategy gets the same inputs and returns k indices into the unlabelled pool:
    emb      (N, D)  one feature vector per frame from the pretrained model's encoder
    entropy  (N,)    how unsure the pretrained model is about each frame
    order    (N,)    position of each frame in time (videos played back to back)
"""
import numpy as np
from sklearn.cluster import KMeans


def random(k, rng, emb, **_):
    """Baseline: what you'd do without thinking about it."""
    return rng.choice(len(emb), size=k, replace=False)


def evenly_spaced(k, order, **_):
    """What a careful human might do: spread the labels evenly through the recordings."""
    ranked = np.argsort(order)
    centres = ((np.arange(k) + 0.5) * len(ranked) / k).astype(int)  # middle of k equal slices
    return ranked[centres]


def uncertain(k, entropy, **_):
    """Label the frames the model is least sure about."""
    return np.argsort(-entropy)[:k]


def diverse(k, emb, **_):
    """Core-set / k-center greedy: keep adding the frame farthest from everything chosen so far.
    Covers the extremes of the data, but at tiny budgets it tends to pick outliers."""
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    chosen = [int(np.argmin(np.linalg.norm(x - x.mean(0), axis=1)))]  # start from the most central frame
    dist = np.linalg.norm(x - x[chosen[0]], axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(x - x[nxt], axis=1))
    return np.array(chosen)


def typical(k, emb, rng, n_neighbours=20, **_):
    """TypiClust (Hacohen et al., ICML 2022): split the frames into k clusters, then label the most
    *typical* frame of each, i.e. the one sitting in the densest spot (closest to its 20 nearest neighbours).
    Designed for tiny budgets: it covers the data like core-set but avoids outliers."""
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    labels = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1 << 31))).fit_predict(x)
    picks = []
    for c in range(k):
        members = np.flatnonzero(labels == c)
        xm = x[members]
        d = np.sqrt(np.clip(2 - 2 * xm @ xm.T, 0, None))  # pairwise distances of unit vectors
        nn = np.sort(d, axis=1)[:, 1:min(n_neighbours, len(members) - 1) + 1]  # skip distance to itself
        typicality = 1 / (nn.mean(axis=1) + 1e-8) if nn.size else np.ones(len(members))
        picks.append(int(members[np.argmax(typicality)]))
    return np.array(picks)


STRATEGIES = {
    "Random": random,
    "Evenly spaced": evenly_spaced,
    "Most uncertain": uncertain,
    "Most diverse (core-set)": diverse,
    "Most typical (TypiClust)": typical,
}
