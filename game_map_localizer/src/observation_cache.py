"""Request-scoped reuse of template-independent screenshot preprocessing.

No global frame cache: the caller creates one instance per catalog search.
Content/config fingerprints prevent stale reuse even if an array is mutated.
Copies on retrieval isolate the existing mutable segmentation API per map.
"""
import copy
import hashlib
import json

import numpy as np


class ObservationCache:
    def __init__(self, *, shared_anchor=False):
        self.key = None
        self.state = None
        self.hits = 0
        self.misses = 0
        self.match_mask_cache = {}
        # Only the single-G entrance-anchored search opts into sharing arrays.
        self.shared_anchor = shared_anchor
        self.geometry = None
        self.component_counts = {}

    @staticmethod
    def fingerprint(image, cfg):
        digest = hashlib.blake2b(digest_size=20)
        digest.update(np.ascontiguousarray(image).data)
        digest.update(str((image.shape, image.dtype.str)).encode())
        digest.update(json.dumps(cfg,sort_keys=True,default=str).encode())
        return digest.digest()

    def get(self, key):
        if self.key == key and self.state is not None:
            self.hits += 1
            return self.state if self.shared_anchor else copy.deepcopy(self.state)
        self.misses += 1
        return None

    def put(self, key, state):
        self.key = key
        self.geometry = None
        self.component_counts.clear()
        self.match_mask_cache.clear()
        self.state = state if self.shared_anchor else copy.deepcopy(state)
