"""Episode-local exact-input memoization for the frozen stateless argmax service.

Insertion order is significant because it affects the model prompt. Exceptions
are never cached. Historical latency is retained only as the controller's
logical duration; it is not added to measured wall or model API time.
"""
import copy
import hashlib
import json
import time


class ExactQueryCache:
    def __init__(self, call):
        self.call = call
        self.entries = {}
        self.hits = 0
        self.misses = 0
        self.reused_seconds = 0.
        self.last = None

    def __call__(self, model, state, questions, timeout=60):
        key = json.dumps([model, state, questions], ensure_ascii=False, allow_nan=False)
        digest = hashlib.sha256(key.encode()).hexdigest()
        if key in self.entries:
            response, seconds = self.entries[key]
            self.hits += 1
            self.reused_seconds += seconds
            self.last = {'cache_hit': True, 'query_sha256': digest,
                         'original_http_seconds': seconds}
            return copy.deepcopy(response)
        began = time.monotonic()
        response = self.call(model, state, questions, timeout=timeout)
        seconds = time.monotonic() - began
        self.entries[key] = (copy.deepcopy(response), seconds)
        self.misses += 1
        self.last = {'cache_hit': False, 'query_sha256': digest,
                     'original_http_seconds': seconds}
        return response

    def summary(self):
        return {'logical_requests': self.hits + self.misses,
                'http_requests': self.misses, 'cache_hits': self.hits,
                'unique_queries': len(self.entries),
                'reused_duration_seconds': self.reused_seconds,
                'scope': 'one_episode_exact_ordered_model_state_questions'}
