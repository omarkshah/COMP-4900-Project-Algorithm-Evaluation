import math
import random

class CVM:

    def __init__(self, epsilon, delta, stream_size, seed=None):

        if not 0 < epsilon < 1:
            raise ValueError("epsilon must be between 0 and 1")

        if not 0 < delta < 1:
            raise ValueError("delta must be between 0 and 1")

        if stream_size <= 0:
            raise ValueError("stream_size must be positive")

        self.epsilon = epsilon
        self.delta = delta
        self.stream_size = stream_size

        self.sample = set()
        self.p = 1.0

        self.threshold = math.ceil( (12.0 / (epsilon**2)) * math.log(8.0 * (stream_size/delta)))

        self.rng = random.Random(seed)

        self.failed = False

    def process_element(self, element):

        if self.failed:
            return

        # Remove element if already in the set
        if element in self.sample:
            self.sample.remove(element)

        # Add element with sampling probability p
        if self.rng.random() < self.p:
            self.sample.add(element)

        # Downsample if the sample size exceeds the threshold
        if len(self.sample) >= self.threshold:
            self.p /= 2.0
            self.sample = {e for e in self.sample if self.rng.random() < 0.5}      

            if len(self.sample) >= self.threshold:
                self.failed = True

    def calculate_estimate(self):
        if self.failed:
            return None
        return len(self.sample) / self.p
