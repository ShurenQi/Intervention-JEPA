"""Deterministic batch partitioning."""


def partition(n, worker, workers):
    if not isinstance(n, int) or n < 0 or not 0 <= worker < workers:
        raise ValueError("Invalid partition size or worker index")
    q, remainder = divmod(n, workers)
    start = worker * q + min(worker, remainder)
    return slice(start, start + q + int(worker < remainder))


class ShardedBatches:
    """Partition shuffled global batches across ranks without padding."""

    def __init__(self, batches, worker, workers):
        self.batches, self.worker, self.workers = batches, worker, workers

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        for batch in self.batches:
            selected = batch[partition(len(batch), self.worker, self.workers)]
            if not selected:
                raise ValueError("Global batch must give every DDP rank an original")
            yield selected
