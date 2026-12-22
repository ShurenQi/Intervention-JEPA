"""Multi-view LeJEPA samples and matched intervention endpoints."""

from dataclasses import dataclass, replace, fields, is_dataclass
import hashlib
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, BatchSampler
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from worldrep.data.controlled.dataset import ControlledImageNet
from worldrep.data.controlled.dataset import collate_worlds
from worldrep.common.paths import local_path
from worldrep.data.controlled.loader import loader_options
from worldrep.data.controlled.loader import configure_cpu_affinity
from worldrep.data.controlled.loader import SkippingBatches
from worldrep.data.controlled.loader import LimitedBatches


@dataclass
class Originals:
    image_ids: tuple
    indices: tuple
    split: str

    def to(self, *args, **kwargs):
        return self


def _pin_shared(value, tensors):
    if isinstance(value, torch.Tensor):
        if id(value) not in tensors:
            tensors[id(value)] = value.pin_memory()
        return tensors[id(value)]
    if is_dataclass(value):
        return replace(
            value,
            **{
                f.name: _pin_shared(getattr(value, f.name), tensors)
                for f in fields(value)
                if f.init
            },
        )
    if isinstance(value, tuple):
        return tuple(_pin_shared(v, tensors) for v in value)
    return value


@dataclass
class PostBatch:
    views: tuple
    world: object
    extra_worlds: tuple = ()

    @property
    def worlds(self):
        return (self.world,) + self.extra_worlds

    def to(self, device, non_blocking=False):

        world = (
            self.world
            if self.extra_worlds
            else self.world.to(device, non_blocking=non_blocking)
        )
        return PostBatch(
            tuple(x.to(device, non_blocking=non_blocking) for x in self.views),
            world,
            self.extra_worlds,
        )

    def pin_memory(self):

        tensors = {}
        return PostBatch(
            _pin_shared(self.views, tensors),
            _pin_shared(self.world, tensors),
            _pin_shared(self.extra_worlds, tensors),
        )


def collate_post(samples):
    views, worlds = zip(*samples)
    views = tuple(torch.stack(xs) for xs in zip(*views))
    if isinstance(worlds[0], Originals):
        if len({w.split for w in worlds}) != 1:
            raise ValueError("Original metadata mixes partitions")
        return PostBatch(
            views,
            Originals(
                sum((w.image_ids for w in worlds), ()),
                sum((w.indices for w in worlds), ()),
                worlds[0].split,
            ),
        )
    if not isinstance(worlds[0], tuple):
        return PostBatch(views, collate_worlds(worlds))
    count = len(worlds[0])
    if any(len(group) != count for group in worlds):
        raise ValueError("Every original must have the same intervention coverage")
    groups = []
    for slot, values in enumerate(zip(*worlds)):
        world = collate_worlds(values)
        if slot % 4:

            shared = groups[slot - slot % 4]
            world = replace(
                world,
                o0=shared.o0,
                oa=shared.oa,
                outcome0=shared.outcome0,
                action_query=shared.action_query,
            )
        groups.append(world)
    return PostBatch(views, groups[0], tuple(groups[1:]))


def view_transform(size, scale):
    return T.Compose(
        [
            T.RandomResizedCrop(
                size, scale=tuple(scale), interpolation=InterpolationMode.BICUBIC
            ),
            T.RandomHorizontalFlip(0.5),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            T.RandomGrayscale(0.2),
            T.RandomApply([T.GaussianBlur(23, (0.1, 2.0))], p=0.5),
            T.RandomSolarize(128, p=0.2),
            T.ToTensor(),
        ]
    )


class LeJEPAData(Dataset):
    def __init__(self, cfg, split):
        self.cfg = cfg
        self.worlds = ControlledImageNet(cfg, split)
        self.contexts = (
            cfg["data"].get("intervention_contexts", 0) if split == "train" else 0
        )
        if not isinstance(self.contexts, int) or self.contexts < 0:
            raise ValueError("intervention_contexts must be a nonnegative integer")

        v = cfg["views"]
        self.transforms = [view_transform(224, (0.3, 1.0))] * v["global"] + [
            view_transform(v["local_size"], (0.05, 0.3))
        ] * v["local"]

    def __len__(self):
        return len(self.worlds)

    def set_epoch(self, epoch):
        self.worlds.set_epoch(epoch)

    def random_views(self, index):
        record = self.worlds.records[index]
        text = f"{self.cfg['seed']}:{record['id']}:{self.worlds.epoch}:lejepa-views-v1"
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) % (2**63 - 1)
        with Image.open(local_path(record["image"])) as opened:
            image = opened.convert("RGB")

            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                views = tuple(transform(image) for transform in self.transforms)
        return views

    def __getitem__(self, index):
        views = self.random_views(index)
        worlds = (
            self.worlds.make_many(index, self.contexts)
            if self.contexts
            else self.worlds.make(index)
        )
        return views, worlds


class ZeroOrderData(LeJEPAData):
    """LeJEPA view samples with relation endpoints omitted."""

    def __getitem__(self, index):
        record = self.worlds.records[index]
        return self.random_views(index), Originals(
            (record["id"],), (index,), self.worlds.split
        )


def materialize_observations(batch, dataset):
    if not isinstance(batch.world, Originals):
        return batch

    previous_threads = torch.get_num_threads()
    options = dataset.cfg["train"]
    render_threads = (
        options.get("worker_threads", 4)
        if options.get("workers", 0)
        else previous_threads
    )
    if render_threads != previous_threads:
        torch.set_num_threads(render_threads)
    try:
        samples = []
        for row, index in enumerate(batch.world.indices):
            worlds = (
                dataset.worlds.make_many(index, dataset.contexts)
                if dataset.contexts
                else dataset.worlds.make(index)
            )
            samples.append((tuple(v[row] for v in batch.views), worlds))
        return collate_post(samples)
    finally:
        if render_threads != previous_threads:
            torch.set_num_threads(previous_threads)


def training_loader(
    dataset, cfg, device, epoch, start=0, *, rank=0, world_size=1, max_batches=None
):
    configure_cpu_affinity(cfg)
    options = loader_options(cfg, device)
    options["collate_fn"] = collate_post
    generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
    options["generator"] = generator
    sampler = RandomSampler(dataset, generator=generator)
    batches = BatchSampler(sampler, cfg["train"]["batch_size"], drop_last=True)
    selected = SkippingBatches(batches, start)
    if world_size > 1:
        from worldrep.common.partition import ShardedBatches

        selected = ShardedBatches(selected, rank, world_size)
    if max_batches is not None:
        selected = LimitedBatches(selected, max_batches)
        if options["num_workers"]:
            options["persistent_workers"] = False
    return DataLoader(dataset, batch_sampler=selected, **options)
