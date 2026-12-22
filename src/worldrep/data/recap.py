"""Recap caption columns in their source row order."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


CAPTION_KEYS = ("org_caption", "re_caption", "re_caption_condition_diverse_topk")
FORMAT = "worldrep-recap-arrow-v1"
BATCH_ROWS = 8192
MEMORY_LIMIT = 1024**3
BUFFER_BYTES = 4 * 1024**2


def _stat(path):
    value = path.stat()
    return dict(
        device=value.st_dev,
        inode=value.st_ino,
        bytes=value.st_size,
        mtime_ns=value.st_mtime_ns,
    )


def _digest(path):
    before = _stat(path)
    hasher = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        buffer = bytearray(BUFFER_BYTES)
        view = memoryview(buffer)
        while count := stream.readinto(buffer):
            hasher.update(view[:count])
    if _stat(path) != before:
        raise ValueError("Recap storage changed during validation: " + str(path))
    return hasher.hexdigest()


def _source(path, identity, recorded=None):
    before = _stat(path)
    if before["bytes"] != identity["bytes"]:
        raise ValueError("Recap source identity differs: " + path.name)
    if recorded != before and _digest(path) != identity["sha256"]:
        raise ValueError("Recap source identity differs: " + path.name)
    if _stat(path) != before:
        raise ValueError("Recap source changed during validation: " + path.name)
    return before


def _write_json(path, value):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _build(path, identity, destination):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = _source(path, identity)
    baseline = pa.total_allocated_bytes()
    parquet = pq.ParquetFile(path)
    schema = pa.schema(
        [parquet.schema_arrow.field(key) for key in CAPTION_KEYS],
        metadata=parquet.schema_arrow.metadata,
    )
    rows = 0
    ipc = destination / "captions.arrow"
    options = pa.ipc.IpcWriteOptions(compression=None, use_threads=False)
    with pa.OSFile(str(ipc), "wb") as sink:
        with pa.ipc.new_file(sink, schema, options=options) as writer:
            for batch in parquet.iter_batches(
                batch_size=BATCH_ROWS, columns=list(CAPTION_KEYS), use_threads=False
            ):
                batch = batch.select(list(CAPTION_KEYS))
                if (
                    batch.nbytes > MEMORY_LIMIT
                    or pa.total_allocated_bytes() - baseline > MEMORY_LIMIT
                ):
                    raise MemoryError(
                        "Recap caption conversion exceeded its 1 GiB Arrow allocation budget"
                    )
                if not batch.schema.equals(schema, check_metadata=True):
                    batch = pa.RecordBatch.from_arrays(
                        list(batch.columns), schema=schema
                    )
                writer.write_batch(batch)
                rows += batch.num_rows
                del batch
    if rows != parquet.metadata.num_rows or _stat(path) != source:
        raise ValueError("Recap rows or source identity changed during conversion")
    with ipc.open("r+b") as stream:
        os.fsync(stream.fileno())
    _write_json(
        destination / "metadata.json",
        dict(
            format=FORMAT,
            source=dict(bytes=identity["bytes"], sha256=identity["sha256"]),
            source_stat=source,
            columns=list(CAPTION_KEYS),
            rows=rows,
            ipc_bytes=ipc.stat().st_size,
            ipc_sha256=_digest(ipc),
            pyarrow=pa.__version__,
        ),
    )


def _open(path, identity, directory):
    import pyarrow as pa

    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if (
        metadata["format"] != FORMAT
        or metadata["columns"] != list(CAPTION_KEYS)
        or metadata["source"]
        != dict(bytes=identity["bytes"], sha256=identity["sha256"])
    ):
        raise ValueError("Recap cache source binding differs: " + str(directory))
    _source(path, identity, metadata["source_stat"])
    ipc = directory / "captions.arrow"
    if (
        ipc.stat().st_size != metadata["ipc_bytes"]
        or _digest(ipc) != metadata["ipc_sha256"]
    ):
        raise ValueError("Recap IPC cache is damaged: " + str(directory))

    with pa.memory_map(str(ipc), "r") as mapping:
        table = pa.ipc.open_file(mapping).read_all()
    if table.column_names != list(CAPTION_KEYS) or table.num_rows != metadata["rows"]:
        raise ValueError("Recap IPC rows or columns differ: " + str(directory))
    return table


@contextmanager
def _lock(path, ready, failed, timeout=300):
    deadline = time.monotonic() + timeout
    while True:
        if failed.exists():
            raise RuntimeError(
                "An earlier Recap cache conversion failed: " + str(failed)
            )
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if ready.exists():
                yield False
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Recap cache lock is still held: " + str(path))
            time.sleep(0.1)
    succeeded = False
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(str(os.getpid()) + "\n")
        yield True
        succeeded = True
    finally:
        if succeeded:
            path.unlink(missing_ok=True)


def _table(path, identity, cache):
    key = hashlib.sha256(
        json.dumps(
            dict(format=FORMAT, sha256=identity["sha256"], columns=list(CAPTION_KEYS)),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    ready = cache / key
    if ready.exists():
        return _open(path, identity, ready)
    failed = cache / (key + ".failed.json")
    with _lock(cache / (key + ".lock"), ready, failed) as owner:
        if ready.exists():
            return _open(path, identity, ready)
        if not owner:
            raise RuntimeError("The completed Recap cache disappeared")
        temporary = Path(tempfile.mkdtemp(prefix="." + key + ".partial-", dir=cache))
        try:
            _build(path, identity, temporary)
            os.rename(temporary, ready)
        except Exception as error:
            _write_json(
                failed,
                dict(error=type(error).__name__ + ": " + str(error), source=path.name),
            )
            raise
        finally:
            for name in ("captions.arrow", "metadata.json"):
                (temporary / name).unlink(missing_ok=True)
            if temporary.exists():
                temporary.rmdir()
    return _open(path, identity, ready)


def mapped_columns(files, keys, *, cache_root, manifest_path=None):
    """Read caption columns as source-bound memory-mapped Arrow arrays."""
    import pyarrow as pa

    keys = tuple(keys)
    if not keys or any(key not in CAPTION_KEYS for key in keys):
        raise ValueError(
            "The mapped Recap reader accepts the three original caption columns or their subsets"
        )
    manifest_path = Path(
        manifest_path or Path(__file__).resolve().parents[3] / "configs/data/recap.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "worldrep.recap-content-v1":
        raise ValueError("Require the original Recap content manifest")
    identities = {row["name"]: row for row in manifest["files"]}
    if len(identities) != len(manifest["files"]):
        raise ValueError("The Recap content manifest contains duplicate shard names")
    cache = Path(cache_root).resolve()
    if "transfer" in {part.lower() for part in cache.parts}:
        raise ValueError("Recap runtime caches must stay outside transfer directories")
    cache.mkdir(parents=True, exist_ok=True)
    tables = []
    for path in files:
        logical = Path(path)
        if logical.name not in identities:
            raise ValueError(
                "The selected Recap shard is not registered: " + logical.name
            )
        tables.append(
            _table(logical.resolve(strict=True), identities[logical.name], cache)
        )
    if not tables:
        raise ValueError("The selected Recap file shard is empty")
    return pa.concat_tables(tables).select(list(keys)).columns
