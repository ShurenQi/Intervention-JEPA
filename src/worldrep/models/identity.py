"""Pinned public models, tokenizers and benchmark inputs."""

from contextlib import contextmanager
from functools import cache
from worldrep.common.runtime import offline_mode

BERT_TOKENIZER = "bert-base-uncased"
WIT_DATASET = "minhuh/prh"
WIT_REVISION = "0220f2b7b28bacc1f7034f358e46e39bd9078a03"
PUBLIC_MODELS = {
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "clip": "openai/clip-vit-base-patch32",
    "qwen": "Qwen/Qwen3-8B",
    "qwen_embedding": "Qwen/Qwen3-Embedding-8B",
}

MODEL_REVISIONS = {
    BERT_TOKENIZER: "86b5e0934494bd15c9632b12f734a8a67f723594",
    PUBLIC_MODELS["mpnet"]: "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    PUBLIC_MODELS["clip"]: "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    PUBLIC_MODELS["qwen"]: "b968826d9c46dd6066d109eabc6255188de91218",
    PUBLIC_MODELS["qwen_embedding"]: "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
}


def loading_options(value):
    """Resolve public model identifiers to their fixed revisions."""
    options = dict(local_files_only=offline_mode())
    if str(value) in MODEL_REVISIONS:
        options["revision"] = MODEL_REVISIONS[str(value)]
    return options


def bert_snapshot():
    """Resolve the pinned BERT configuration and tokenizer snapshot."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=BERT_TOKENIZER,
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "special_tokens_map.json",
        ],
        **loading_options(BERT_TOKENIZER),
    )


@cache
def _tokenizer(location, revision, local_files_only):
    from transformers import AutoTokenizer

    options = dict(local_files_only=local_files_only)
    if revision is not None:
        options["revision"] = revision
    return AutoTokenizer.from_pretrained(location, **options)


def tokenizer(name=BERT_TOKENIZER):
    options = loading_options(name)
    return _tokenizer(str(name), options.get("revision"), options["local_files_only"])


def wit1024():
    import datasets

    return datasets.load_dataset(WIT_DATASET, revision=WIT_REVISION, split="train")


@contextmanager
def pinned_dependencies(models, data):
    """Bind pinned model, tokenizer and benchmark inputs for PRH."""
    previous_name, previous_tokenizer = models.TOKENIZER, models.tokenizer
    previous_data_name = data.TOKENIZER
    previous_wit = data.wit1024
    models.TOKENIZER, models.tokenizer = bert_snapshot(), tokenizer
    data.TOKENIZER = models.TOKENIZER
    data.wit1024 = wit1024
    try:
        yield
    finally:
        models.TOKENIZER, models.tokenizer = previous_name, previous_tokenizer
        data.TOKENIZER = previous_data_name
        data.wit1024 = previous_wit
