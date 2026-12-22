"""Source-file identities."""

from pathlib import Path
from worldrep.common.io import sha256
from worldrep.common.paths import PACKAGE_ROOT


def source_hashes():
    return {
        path.relative_to(PACKAGE_ROOT).as_posix(): sha256(path)
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
    }


def source_digest_matches(recorded, module):
    return sha256(Path(module.__file__)) == recorded
