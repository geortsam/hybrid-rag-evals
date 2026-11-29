"""Guards on deployment config that would otherwise drift silently."""

import re

import yaml

from tests.conftest import REPO_ROOT
from tests.pg.conftest import PINNED_IMAGE


def test_database_image_is_pinned_by_digest_and_matches_the_tests() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    image = compose["services"]["db"]["image"]
    default = re.fullmatch(r"\$\{PARADEDB_IMAGE:-(?P<img>[^}]+)\}", image)
    assert default, image
    assert default["img"] == PINNED_IMAGE
    assert re.search(r"@sha256:[0-9a-f]{64}$", PINNED_IMAGE), "pin the digest, not just a tag"
    assert ":latest" not in PINNED_IMAGE
