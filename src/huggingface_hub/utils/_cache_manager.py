# coding=utf-8
# Copyright 2022-present, the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contains utilities to manage the HF cache directory."""

import os
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Literal, Optional, Set, Union

from huggingface_hub.errors import CacheNotFound, CorruptedCacheException

from ..commands._cli_utils import tabulate
from ..constants import HF_HUB_CACHE
from . import logging


logger = logging.get_logger(__name__)

REPO_TYPE_T = Literal["model", "dataset", "space"]

# List of OS-created helper files that need to be ignored
FILES_TO_IGNORE = [".DS_Store"]

# ... [all dataclasses unchanged, omitted for brevity] ...
# (Keep all your @dataclass definitions unchanged)


def scan_cache_dir(
    cache_dirs: Optional[Union[str, Path, List[Union[str, Path]]]] = None,
) -> HFCacheInfo:
    """Scan one or more HF cache-systems and return a [`~HFCacheInfo`] structure.

    You can pass a single directory (as before), or a list of directories. All valid
    repos found will be merged. This allows you to include custom cache dirs such as
    for LM Studio or other tools.

    Args:
        cache_dirs (`str`, `Path`, or `List[Union[str, Path]]`, `optional`):
            One or more cache directories to scan. Defaults to the default HF cache dir.

    <Tip warning={true}>

    Raises:

        `CacheNotFound`
          If none of the cache directories exist.

        [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
          If any cache directory is a file, instead of a directory.

    </Tip>

    Returns: a [`~HFCacheInfo`] object.
    """
    if cache_dirs is None:
        cache_dirs = [HF_HUB_CACHE]
    elif isinstance(cache_dirs, (str, Path)):
        cache_dirs = [cache_dirs]

    all_repos: Dict[Path, CachedRepoInfo] = {}
    warnings: List[CorruptedCacheException] = []
    found_at_least_one = False

    for cache_dir in cache_dirs:
        cache_dir = Path(cache_dir).expanduser().resolve()
        if not cache_dir.exists():
            logger.warning(f"Cache directory not found: {cache_dir}. Skipping.")
            continue
        found_at_least_one = True
        if cache_dir.is_file():
            raise ValueError(
                f"Scan cache expects a directory but found a file: {cache_dir}. " +
                "Please use a cache_dir argument or set HF_HUB_CACHE env variable."
            )
        for repo_path in cache_dir.iterdir():
            if repo_path.name == ".locks":  # skip './.locks/' folder
                continue
            try:
                repo_info = _scan_cached_repo(repo_path)
                # Use the full repo_path as unique key
                all_repos[repo_info.repo_path] = repo_info
            except CorruptedCacheException as e:
                warnings.append(e)

    if not found_at_least_one:
        raise CacheNotFound(
            f"None of the specified cache directories exist: {cache_dirs}. " +
            "Please use valid cache_dir argument(s) or set HF_HUB_CACHE environment variable.",
            cache_dir=None,
        )

    repos = set(all_repos.values())
    return HFCacheInfo(
        repos=frozenset(repos),
        size_on_disk=sum(repo.size_on_disk for repo in repos),
        warnings=warnings,
    )

# ... rest of your file (all helpers, _scan_cached_repo, etc) remains unchanged ...