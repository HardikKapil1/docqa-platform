"""Download the English FastAPI docs (a pinned release) into evals/corpus/fastapi/.

    python -m evals.fetch_fastapi_docs

The version is pinned because golden queries quote exact phrases from the docs:
if the docs changed underneath them, the eval would break for reasons that have
nothing to do with retrieval. The files are not committed; this script
recreates them. FastAPI is MIT licensed.
"""

import http.client
import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

VERSION = "0.167.0"
URL = f"https://codeload.github.com/fastapi/fastapi/tar.gz/refs/tags/{VERSION}"
DOCS_PREFIX = "docs/en/docs/"
SKIP = {"release-notes.md"}  # a 750 KB changelog: half the corpus, and mostly noise for Q&A

OUT = Path(__file__).parent / "corpus" / "fastapi"


def download(url: str, attempts: int = 3) -> bytes:
    # GitHub sometimes drops the connection mid-download, so retry a few times.
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except (OSError, http.client.HTTPException) as exc:  # timeouts/URLError, IncompleteRead
            if attempt == attempts:
                raise
            print(f"download failed ({exc!r}), retrying")
    raise AssertionError("unreachable")


def main() -> None:
    archive = download(URL)
    if OUT.exists():
        shutil.rmtree(OUT)
    count = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            # Paths in the archive look like "fastapi-0.167.0/docs/en/docs/tutorial/body.md".
            _, _, path = member.name.partition("/")
            if not (member.isfile() and path.startswith(DOCS_PREFIX) and path.endswith(".md")):
                continue
            relative = path.removeprefix(DOCS_PREFIX)
            if relative in SKIP:
                continue
            target = OUT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())
            count += 1
    print(f"wrote {count} files to {OUT}")


if __name__ == "__main__":
    main()
