#!/usr/bin/env python3
"""Download NASA-linked C-MAPSS archive; extract only the three selected text members."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

NASA_PAGE = 'https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/'
DEFAULT_URL = 'https://data.nasa.gov/docs/legacy/CMAPSSData.zip'
KNOWN_ARCHIVE_SHA256 = '74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f'
MAX_BYTES = 150_000_000


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--url', default=None, help='HTTPS C-MAPSS ZIP; defaults to NASA-linked public archive')
    source.add_argument('--archive', type=Path, help='Existing downloaded ZIP; records local import provenance')
    parser.add_argument('--output', type=Path, default=Path('data/cmapss'))
    parser.add_argument('--sha256', help='Optional expected archive SHA-256; aborts on mismatch')
    parser.add_argument('--subset', choices=['FD001', 'FD002'], default='FD001')
    args = parser.parse_args()
    members = {f'{kind}_{args.subset}.txt' for kind in ('train', 'test', 'RUL')}
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be empty; datasets are never silently overwritten')
    url = args.url or DEFAULT_URL
    if args.archive is None and urlparse(url).scheme != 'https':
        parser.error('Only HTTPS downloads are accepted')
    with tempfile.TemporaryDirectory(prefix='cmapss-import-') as temporary:
        staging = Path(temporary)
        archive = staging / 'cmapss.zip'
        if args.archive:
            if args.archive.stat().st_size > MAX_BYTES:
                raise SystemExit('Archive exceeds size limit')
            shutil.copyfile(args.archive, archive)
        else:
            size = 0
            with urlopen(url, timeout=60) as response, archive.open('wb') as target:
                if urlparse(response.url).scheme != 'https':
                    raise SystemExit('Refusing a non-HTTPS redirect')
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise SystemExit('Archive exceeds size limit')
                    target.write(chunk)
        archive_hash = digest(archive)
        expected_hash = args.sha256 or (KNOWN_ARCHIVE_SHA256 if not args.archive and url == DEFAULT_URL else None)
        if expected_hash and archive_hash.lower() != expected_hash.lower():
            raise SystemExit('Archive SHA-256 does not match expected value')
        extracted = staging / 'extracted'
        extracted.mkdir()
        found = set()
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                name = Path(info.filename).name
                if name not in members:
                    continue
                if name in found:
                    raise SystemExit(f'Duplicate archive member: {name}')
                if info.file_size > 60_000_000 or info.is_dir():
                    raise SystemExit(f'Unexpected member size/type: {name}')
                # Never extract member paths, links, or permissions; copy bytes into fixed basenames.
                with zipped.open(info) as source_file, (extracted / name).open('wb') as destination:
                    shutil.copyfileobj(source_file, destination)
                found.add(name)
        if found != members:
            raise SystemExit(f'Missing {args.subset} members: {sorted(members - found)}')
        manifest = {
            'dataset': f'NASA C-MAPSS {args.subset}' if archive_hash == KNOWN_ARCHIVE_SHA256 else 'Unverified C-MAPSS-format data',
            'source_kind': 'nasa_cmapss' if archive_hash == KNOWN_ARCHIVE_SHA256 else 'custom',
            'synthetic_fixture': False,
            'simulated': True,
            'source_url': url if not args.archive else None,
            'source_page': NASA_PAGE if archive_hash == KNOWN_ARCHIVE_SHA256 else None,
            'import_method': 'local_archive' if args.archive else 'https_download',
            'archive_sha256': archive_hash,
            'imported_at': datetime.now(timezone.utc).isoformat(),
            'citation': 'A. Saxena and K. Goebel (2008), Turbofan Engine Degradation Simulation Data Set, NASA Ames Prognostics Data Repository.' if archive_hash == KNOWN_ARCHIVE_SHA256 else None,
            'files': {name: {'sha256': digest(extracted / name), 'bytes': (extracted / name).stat().st_size} for name in sorted(members)},
            'note': 'Simulated replay. Only a matching archive checksum establishes NASA provenance.',
        }
        args.output.mkdir(parents=True, exist_ok=True)
        for name in members:
            shutil.copyfile(extracted / name, args.output / name)
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
