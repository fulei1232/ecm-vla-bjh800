"""Fetch and verify the official OpenPI π0.5 base training checkpoint."""

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import google_crc32c


PREFIX = 'checkpoints/pi05_base/'
LIST_URL = 'https://storage.googleapis.com/storage/v1/b/openpi-assets/o'


def valid(path, item):
    if not path.is_file() or path.stat().st_size != int(item['size']):
        return False
    with path.open('rb') as handle:
        if 'md5Hash' in item:
            digest = hashlib.file_digest(handle, 'md5').digest()
            expected = item['md5Hash']
        else:
            hash_crc = google_crc32c.Checksum()
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                hash_crc.update(chunk)
            digest = hash_crc.digest()
            expected = item['crc32c']
    return base64.b64encode(digest).decode('ascii') == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    dest = args.dest
    params = {'prefix': PREFIX}
    items = []
    while True:
        with urlopen(f'{LIST_URL}?{urlencode(params)}', timeout=30) as response:
            listing = json.load(response)
        items.extend(listing.get('items', []))
        if not (token := listing.get('nextPageToken')):
            break
        params['pageToken'] = token
    items = [item for item in items if not item['name'].endswith('/')]
    if not items or not any(item['name'] == PREFIX + 'params/_METADATA' for item in items):
        raise RuntimeError('Official checkpoint listing is incomplete')
    dest.mkdir(parents=True, exist_ok=True)
    needed = sum(int(item['size']) for item in items)
    if shutil.disk_usage(dest).free < needed:
        raise RuntimeError(f'Need {needed} bytes of free space')

    def fetch(item):
        relative = Path(item['name']).relative_to(PREFIX.rstrip('/'))
        if '..' in relative.parts:
            raise ValueError(f'Invalid object path: {relative}')
        path = dest / relative
        if valid(path, item):
            return
        if path.exists():
            raise RuntimeError(f'Existing object differs: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(path.name + '.part')
        if not staging.exists() or staging.stat().st_size < int(item['size']):
            subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '3',
                            '--connect-timeout', '15', '--speed-limit', '32768', '--speed-time', '90',
                            '--continue-at', '-', '--output', str(staging), item['mediaLink']], check=True)
        if not valid(staging, item):
            raise RuntimeError(f'Download checksum mismatch: {staging}')
        staging.rename(path)
        print(relative, item['size'], flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, items))
    manifest = {'origin': f'gs://openpi-assets/{PREFIX}', 'files': len(items), 'bytes': needed,
                'objects': [{key: item[key] for key in ('name', 'generation', 'size', 'md5Hash', 'crc32c')
                             if key in item} for item in items]}
    temporary = dest / 'download-manifest.json.part'
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(dest / 'download-manifest.json')
    print(f'Verified {len(items)} objects ({needed} bytes) in {dest}', flush=True)


if __name__ == '__main__':
    main()
