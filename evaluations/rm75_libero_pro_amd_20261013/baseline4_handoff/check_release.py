"""Standard-library-only release inventory verification; no GPU or network."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / 'RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        path = root / name
        if not path.is_file():
            raise RuntimeError('Missing release file: ' + name)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('Release file changed: ' + name)
    print(json.dumps({'status': 'RELEASE_HASHES_PASS', 'files_verified': len(manifest['files']),
                      'gpu_tested': False, 'model_loaded': False}))


if __name__ == '__main__':
    main()
