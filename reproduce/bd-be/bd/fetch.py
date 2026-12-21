"""Fetch the pinned Base checkpoint for an isolated BD/BE work directory."""
import argparse
import json
from pathlib import Path
import subprocess
from inputs import FILES, verify

CASES = {m['tag']: m for m in json.loads(Path(__file__).with_name('models.json').read_text())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=CASES)
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    ident = Path('case.txt')
    if ident.exists() and ident.read_text().strip() != args.case:
        raise ValueError('use a separate work directory for each checkpoint')
    ident.write_text(args.case + '\n')
    root = Path('original')
    root.mkdir(exist_ok=True)
    spec = CASES[args.case]
    base = 'https://huggingface.co/{model}/resolve/{revision}/'.format(**spec)
    files = {**spec['files'], **{n: (None, FILES[n]) for n in ('tokenizer.json', 'tokenizer_config.json')}}
    for name in sorted(files, key=lambda n: n.endswith('.safetensors')):
        if args.metadata_only and name.endswith('.safetensors'):
            continue
        size, digest = files[name]
        path = root / name
        temp = path.with_suffix(path.suffix + '.part')
        if not path.exists():
            if size is None or not temp.exists() or temp.stat().st_size != size:
                subprocess.run(['curl', '-fsSL', '--retry', '4', '--max-time', '3600',
                                '-C', '-', '-o', str(temp), base + name], check=True)
            verify(temp, digest)
            temp.replace(path)
        else:
            verify(path, digest)
        if size is not None and path.stat().st_size != size:
            raise ValueError(name)
        print('verified', name, path.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
