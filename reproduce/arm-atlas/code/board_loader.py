"""Check the two archived loader records or repeat the file-only parser test."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

from analyze import read
from board_data import PATHS

VERSIONS = {'m1': '1.2.0', 'pi4': '0.12.0-1'}


def archived(packed=False):
    prefix = 'packed' if packed else 'board'
    builds = [r for r in read('m1', prefix+'-routes.csv') if r['seed'] == '1']
    assert [r['path'] for r in builds] == (['packed'] if packed else list(PATHS))
    records = []
    for host, version in VERSIONS.items():
        rows = read(host, prefix+'-loader.csv')
        for row, build in zip(rows, builds, strict=True):
            assert row.pop('loader_version') == version
            assert row['idcode'] == '41113043'
            for key in ('path', 'seed', 'bit_bytes', 'bit_sha256'):
                assert row[key] == build[key]
            assert int(row['bit_bytes']) - int(row['payload_bytes']) == 28
            assert len(bytes.fromhex(row['payload_sha256'])) == 32
        records.append(rows)
    assert records[0] == records[1]
    return records[0]


def check_parser(probe, images, rows):
    for row in rows:
        bit = images / (row['path'] + '-1.bit')
        raw = bit.read_bytes()
        if len(raw) != int(row['bit_bytes']) or hashlib.sha256(raw).hexdigest() != row['bit_sha256']:
            raise ValueError(f'{bit.name} differs from the seed-1 build')
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run([probe.resolve(), bit.resolve()], cwd=work,
                                    check=True, stdout=subprocess.PIPE, text=True)
            ids = [s for s in result.stdout.splitlines() if s.startswith('idcode=')]
            payload = (Path(work) / 'payload.bin').read_bytes()
        if ids != ['idcode=' + row['idcode']]:
            raise ValueError(f'{bit.name} returned an unexpected device ID')
        if (len(payload) != int(row['payload_bytes']) or payload != raw[28:] or
                hashlib.sha256(payload).hexdigest() != row['payload_sha256']):
            raise ValueError(f'{bit.name} payload differs from the recorded bytes')
        print(bit.name, ids[0], len(payload), 'payload bytes verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, help='compiled board_loader.cpp executable')
    parser.add_argument('--images', type=Path, help='directory containing the selected seed-1 files')
    parser.add_argument('--packed', action='store_true', help='check the packed return image only')
    args = parser.parse_args()
    if bool(args.probe) != bool(args.images):
        parser.error('specify --probe and --images together')
    records = archived(args.packed)
    print(f'Matched both archived loader records to {len(records)} seed-1 build(s).')
    if args.probe:
        check_parser(args.probe, args.images, records)
