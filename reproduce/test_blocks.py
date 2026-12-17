"""Run python3 reproduce/test_blocks.py to test the release build without model files."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import zlib


# Both signed zeros, reduced blocks with zero or 32 sevens, full blocks with
# zero or 31 high codes, all nibble values and two literal scale bytes.
CODES = (b"\x80" * 16 + b"\xf7" * 16 + b"\x13" * 16 + b"\x61" + b"\xfe" * 15
         + bytes(range(0, 256, 17)) + b"\x08" * 16)
SCALES = bytes([120, 120, 121, 121, 0, 255])
RAW = CODES * 128 + SCALES * 128


def crc(data):
    return struct.pack("<I", zlib.crc32(data))


class BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "blocks"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-DNDEBUG",
                        Path(__file__).with_name("blocks.cpp"), "-o", cls.exe], check=True)

    def cli(self, data, *args, reject=False):
        result = subprocess.run([self.exe, *args], input=data, capture_output=True, timeout=10)
        if reject:
            self.assertGreater(result.returncode, 0, args)
            self.assertEqual(result.stdout, b"")
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_v1(self):
        packet = self.cli(RAW, "pack")
        self.assertEqual(packet[:9], struct.pack("<4sBI", b"TAB1", 2, len(RAW) // 17))
        self.assertEqual(packet[-8:], crc(RAW) + crc(packet[:-4]))
        self.assertEqual(self.cli(packet, "unpack"), RAW)
        self.assertEqual(hashlib.sha256(packet).hexdigest(),
                         "a9d44f54100d701851093d774229995638e6f3a9357a61ac89b49dc39d82e63a")

    def test_modes_and_external_calibration(self):
        path = self.exe.with_suffix(".raw")
        for mode in range(3):
            with self.subTest(mode=mode):
                path.write_bytes(CODES + SCALES)
                packet = self.cli(RAW, "pack", str(mode), path)
                path.unlink()
                self.assertEqual(packet[4], mode)
                self.assertEqual(self.cli(packet, "unpack"), RAW)

    def test_raw_fallback(self):
        raw = bytes(range(17))
        packet = self.cli(raw, "pack")
        self.assertEqual(packet[4], 3)
        self.assertEqual(self.cli(packet, "unpack"), raw)
        body = packet[:9] + packet[10:-4]
        self.cli(body + crc(body), "unpack", reject=True)

    def test_reject_invalid_input(self):
        path = self.exe.with_suffix(".raw")
        for data in (b"", RAW[:-1], bytes(368641 * 17)):
            self.cli(data, "pack", reject=True)
            path.write_bytes(data)
            self.cli(RAW, "pack", "2", path, reject=True)
        self.cli(RAW, "pack", "9", reject=True)

    def test_damage(self):
        packet = self.cli(RAW, "pack")
        for n in (0, 1, 8, 9, 17, 256, len(packet) - 1):
            self.cli(packet[:n], "unpack", reject=True)
        for i in (0, 9, len(packet) // 2, len(packet) - 1):
            flipped = packet[:i] + bytes([packet[i] ^ 1]) + packet[i+1:]
            self.cli(flipped, "unpack", reject=True)

        # Recompute the outer CRC to exercise structural and decoded-byte checks.
        body = packet[:-4]
        for offset, value in [(0, b"TAB2"), (4, b"\xff"), (5, struct.pack("<I", 368641)),
                              (5, bytes(4)), (9, b"\0\0"), (9, b"\xff\xff"),
                              (len(body) - 4, crc(RAW + b"x"))]:
            with self.subTest(offset=offset, value=value):
                changed = body[:offset] + value + body[offset+len(value):]
                self.cli(changed + crc(changed), "unpack", reject=True)
        for changed in (body[:15] + body[-4:], body[:9] + b"\0" + body[9:],
                        body[:300] + body[303:]):
            self.cli(changed + crc(changed), "unpack", reject=True)


if __name__ == "__main__":
    unittest.main()
