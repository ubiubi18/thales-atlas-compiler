"""Host-only checks. Optional argument is a PTX file to inspect."""
import sys
import unittest
from pathlib import Path

from audit import KERNELS, inspect_ptx, inspect_sass
from reference import Fixture, HEADS, MASS, WIDTH, nearest, plans, schedule


class CacheTests(unittest.TestCase):
    def test_cut(self):
        rows = [[1, 2, 3], [1, 4, 3]]
        state = (7, 0, 5)
        self.assertEqual(schedule(rows, [state]*2).p, 1)
        for other in [(7, 0, 6), (8, 0, 5), (7, 1, 5), (None, 0, 5)]:
            self.assertEqual(schedule(rows, [state, other]).p, 0)
        for invalid in [(0, 1, 0), (17, 1, 0), (1, 1, 1), (2, 1153, 0), (2, 2, 3)]:
            with self.assertRaises(ValueError):
                plans(*invalid)

    def test_storage(self):
        for b in (2, 4, 8, 16):
            for n in (1, 12, 127, 128, 129, 512, 768, 1152):
                k = min(4, 1153-n)
                for p in (0, n//2, n-1, n):
                    dense, shared = plans(b, n, p, k)
                    self.assertEqual(dense.slots-shared.slots, (b-1)*p)
                    for plan in (dense, shared):
                        writes = []
                        for active, start, count in plan.tiles():
                            self.assertLessEqual(active*count, 128)
                            for stream in range(active):
                                writes.extend(plan.slot(stream, i) for i in range(start, start+count))
                        self.assertEqual(sorted(writes), list(range(plan.slots)))
                        for i in (0, n-1, plan.cap-1):
                            unique = {plan.slot(j, i) for j in range(b)}
                            self.assertEqual(len(unique), 1 if i < plan.p else b)

    def test_shards(self):
        for p in (0, 3, 7):
            dense, shared = plans(4, 7, p, 3)
            f = Fixture(shared)
            for kind, heads in enumerate((HEADS, HEADS//4, HEADS//4)):
                full = f.pack(dense, kind, 0, heads)
                size = heads*WIDTH
                parts = [f.pack(shared, kind, i*heads//2, heads//2) for i in range(2)]
                for j in range(4):
                    for i in range(shared.cap):
                        s = shared.slot(j, i) * (size//2)
                        d = dense.slot(j, i) * size
                        merged = parts[0][s:s+size//2] + parts[1][s:s+size//2]
                        self.assertEqual(merged, full[d:d+size])

    def test_rounding(self):
        self.assertEqual([nearest(x, 2) for x in (-3, -1, 1, 3)], [-2, -1, 1, 2])
        self.assertEqual((len(MASS), MASS[0], MASS[-1]), (18433, 1048576, 0))
        f = Fixture(plans(2, 2, 1)[1], ties=True)
        scores, y = f.oracle(1, 1, 31)
        self.assertEqual(list(scores), [0, 0])
        self.assertEqual(list(y), [1, -1]*64)


class AuditTests(unittest.TestCase):
    def test_native_gate(self):
        sample = "".join(f"Function : {k}\n/*0000*/ @!P0 IADD3 R1, R2, R3, RZ ;\n"
                         "/*0010*/ EXIT ;\n" for k in sorted(KERNELS))
        self.assertEqual(sum(inspect_sass(sample).values()), 8)
        for bad in ("FADD", "HFMA2", "MUFU.RCP", "I2F", "F2I", "IMAD.F32", "UNKNOWN"):
            with self.assertRaises(ValueError):
                inspect_sass(sample.replace("IADD3", bad, 1))
        with self.assertRaises(ValueError):
            inspect_sass(sample.replace("0010", "0020", 1))
        with self.assertRaises(ValueError):
            inspect_sass(sample.replace("EXIT", "NOP", 1))

    def test_ptx_gate(self):
        text = ".target sm_120\n" + "".join(
            f".visible .entry {name}()\n{{\nld.global.u32 %r, [%rd];\n"
            "shfl.sync.bfly.b32 %r, %r, 1, 31, -1;\nst.global.u32 [%rd], %r;\nret;\n}\n"
            for name in sorted(KERNELS))
        self.assertEqual(inspect_ptx(text), 16)
        for bad in ("fma.rn.f32", "cvt.rni.s32.f32", "rcp.approx.f32", "div.u32", "unknown"):
            with self.assertRaises(ValueError):
                inspect_ptx(text.replace("ld.global.u32", bad, 1))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1].endswith(".ptx"):
        print("PTX instructions", inspect_ptx(Path(sys.argv.pop()).read_text()))
    unittest.main()
