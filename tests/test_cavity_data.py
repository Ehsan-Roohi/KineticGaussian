from pathlib import Path
import tempfile
import unittest

import numpy as np

from kgfr.cavity_data import read_tecplot_block


class CavityDataTest(unittest.TestCase):
    def test_reads_tecplot_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.dat"
            path.write_text(
                "VARIABLES = X, Y, RHO, U\n"
                "ZONE I = 2, J = 2, DATAPACKING=BLOCK\n"
                "0 1 0 1\n0 0 1 1\n1 2 3 4\n5 6 7 8\n"
            )
            data = read_tecplot_block(path, ("RHO", "U"))
            self.assertEqual(data.values.shape, (2, 2, 2))
            np.testing.assert_allclose(data.x[0], [0, 1])
            np.testing.assert_allclose(data.values[..., 0], [[1, 2], [3, 4]])


if __name__ == "__main__":
    unittest.main()
