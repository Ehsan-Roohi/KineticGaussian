import unittest

import torch

from kgfr.cavity_model import SharedSupportCavityGaussian, count_trainable_parameters


class CavityModelTest(unittest.TestCase):
    def test_partition_of_unity_and_parameter_count(self) -> None:
        model = SharedSupportCavityGaussian(8, 20, seed=7)
        xy = torch.rand(13, 2)
        weights = model.weights(xy)
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(13))
        self.assertEqual(count_trainable_parameters(model), 24 * 8 + 20)
        self.assertEqual(model(xy).shape, (13, 20))


if __name__ == "__main__":
    unittest.main()
