import unittest
from unittest.mock import patch

import torch

from tts_server import voice_rng


class VoiceSamplingTests(unittest.TestCase):
    @patch("torch.cuda.is_available", return_value=False)
    def test_repeats_sampling_for_the_same_voice_without_leaking_state(self, _available):
        before = torch.get_rng_state().clone()
        with voice_rng("professional moderate voice"):
            first = torch.rand(16)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with voice_rng("professional moderate voice"):
            second = torch.rand(16)
        self.assertTrue(torch.equal(first, second))
        with voice_rng("different voice"):
            self.assertFalse(torch.equal(first, torch.rand(16)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    @patch("torch.cuda.is_available", return_value=False)
    def test_restores_state_when_generation_is_cancelled(self, _available):
        before = torch.get_rng_state().clone()
        with self.assertRaises(RuntimeError):
            with voice_rng("professional moderate voice"):
                torch.rand(16)
                raise RuntimeError("cancelled")
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
