import numpy as np
import pytest

from eegproof import fake

HEAD = ("F3", "F4", "C3", "C4", "O1", "O2", "eye", "chin")


@pytest.fixture(scope="session")
def night():
    """A made-up night of 40 epochs: stages, microvolts at 100 Hz, and the names of the channels."""
    rng = np.random.default_rng(1)
    y = fake.stages(40, rng)
    x = fake.night(y, 100, HEAD, rng)
    return y, np.stack([x[c] for c in HEAD]), tuple("E1" if c == "eye" else c for c in HEAD)
