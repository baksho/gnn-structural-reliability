import os

import pytest

from gnnrel.data.real import ARXIV_DIR_ENV, load_ogbn_arxiv

pytestmark = pytest.mark.skipif(
    ARXIV_DIR_ENV not in os.environ, reason="ogbn-arxiv release not available"
)


def test_arxiv_shapes_and_split():
    g, year, split = load_ogbn_arxiv()
    assert g.x.shape == (169343, 128)
    assert int(g.y.max()) + 1 == 40
    assert [len(split[k]) for k in ("train", "valid", "test")] == [90941, 29799, 48603]
    assert len(year) == 169343
