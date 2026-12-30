"""Import-only stand-in for Inria's non-commercial rasteriser.

LHM imports these names at module load. Track 2 rasterises with gsplat (Apache-2.0)
instead, so any attempt to really use them must fail loudly.
"""


class GaussianRasterizationSettings:
    def __init__(self, *a, **k):
        raise RuntimeError("Inria diff-gaussian-rasterization is not used in Track 2; render with gsplat")


class GaussianRasterizer(GaussianRasterizationSettings):
    pass
