"""d-line Nd/Vd model-glass approximation.

The fitted constants below are from Optiland 0.7.1, BuchdahlDModel.
MIT License

Copyright (c) 2024 Kramer Harrison

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math

from ...scene.values import SceneError


def buchdahl_index(nd: float, vd: float, wavelength_nm: float) -> float:
    """Three-term d-line dispersion fit, using wavelength in micrometres."""
    delta = wavelength_nm / 1000 - 0.5875618
    if 1 + 2.5 * delta <= 0:
        raise SceneError("wavelength below the Buchdahl model's dispersion pole")
    omega = delta / (1 + 2.5 * delta)
    u = 1 / vd
    c1 = 0.004160 + nd * (0.002330 - 0.003697 * nd) + u * (4.462559 - 4.697604 * nd + 2.326660 * u)
    c2 = 0.066434 - 0.037014 * nd**2 + u * (-7.636396 + 5.551013 * nd + 12.597434 * u)
    c3 = -0.032218 - 0.009654 * nd**2 + u * (2.230357 + 1.934983 * nd - 103.318994 * u)
    result = nd + omega * (c1 + omega * (c2 + omega * c3))
    if not math.isfinite(result) or result <= 0:
        raise SceneError("invalid Buchdahl refractive index")
    return result
