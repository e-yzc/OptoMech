# Cooke triplet focus and field dependence

This Cooke triplet has a 50 mm effective focal length and a 10 mm entrance pupil. At 550 nm the paraxial focus lies 42.415 mm behind the last surface. Minimizing the polychromatic RMS spot radius across the three fields places the image plane 0.207 mm closer to the lens.

<figure>
<a href="../../examples/showcase/images/cooke_triplet.png"><img src="../../examples/showcase/images/cooke_triplet.png" alt="Cooke triplet section with the stop on S4 and spots at three fields and three wavelengths" /></a>
<figcaption><span>20,000 rays per field and wavelength</span><a href="../../examples/showcase/images/cooke_triplet.png">Full-size screenshot ↗</a></figcaption>
</figure>

Two positive outer lenses surround a negative element. H. Dennis Taylor described this arrangement in his [1895 US patent](https://patents.google.com/patent/US540122). The [example prescription](https://github.com/e-yzc/OptoMech/blob/main/examples/showcase/cooke_triplet.yaml) uses the geometry and glasses of the modern `optiland.samples.objectives.CookeTriplet` sample in [Optiland 0.7.1](https://pypi.org/project/optiland/0.7.1/). Both surfaces of each element share a clear aperture, fitted with a 0.25 mm radial margin and rounded up to the next 0.01 mm in radius.

## Effective focal length and back focal length

Open the prescription in [Lens Design](lens.md). The object is at infinity and the aperture stop is on S4, the rear surface of the F2 element. **Fields & λ** lists the entrance pupil diameter. Select 550 nm in **First order** to compare the reference planes.

| Starting point | Distance to focus |
| --- | ---: |
| Rear principal plane | 50.000 mm |
| Last glass surface, S6 | 42.415 mm |

The rear principal plane lies 7.585 mm in front of S6. The **Thickness** entry on S6 specifies the distance from its vertex to the image plane. The original gap is 42.20778 mm.

## Geometric RMS spot radii

Select **Analysis → Spots** and run **Verify** with 20,000 rays per field and wavelength. All 180,000 rays reach the image plane, with reduced power due to Fresnel reflections. The table lists RMS radii in µm at the original gap.

| Field | 480 nm | 550 nm | 650 nm |
| --- | ---: | ---: | ---: |
| 0° | 3.93 | 4.18 | 6.72 |
| 14° | 13.51 | 14.56 | 16.70 |
| 20° | 13.73 | 11.30 | 10.34 |

The largest 650 nm spot occurs at 14°, where its RMS radius exceeds the 20° value by 6.36 µm. At 480 nm the largest spot occurs at 20°. Include the intermediate field in the focus calculation. For contrast at a specified spatial frequency, use the [MTF analysis](lens_analysis.md).

## Optimize the image plane across fields and wavelengths

Run this from the [checkout](index.md#run-a-scene). The search varies only the final air gap between 40 and 45 mm and saves a separate prescription.

```sh
uv run optomech sequential examples/showcase/cooke_triplet.yaml --rays 20000 --focus-gap-mm 40 45 --optimize focused.yaml
```

`optimization.gap_mm` gives the best gap. Multiply `optimization.rms_mm` by 1,000 for the combined RMS radius in µm. Within each field, the three wavelengths share a centroid, so lateral colour contributes to the combined radius. The individual radii above use separate centroids.

| Rays per bundle | Best gap (mm) | Combined RMS (µm) |
| ---: | ---: | ---: |
| 20,000 | 42.20796 | 11.4249 |
| 40,000 | 42.20797 | 11.4254 |

At 20,000 rays per bundle the optimized gap exceeds the original by 0.18 µm. Doubling the sampling changes the optimum by about 0.01 µm. To optimize contrast at a specified spatial frequency, use a [through-focus MTF sweep](lens_analysis.md#find-a-common-focus). The [sequential API](sequential.md) supports repeated traces in Python.
