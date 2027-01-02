# Where should the image plane go in a Cooke triplet?

The focal length of this lens is 50 mm. The prescription puts the sensor just 42.21 mm behind the last surface. How much of that difference comes from the choice of reference plane, and how much from the choice of focus?

<figure>
<a href="../../examples/showcase/images/cooke_triplet.png"><img src="../../examples/showcase/images/cooke_triplet.png" alt="Cooke triplet section with the stop on S4 and spots at three fields and three wavelengths" /></a>
<figcaption><span>20,000 rays per field and wavelength</span><a href="../../examples/showcase/images/cooke_triplet.png">Full-size screenshot ↗</a></figcaption>
</figure>

Two positive outer lenses surround a negative element. H. Dennis Taylor described this arrangement in his [1895 US patent](https://patents.google.com/patent/US540122). The [example prescription](https://github.com/e-yzc/OptoMech/blob/main/examples/showcase/cooke_triplet.yaml) uses the geometry and glasses of the modern `optiland.samples.objectives.CookeTriplet` sample in [Optiland 0.7.1](https://pypi.org/project/optiland/0.7.1/). The dimensions here describe that sample. We fitted the clear apertures in pairs with 0.25 mm radial margin and rounded each radius up to the next 0.01 mm.

## Locate the paraxial focus

Open the file in [Lens Design](lens.md). The object is at infinity. Check the 10 mm entrance pupil in **Fields & λ** and the stop on S4, the back of the F2 element. In **First order** at 550 nm, compare two distances to the same paraxial focus.

| Starting point | Distance to focus |
| --- | ---: |
| Rear principal plane | 50.000 mm |
| Last glass surface, S6 | 42.415 mm |

That puts the rear principal plane 7.585 mm in front of S6. The **Thickness** of S6 measures the air gap to the image plane. At 42.20778 mm the sensor is still about **207 µm ahead of the paraxial focus**.

## Compare the fields

Choose **Analysis → Spots** and **Verify** with 20,000 rays. Check that all 180,000 rays reach the image. Fresnel reflections still reduce transmitted power. Read the geometric RMS radii in µm at the original gap.

| Field | 480 nm | 550 nm | 650 nm |
| --- | ---: | ---: | ---: |
| 0° | 3.93 | 4.18 | 6.72 |
| 14° | 13.51 | 14.56 | 16.70 |
| 20° | 13.73 | 11.30 | 10.34 |

At 650 nm the intermediate field gives the largest spot. At 480 nm the edge is slightly worse. Keep all three fields when choosing one plane for the sensor. To check whether fine detail survives at that plane, use the [diffraction and MTF controls](lens_analysis.md).

## Refocus all nine bundles

Run this from the [checkout](index.md#run-a-scene). The search varies only the final air gap between 40 and 45 mm and saves a separate prescription.

```sh
uv run optomech sequential examples/showcase/cooke_triplet.yaml --rays 20000 --focus-gap-mm 40 45 --optimize focused.yaml
```

Read `optimization.gap_mm` and multiply `optimization.rms_mm` by 1,000 to get µm. Each field uses a common centroid for all three colours, so colour separation contributes to the result. Averaging the nine radii in the table would lose that information.

| Rays per bundle | Best gap (mm) | Combined RMS (µm) |
| ---: | ---: | ---: |
| 20,000 | 42.20796 | 11.4249 |
| 40,000 | 42.20797 | 11.4254 |

The optimum moves the original sensor just 0.18 µm farther from S6. Most of the 207 µm discrepancy remains because a single plane must serve the full pupil, three colours and three fields. For a different criterion, [sweep focus](lens_analysis.md#find-a-common-focus) at a chosen spatial frequency or [repeat the trace in Python](sequential.md).
