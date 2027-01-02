# Infinity-corrected microscope objectives

Use `optomech parts --vendor Thorlabs` or `optomech parts --vendor "Edmund Optics"` and select entries whose `kind` is `objective`. Trace the [10X example](../../examples/infinity_objective.yaml) with
`optomech trace examples/infinity_objective.yaml`.
The example sends a 6 mm collimated beam into the objective from the tube side.
It places the sample one effective focal length from the ideal lens plane.

## Choosing a part

The dimensions below are in mm. Follow each part link to its drawing or product specification.
The pupil column is calculated. The RMS records use the
[Evident 180 mm tube lens convention](https://evidentscientific.com/en/learn/microscope/terms/focal-length).
The Mitutoyo records specify a 200 mm tube lens and a 480–1800 nm operating range.

| Part | Magnification | NA in air | Focal length | Pupil diameter | Working distance | Parfocal length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [RMS4X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms4x/rms4x-e0w.pdf) | 4× | 0.10 | 45 | 9 | 18.5 | 45.06 |
| [RMS10X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms10x/rms10x-e0w.pdf) | 10× | 0.25 | 18 | 9 | 10.6 | 45.06 |
| [RMS20X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms20x/rms20x-e0w.pdf) | 20× | 0.40 | 9 | 7.2 | 1.2 | 45.06 |
| [RMS40X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms40x/rms40x-e0w.pdf) | 40× | 0.65 | 4.5 | 5.85 | 0.6 | 45.06 |
| [MY5X-822](https://media.thorlabs.com/globalassets/items/m/my/my5/my5x-822/ttn189221-e0w.pdf) | 5× | 0.14 | 40 | 11.2 | 37.5 | 95 |
| [MY10X-823](https://media.thorlabs.com/globalassets/items/m/my/my1/my10x-823/ttn189222-e0w.pdf) | 10× | 0.26 | 20 | 10.4 | 31 | 95 |
| [MY20X-824](https://media.thorlabs.com/globalassets/items/m/my/my2/my20x-824/ttn189223-e0w.pdf) | 20× | 0.40 | 10 | 8 | 20 | 95 |
| [MY50X-825B](https://media.thorlabs.com/globalassets/items/m/my/my5/my50x-825b/my50x-825b-e0w.pdf) | 50× | 0.42 | 4 | 3.36 | 17 | 95 |
| [46-402](https://www.edmundoptics.eu/p/5x-mitutoyo-plan-apo-nir-infinity-corrected-objective/6832/) | 5× | 0.14 | 40 | 11.2 | 37.5 | 95 |
| [46-403](https://www.edmundoptics.eu/p/10x-mitutoyo-plan-apo-nir-infinity-corrected-objective/6833/) | 10× | 0.26 | 20 | 10.4 | 30.5 | 95 |
| [46-404](https://www.edmundoptics.eu/p/20x-mitutoyo-plan-apo-nir-infinity-corrected-objective/6834/) | 20× | 0.40 | 10 | 8 | 20 | 95 |
| [46-405](https://www.edmundoptics.eu/p/50x-mitutoyo-plan-apo-nir-infinity-corrected-objective/6836/) | 50× | 0.42 | 4 | 3.36 | 17 | 95 |

## Interpreting a trace

The catalog uses an ideal lens with effective focal length equal to the design
tube lens focal length divided by magnification. The entrance pupil estimate
is twice the focal length times NA. The ideal ray law gives a marginal angle
of atan(NA), while a sine-corrected air objective has an angle of asin(NA).
The difference matters especially for high NA. Use this model for first-order
focal placement, magnification and clipping. It omits internal glass, aberrations,
transmission loss and cover glass. A zero geometric spot does not predict resolution.
The RMS20X and RMS40X drawings specify 0.17 mm cover glass. The drawings give no
spectral band, so check wavelength suitability separately.

## Mounting and clearances

Point the axis toward the specimen. For an ideal lens plane at position **p**
and unit axis **u**, the specimen focus is **p** + f **u**. Subtract the
parfocal length along **u** to find the mounting shoulder. The carrier and
post move when the adapter changes. The optical plane stays fixed.

Run `optomech trace examples/mounted_objective.yaml --collisions` for the
[RMS10X](../../examples/mounted_objective.yaml) or use the
[Mitutoyo example](../../examples/mounted_mitutoyo.yaml). Both examples use
horizontal mounts. Remove the loose ring. Use `objective_adapter` for the
objective thread and reserve `adapter` for the post. A 13-787 takes an M4
stud, a 13-788 takes an 8-32 stud, and LMR1/M takes M4.

Read `objectives.<name>` in the report. The shoulder, nose, focus and optional
adapter seat are world coordinates in mm. Compare `nose_to_focus_mm` with
`working_distance_mm`. A positive `clearance_minus_wd_mm` means the geometric
gap exceeds the stated working distance. Verify cover glass and actual working
distance before setting the stage. The focus is calculated from the optical
specification. STEP verifies physical dimensions only.

See [barrel measurements](objective-barrels.md) and [threaded seats](objective-hardware.md).
The mechanical model uses stepped profiles where available, with vendor solids
when cached. Mated interfaces are excluded from assembly collision warnings.
The independent contact checks cover those interfaces. For 46-403 and 46-404,
the envelope is drawing-based. In particular, 46-403 retains Edmund’s shorter
30.5 mm specification pending confirmation of the delivered revision.

## Ingesting another family

Use the [offline importer](catalog-ingestion.md) with a separate batch per vendor.
For example, the following row stages a specification for review.

```csv
Stock Number,Kind,Description,Product URL,Checked,Conjugate,Immersion,Magnification,NA,Tube Lens Focal Length (mm),Focal Length (mm),Working Distance (mm),Parfocal Length (mm),Maximum Diameter (mm),Wavelength Range (nm),Mounting Threads
46-403,objective,Mitutoyo Plan Apo NIR 10X,https://www.edmundoptics.eu/p/10x-mitutoyo-plan-apo-nir-infinity-corrected-objective/6833/,2027-01-01,infinity,air,10X,0.26,200,20,30.5,95,34,480-1800,M26 x 36 TPI
```

Only air objectives at infinity conjugate are supported. Add measured length, `thread_length`,
`thread_diameter`, `external_thread`, `shoulder_to_nose`, STEP URL and frame to the staged YAML for automatic mechanical review. The importer keeps new
specification-only rows out of automated installation.
