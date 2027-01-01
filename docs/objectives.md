# Infinity-corrected microscope objectives

Use `optomech parts --vendor Thorlabs` or `optomech parts --vendor "Edmund Optics"` and select entries whose `kind` is `objective`. Trace the [10X example](../examples/infinity_objective.yaml) with
`optomech trace examples/infinity_objective.yaml`.
The example sends a 6 mm collimated beam into the objective from the tube side.
It places the sample one effective focal length from the ideal lens plane.

## Choosing a part

The dimensions below are in mm. Follow each part link to its drawing or product specification.
The pupil column is calculated. The Thorlabs records use the
[Evident 180 mm tube lens convention](https://evidentscientific.com/en/learn/microscope/terms/focal-length).
The Edmund records specify a 200 mm tube lens and a 480–1800 nm operating range.

| Part | Magnification | NA in air | Focal length | Pupil diameter | Working distance | Parfocal length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [RMS4X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms4x/rms4x-e0w.pdf) | 4× | 0.10 | 45 | 9 | 18.5 | 45.06 |
| [RMS10X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms10x/rms10x-e0w.pdf) | 10× | 0.25 | 18 | 9 | 10.6 | 45.06 |
| [RMS20X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms20x/rms20x-e0w.pdf) | 20× | 0.40 | 9 | 7.2 | 1.2 | 45.06 |
| [RMS40X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms40x/rms40x-e0w.pdf) | 40× | 0.65 | 4.5 | 5.85 | 0.6 | 45.06 |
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

The ideal plane is an optical reference. For 46-403 its distance to focus is 20 mm.
The physical working distance is 30.5 mm. Avoid using the ideal plane for mechanical
clearance. The outside diameter defines an opaque annulus in the plane. Threaded
mount placement is unsupported. The RMS STEP audits check overall diameter and
length including the thread. A standalone STEP frame centres the envelope along
the axis, with positive Z toward the specimen. The four Edmund product pages provided
specifications only. Their barrel dimensions have no STEP audit.

## Ingesting another family

Use the [offline importer](catalog-ingestion.md) with a separate batch per vendor.
For example, the following row stages a specification for review.

```csv
Stock Number,Kind,Description,Product URL,Checked,Conjugate,Immersion,Magnification,NA,Tube Lens Focal Length (mm),Focal Length (mm),Working Distance (mm),Parfocal Length (mm),Maximum Diameter (mm),Wavelength Range (nm),Mounting Threads
46-403,objective,Mitutoyo Plan Apo NIR 10X,https://www.edmundoptics.eu/p/10x-mitutoyo-plan-apo-nir-infinity-corrected-objective/6833/,2027-01-01,infinity,air,10X,0.26,200,20,30.5,95,34,480-1800,M26 x 36 TPI
```

Only air objectives at infinity conjugate are supported. Include measured length,
STEP URL and frame for automatic mechanical review. The importer keeps new
specification-only rows out of automated installation.
