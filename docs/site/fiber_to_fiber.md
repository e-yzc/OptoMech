# Coupling two single-mode fibres at 780 nm

About 98% of the launched power reaches the face of the second fibre in this setup. Only 40% enters its guided mode. The difference is easy to miss if you look at the detector power alone.

An AL1225-B asphere collimates the light from the first 780HP fibre. A second, identical lens focuses it onto the receiving fibre. In the scene, the receiving end has two quite different diameters. The ferrule is 2.5 mm across. The mode field diameter is just 5 µm.

Run the first trace from the [repository root](index.html#run-a-scene).

```sh
uv run optomech trace examples/fiber_to_fiber.yaml
```

Look under `detectors.fiber_out`. The spot is about 1 µm off centre horizontally and 2 µm vertically. That's a large offset compared with the 2.5 µm mode radius. The fibre face is also about 30 µm beyond the intended focus.

## Moving only the receiving fibre

The `optimize` block lets the receiving fibre move along all three axes while keeping both lenses fixed. The target is a coupling of one. Choose an unused filename for the solution since the optimizer can overwrite it.

```sh
uv run optomech optimize examples/fiber_to_fiber.yaml -o aligned.yaml
uv run optomech trace aligned.yaml
uv run optomech trace aligned.yaml --rays 3000
```

The optimizer moves the fibre about 30.2 µm back towards the lens and removes both transverse offsets. With the launched power set to one, the paraxial model gives these results.

| Reading at `fiber_out` | Initial | Aligned |
| --- | ---: | ---: |
| Power at the face, `power` | 0.9801 | 0.9801 |
| Fraction of that power coupled into the mode, `fiber.coupling` | 0.4084 | 0.99996 |
| Guided power, `fiber.coupled_power` | 0.4002 | 0.9801 |

The alignment hardly changes how much light lands on the ferrule. It changes the overlap of the focused field with the fibre mode.

Check `fiber.model` before quoting the result. Here it reads `paraxial`. The independent estimate from the traced field, `wave.coupling`, stays close to 0.99995 at both ray counts after alignment. If an aperture clips the beam, repeat the field calculation at increasing ray counts. For layouts that split and recombine different parts of the pupil, see the [known limitation on coupling](https://github.com/e-yzc/OptoMech/blob/main/docs/known-issues.md#fibre-coupling-with-remapped-pupils).
