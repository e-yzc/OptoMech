# Coupling two single-mode fibres at 780 nm

Two AL1225-B aspheres couple light between 780HP fibres. The first lens collimates the beam and the second focuses it onto the receiving fibre. The initial trace predicts 98.01% of launched power at the receiving face and 40.02% in the guided mode using the paraxial model.

## Initial alignment

Run the first trace from the [repository root](index.md#run-a-scene).

```sh
uv run optomech trace examples/fiber_to_fiber.yaml
```

In `detectors.fiber_out`, the spot centroid is offset by approximately 1 µm horizontally and 2 µm vertically. These offsets are small relative to the 2.5 mm ferrule diameter but comparable to the 2.5 µm mode radius. The receiving face is about 30 µm beyond focus.

## Optimize the receiving fibre position

The `optimize` block fixes both lenses and varies the receiving fibre position along three axes. The target coupling fraction is 1. The optimizer writes the solution to `aligned.yaml`, replacing any file at that path.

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

<figure>
<a href="figures/fiber_to_fiber-merit.png"><img src="figures/fiber_to_fiber-merit.png" alt="Fibre coupling increases from 0.40836 to 0.99996 with all three receiving fibre displacements reported" /></a>
<figcaption><span>Receiving fibre adjustments and paraxial coupling</span><a href="figures/fiber_to_fiber-merit.png">Full-size screenshot ↗</a></figcaption>
</figure>

## Compare coupling models

`fiber.model` identifies the model used for `fiber.coupling`. In this example it is `paraxial`. The traced field estimate, `wave.coupling`, is approximately 0.99995 at both ray counts after alignment. For a clipped beam, increase the ray count until the field estimate stabilizes. For overlapping pupil regions, evaluate [port power and coupling](https://github.com/e-yzc/OptoMech/blob/main/docs/validation/validation.md#remapped-pupils) together.
