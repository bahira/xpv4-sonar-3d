# XPv4 sonar 3D

**Passive 3D localization (SRP-PHAT) over 1,048,576 voxels** with an 8-sensor
array, on the XPv4 page hierarchy.

A stealth emitter inside a 100 m x 100 m x 50 m volume is heard by 8 sensors.
Each voxel is described by a 64-dim steering vector: 28 TDOA pairs x 2 phase
quadratures plus 8 inverse-range terms. The query is a noisy measured signature;
the branch-and-bound returns the peak voxel and a softmax-weighted posterior
position.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 voxels, 8 sensors, 20% multipath noise:

| beta | brute force | XPv4 | speedup | chunks | peak error | Bayes error |
|---:|---:|---:|---:|---:|---:|---:|
| 6  | 31.69 ms | 3.350 ms | 9.5x | 0.99% | **0.00 m** | **43.76 m** |
| 10 | 69.62 ms | 0.375 ms | 185.7x | 0.70% | **0.00 m** | **38.25 m** |

The peak voxel matches brute force and the true emitter exactly
(`BF_Vox = XP_Vox = True = 618293`, position 7.09, 96.06, 24.60 m). The program
exits non-zero if the peak differs from brute force. ASAN/UBSAN clean.

The author's 8-core run reported 157.3x (beta 6) and 267.1x (beta 10); the
speedups differ by core count and scheduling, the errors are identical.

Re-run later on the same machine: peak error 0.00 m, Bayes error 43.76 m (beta 6)
and 38.25 m (beta 10), `BF_Vox = XP_Vox = True = 618293`, chunk fractions
0.99% / 0.70% -- all identical to the table. Speedups moved with load
(51.0x / 133.1x in that run).

## What is exact and what is not

- **Exact**: the peak voxel. It is the same as full brute force.
- **Not exact**: the Bayesian posterior position. It is 38-44 m away from the
  emitter, because the array is monochromatic: the diffraction lobes
  (lambda ~ 25 m over a 100 m box) plus the `+ln(256)` weight of central
  super-pages pull the weighted mean toward the middle of the volume. The
  posterior error is printed, and it is real; it should not be read as a
  success. A multi-frequency probe would break the ambiguity.

## Honest limits

- Synthetic steering model (free-space TDOA, one monochromatic frequency), not
  recorded acoustics.
- The posterior is unreliable for this array; only the peak is trustworthy.
- The Morton grid and BVH are rebuilt each run (1.5-2 s here).
- Spatial resolution is the voxel pitch (~0.8 m in x/y, ~0.8 m in z).

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_sonar_3d.c -o xp_sonar -lm
./xp_sonar              # beta 6
BETA=10 ./xp_sonar      # sharper posterior weighting
./xp_sonar smoke        # 8,192 voxels
```

## License

MIT.
