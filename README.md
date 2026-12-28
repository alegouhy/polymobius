# polymöbius

Spherical registration of cortical and other closed surfaces using polymöbius transformations. The surfaces are
aligned through scalar maps, such as sulcal depth or curvature.

No installation is needed to try it: [polymöbiuslab](https://alegouhy.github.io/polymobiuslab/) runs the same registration in the web browser, on your own
computer. This Python version adds the command line, scripts, and direct access to the files.

## Installation

It needs Python 3.10 or newer. In a terminal:

```bash
git clone https://github.com/alegouhy/polymobius.git
cd polymobius
python3 -m venv .venv            # an environment of its own; a conda environment works too
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install ".[jax]"
```

Activate the environment again in each new terminal. To update: `git pull`, then the last line again.

The registration runs with [JAX](https://docs.jax.dev), which is recommended, or with [PyTorch](https://pytorch.org). Only one of them is needed:

| | | |
|---|---|---|
| **JAX** | `pip install ".[jax]"` | compiled, three to four times faster on a CPU |
| **PyTorch** | `pip install ".[torch]"` | used for the results of the paper: add `--engine torch` to reproduce them |

Both run the same algorithm with the same settings, but not to the last digit: use the same one for all the subjects of a study. With both
installed, JAX is used unless `--engine torch` is given. Everything else (spheres, maps, remeshing, applying a saved transformation) needs neither.

**Graphics cards.** `--device gpu` runs the registration on a graphics card, in double or in single precision (`--float32`). For JAX on an NVIDIA card (Linux),
install with `pip install ".[cuda]"`; this has not been tested yet. On a Mac, the CPU is the better choice: PyTorch is slower on the Apple GPU,
and JAX only reaches it through a separate plugin, [jax-mps](https://pypi.org/project/jax-mps/), with which polymöbius has not been tested.

## First steps

```bash
polymobius gui
```

opens the interface in the web browser. *Load an example* gives two surfaces to try it on; the button at the foot of the right pane then leads through the
steps. See [Graphical interface](#graphical-interface).

The same from the command line, for two cortical surfaces:

```bash
polymobius spherify -i ref.white -o ref.sphere -sulc ref.sulc
polymobius spherify -i mov.white -o mov.sphere -sulc mov.sulc
polymobius register -r ref.sphere -m mov.sphere -rf ref.sulc -mf mov.sulc -o out/
```

`out/` then holds the transformation, each sphere moved onto the other, and the moving map on the reference. See [Command line](#command-line).

## Command line

### From a cortical surface to a sphere and its feature maps

```bash
polymobius spherify -i lh.white -o lh.sphere.vtk -sulc lh.sulc -curv lh.curv -hull lh.hull_depth
```

`-i` gives a closed genus-0 surface, typically a white surface; `-o` receives its map to the sphere, with the
same vertices and triangles in the same order. The radius is 100, as in FreeSurfer and MSM (`--radius` to change it). The map is conformal by default: it keeps the shapes, but not the areas.
`--method min_distortion` minimises the distortion of areas and shapes together (symmetric Dirichlet energy), which is slower.
`-sulc`, `-curv` and `-hull` are optional outputs, one value per vertex in that order:

* **sulc**: sulcal depth (positive in sulci);
* **curv**: mean curvature (positive in sulci), slightly smoothed;
* **hull_depth**: distance from the convex hull of the surface (zero on the hull), relative to the radius of the sphere with
  the volume of the hull, slightly smoothed.

After the map, `spherify` reports the flipped triangles of the sphere (0 expected) and its area and shape distortion.
`--no-align` skips the rotation to the orientation of the surface and, for the conformal map, `--no-balance` the Möbius
transformation that centres the area on the sphere.

Formats follow the extensions, each file on its own: FreeSurfer (no extension), GIFTI (`.gii`), VTK/VTP, PLY or OBJ for
meshes; FreeSurfer curv format (no extension), GIFTI (`.gii`) or text (`.txt`, `.csv`) for maps.

### Uneven triangulations

```bash
polymobius remesh -i mesh.ply -o remeshed.ply -map curv.txt remeshed_curv.txt
```

Thin or very uneven triangles degrade the maps and the spheres. `remesh` replaces them by even ones, with the vertices on
the same surface and about as many of them (`--vertices` to change it), and reports the distance between the two surfaces.
`-map` and `-labels` carry maps and integer labels over, and can be repeated. Holes, handles and separate pieces are not
repaired. In the interface, this is the button Remesh of the loading step, and the results are also saved on the original
vertices.

### Registration

```bash
polymobius register -r lh.sphere.atlas -m lh.sphere.subj -rf lh.sulc.atlas -mf lh.sulc.subj -o out/
```

`-r` gives the reference sphere, `-m` the moving sphere, `-rf` a feature map of the reference and `-mf` the same map of
the moving sphere. For several features, repeat `-rf` and `-mf`: they are paired in the order given. If the sphere files
already carry the maps (VTK point data), `-rf`/`-mf` can be omitted: the features of the configuration (`sulc` by default)
are then read from the files.

The spheres can be FreeSurfer surfaces, GIFTI, VTK/VTP, PLY or OBJ; the maps FreeSurfer curv/sulc files, GIFTI or text
files with one value per vertex. Spheres need not be unit spheres nor have the same number of vertices.

Outputs in `out/` (the moved spheres have radius 100):

| file | content |
|---|---|
| `mov_on_ref.*` | the moving mesh, each vertex moved to its corresponding point on the reference sphere (φ⁻¹) |
| `ref_on_mov.*` | the reference mesh, each vertex moved to its corresponding point on the moving sphere (φ) |
| `mov_<map>_on_ref.*` | each `-mf` map resampled on the reference vertices, in its own format |
| `transform.npz` | the transformation, for `polymobius transform` or `polymobius.Transform.load` |
| `velocity.npz` | with `--output velocity` or `both`: its velocity, for `polymobius logeuclidean` and `transform` |
| `mobius.npz` | the global Möbius transformation alone (same as `--mobius`) |
| `rotation.npz` | the rotation alone (same as `--rigid`) |
| `registration.json` | settings, timings, correlation of the maps before and after, convergence of each level, and the matrices of the rotation (3×3) and of the Möbius transformation (4×4) |

Main options:

| option | |
|---|---|
| `--variant A\|B` | variant (default B) |
| `--metric cc\|cc2\|mse` | similarity of the maps, for the rotation search and the blocks: correlation (default), squared correlation (if the contrast may be inverted), squared differences (maps in the same units) |
| `--forward` | deform the moving sphere only (default: symmetric) |
| `--mobius` | global Möbius transformation only (rotation search and the global level, no velocity field) |
| `--rigid` | rotation only (rotation search) |
| `-rf MAP`, `-mf MAP` | a feature map of the reference and of the moving sphere; repeat for several features |
| `-rmask MASK`, `-mmask MASK` | the part of each sphere to use (see below) |
| `-w W ...` | one weight per feature, in the order of `-rf`/`-mf` (default 1 each) |
| `-c FILE` | TOML configuration overriding the defaults |
| `--engine jax\|torch` | library that runs the registration (default: the one installed, JAX if both are) |
| `--device gpu` | run on the graphics card |
| `--float32` | single precision |
| `--threads N` | number of CPU threads |

CPU and GPU results differ slightly: use the same device for all the subjects of a study.

Several features, e.g. sulcal depth and curvature with weights 0.7 and 0.3:

```bash
polymobius register -r ref.sphere -m mov.sphere -o out/ \
    -rf ref.sulc -mf mov.sulc -rf ref.curv -mf mov.curv -w 0.7 0.3
```

### Masks

A part of the surfaces, such as the medial wall, can be left out of the registration:

```bash
polymobius register -r ref.sphere -m mov.sphere -rf ref.sulc -mf mov.sulc -o out/ -rmask ref.cortex.label -mmask mov.cortex.label
```

A mask is a FreeSurfer label with the vertices to use, or a map that is 0 at those to leave out; one of the two may be given alone. The maps are compared only where both
masks are, and `cc` in `registration.json` is computed there. What is left out follows its border smoothly, so its own position is not a result.

### Transforming maps and spheres

Resample any other map or parcellation with a saved transform, in either direction:

```bash
# a map of the moving sphere on the reference
polymobius transform -t out/transform.npz -r lh.sphere.atlas -m lh.sphere.subj -mf lh.thickness -o lh.thickness.on_atlas
# a parcellation of the reference on the moving sphere
polymobius transform -t out/transform.npz -r lh.sphere.atlas -m lh.sphere.subj -rf lh.aparc.atlas.annot -o lh.aparc.subj.annot
```

`-r` and `-m` are the spheres given to `register`. Maps are interpolated linearly; labels are not interpolated: `.annot` and
`.label.gii` files are recognised and keep their names and colours, and `--labels` is for integer labels in other formats.

With `-i`, `transform` moves the vertices of a sphere instead, and writes it with radius 100:

```bash
polymobius transform -t out/transform.npz -i sphere_in_reference_space.vtk -o mapped.vtk            # reference -> moving (φ)
polymobius transform -t out/transform.npz -i sphere_in_moving_space.vtk -o mapped.vtk --inverse     # moving -> reference (φ⁻¹)
```

### Log-Euclidean operations

With `--output velocity` (or `both`), `register` writes the velocity of the transformation, `velocity.npz`, on which linear
operations are possible:

```bash
polymobius logeuclidean -i s1/velocity.npz s2/velocity.npz s3/velocity.npz --mean -o mean.npz     # -w 1 2 1 for a weighted mean
polymobius logeuclidean -i s1/velocity.npz s2/velocity.npz --sum -w 1 -1 -o difference.npz       # weighted sum
polymobius logeuclidean -i s1/velocity.npz --scale 0.5 -o half.npz
polymobius logeuclidean -i s1/velocity.npz --inverse -o inverse.npz
polymobius exponentiate -i mean.npz -o mean_transform.npz                                       # velocity -> transformation
```

`logeuclidean` takes velocities or transforms and writes a velocity; `transform -t` takes both velocities and exponentiated
transformations. An exponentiated transformation cannot be converted back to a velocity. For `--mean` and `--sum`, all the
registrations must have the same reference sphere.

A velocity has two parts, φ = exp(ξ) ∘ exp(v): the generator ξ of the global Möbius transformation, and a stationary
velocity field v in the space of the reference sphere, sampled on an icosphere of order 7. The operations act on each part
separately: use `--inverse` for the inverse, not `--scale -1`; applying the `--scale 0.5` result twice gives φ only
approximately.

## Graphical interface

```bash
polymobius gui
```

The steps are on the left, the parameters of the selected step on the right, with the next thing to do at its foot, and the display
settings at the bottom.

1. **Loading**: choose the files of the two surfaces, or drop them on their views. Once a surface is selected in the file window, its
   sphere and its `sulc` and `curv` maps are proposed if they are beside it. If the brain is not shown upright, set the directions of
   its front and top with *Set its axes*. A mask can be made from the regions to leave out, or loaded. Without files at hand, *Load an example* opens two surfaces.
2. **Spherification**: computes the spheres and the feature maps, for both surfaces or for one alone. The radius of the spheres is set
   here (100 by default).
3. **Registration**: driven by the maps with the same name on both surfaces (e.g. `sulc`). The rotation, the Möbius transformation, the
   polymöbius and each of its levels can be switched off, for example to run only the coarse levels. The moving sphere is shown after
   each iteration.
4. **Inspection**: the views before the registration and after each stage (keys 1 to 4), the scores, and the list of the points clicked. The first menu
   under the views also shows the area changes: `log det J transfo.` and its gradient (the registration, on the sphere),
   `log det J surfaces` (from each surface to the other) and `log det J spherif.` (from each surface to its sphere). The correlation of the maps is that over the
   whole surface, or the mean of those over the k-ring of each vertex (*Patches*), which can be shown as a map.
5. **Comparison**: every registration is kept as a run, listed with what differs in its settings; any run can be made the current one
   again. The results of other methods for the same two spheres can be added: the vertices of the moving surface at their places on the
   reference sphere (such as `sphere.reg` from FreeSurfer or MSM), those of the reference on the moving sphere, or a polymöbius
   `transform.npz`. A table gives the same measures for all: correlation of the shared maps, Dice of the regions, new flipped triangles
   and spread of log det J. The results are shown one at a time, or side by side.
6. **Saving**: each item can be downloaded alone or with the others, in the chosen formats, by default those of the surface. The Python
   script repeats what was done, with the same files and settings. The settings that differ from the defaults are written in
   `registration.json`.

The registration is saved with, in both directions:

| file | for each vertex of the surface *a*, matched to the other surface *b* |
|---|---|
| `a_on_b` | its place on the sphere of *b* |
| `b_sulc_on_a`, … | the maps of *b* |
| `b_regions_on_a` | the regions of *b*, in the format they were loaded from |
| `b_surf_on_a_vertices` | the surface of *b* with the vertices and triangles of *a*: the same vertex is at the same place on both |
| `a_sulc_patch_corr_k3`, … | correlation of each map with that of *b* over the 3-ring of the vertex |
| `a_logdetJ` | log of the area change on the sphere, made by the registration |
| `a_grad_logdetJ` | ‖∇ log det J‖, the norm of its gradient, per unit of a sphere of radius 100: how abruptly the area change varies |
| `a_surf_area_change` | log of the area on the surface of *b* over that on *a*, differences of size included |

*a* and *b* are `ref` (the reference) and `mov` (the moving surface), and the reverse. The logarithms are natural, positive where the area is larger on *b*.

*Help* explains each step, the files and the shortcuts. *Reset* undoes the loading or the spherification of a surface, or the registrations; files already saved are kept.

In the views:

* the surfaces and the spheres turn, move and zoom together, each sphere facing the same way as its surface;
* scale bars are in the units of the files (usually mm; for the spheres, those of their radius);
* moving the pointer over a surface shows the matching point on the other views, with the values there; clicking keeps the point;
* *Contours* draws the same level of a map of both surfaces, one line for each: where the lines coincide, the maps are aligned;
* holding the space bar shows the state before the registration;
* *Save a figure* writes the views as an image, with their scale bars and colour bar.

On a remote machine, run `polymobius gui --no-browser` there, and open the printed link on your computer after

```bash
ssh -L 8050:localhost:8050 user@machine
```

The explorer then shows the files of that machine; when saving, it can also send the files to your computer, through the browser.

The link gives access to your files on that machine: do not share it.

## Python

```python
import polymobius as pm

ref = pm.load('lh.sphere.atlas', data={'sulc': 'lh.sulc.atlas'})
mov = pm.load('lh.sphere.subj', data={'sulc': 'lh.sulc.subj'})
r = pm.register(ref, mov, variant='B', symmetric=True, features=['sulc'])
Y = r.transform.inverse(mov.unit().V)      # moving vertices on the reference sphere
X = r.transform(ref.unit().V)              # reference vertices on the moving sphere
sulc = pm.transfer(r.transform, mov.data['sulc'], ref, mov)   # moving map resampled on the reference
r.transform.save('transform.npz')
r.mobius, r.rotation                       # the global Möbius transformation and the rotation alone

v = pm.Velocity.from_transform(r.transform)       # v(X) and v.inverse(Y) map points like the transform
half, inv = 0.5 * v, v.inverted()                 # also v1 + v2, v1 - v2, v / 2
mean = pm.combine([v1, v2, v3], mean=True)        # velocities of registrations to the same reference
T = pm.exponentiate(mean)                         # T(X) and T.inverse(Y)
```

`register` also accepts `levels` (run only the first levels: `levels=1` for the global Möbius transformation only, `levels=0`
for the rotation only), `engine` (`'jax'` or `'torch'`), `masks` (a pair, for the reference and the moving sphere: values per vertex that are 0 where the maps must not be used, or `None`; see `pm.load_mask`), `config` (a TOML path or dict), `metric` (`'cc'`, `'cc2'` or `'mse'`, or a function, see below), `weights`, `device` (`'cpu'` or `'gpu'`), `dtype`, `init` (a 4×4 Möbius matrix replacing
the rotation search), `log` and `callback`.

Points and maps are NumPy arrays, whatever the engine; a transformation also takes PyTorch tensors. Files are saved in the format of NumPy (`.npz`) and
can be read with either engine, as can the `.pt` files of version 1.0 and of the website.

### Another similarity

`metric` can be a function of the values `a` and `b` of the matched blocks (blocks × points × maps), the `mask` of their points and the
`weights` of the maps. It returns residuals, whose sum of squares is minimised, and a score between 0 and 1. Derivatives are automatic:

```python
import jax.numpy as jnp

def absolute(a, b, mask, weights=None):
    r = ((a - b) * mask[..., None])[..., 0]          # the first map
    return r, jnp.exp(-(r ** 2).mean(-1))            # torch.exp with engine='torch'

r = pm.register(ref, mov, metric=absolute)
```

## Method

The transformation combines a global Möbius transformation G with a stationary velocity field v built from local Möbius
generators (rotation ω and dilation β) attached to the vertices of icospheres. φ maps each point of the reference sphere to
its corresponding point on the moving sphere (the moving maps resampled on the reference are M ∘ φ):

* **forward**: φ = G ∘ exp(v), only the moving sphere is deformed;
* **symmetric** (default): φ = H ∘ exp(v) ∘ H with H = G^½; both surfaces are moved halfway, so that registering B to A
  with the roles of reference and moving swapped gives exactly the inverse transformation.

The registration proceeds from coarse to fine:

1. **Rotation search**: exhaustive search over rotations of the similarity of strongly smoothed maps (12° grid, then 3°).
2. **Global level**: G is refined by a robust fit of one Möbius generator to the matches of the blocks centred on the vertices of an ico2.
3. **Local levels** (block centres on ico3, ico4, ico5, matched on ico5, ico6, ico7 meshes): each adds a velocity field to v, with G and
   the coarser fields fixed. At each iteration every block (the 3-ring of its centre on the working mesh) is matched by a local
   rotation (search over translation and spin, then Levenberg–Marquardt) that maximises the similarity of the maps (by default their correlation, see `--metric`). The block
   updates are fused into the generators at the block centres, smoothed, and halved locally if a triangle of either mesh would flip.

The local generators are obtained in one of two variants:

* **A**: the block rotations are averaged with a wide Gaussian kernel (σ = 1.5 block spacings), weighted by match confidence;
* **B** (default): a 4-parameter Möbius transformation (rotation and dilation along the normal) is fitted to the matched points of each neighbourhood
  (a block and its neighbours), then averaged with a narrow kernel (σ = 0.6 block spacings).

## Configuration

The defaults are in [`polymobius/configs/default.toml`](polymobius/configs/default.toml). A user file only lists what it
changes; everything else comes from the defaults, e.g.

```toml
variant = "A"
metric = "mse"
symmetric = false

[features]
names = ["sulc", "curv"]
weights = [0.7, 0.3]

[init]
max_angle = 45.0          # limit the rotation search, for pairs known to be roughly aligned

[defaults]
fold_guard = true
```

Settings of `[defaults]` apply to every level, those of `[variants.A]`/`[variants.B]` to the chosen variant, and those of a
`[[levels]]` entry to that level only (a file that gives `[[levels]]` replaces the whole list).

## Tests

```bash
pip install -e ".[dev,jax]"      # or ".[dev,torch]", or both
pytest tests
```

The tests run with the engines that are installed. Tests needing FreeSurfer's `fsaverage5` (`$FREESURFER_HOME`), the Spherical Demons example surfaces (`$SD_EXAMPLES`) or a GPU
are skipped without them.

## Citation

If you use this software, please cite:

> Antoine Legouhy, Katja Heuer, Kevin Martinez-Anhom, Nicolas Traut, Erik Maikranz, Roberto Toro.
> *Block-matching registration on the sphere using polymöbius transformations*. 2026.
> [arXiv:2612.31741](https://arxiv.org/abs/2612.31741), [doi:10.48550/arXiv.2612.31741](https://doi.org/10.48550/arXiv.2612.31741)

```bibtex
@misc{legouhy2026polymobius,
  title  = {Block-matching registration on the sphere using polym{\"o}bius transformations},
  author = {Legouhy, Antoine and Heuer, Katja and Martinez-Anhom, Kevin and Traut, Nicolas and Maikranz, Erik and Toro, Roberto},
  year   = {2026},
  eprint = {2612.31741},
  archivePrefix = {arXiv},
  doi    = {10.48550/arXiv.2612.31741},
  url    = {https://arxiv.org/abs/2612.31741}
}
```

---

These parts of the software build on published methods:

* **Conformal sphere**: S. Angenent, S. Haker, A. Tannenbaum, R. Kikinis. *On the Laplace–Beltrami operator and brain surface flattening.* IEEE Transactions on Medical Imaging, 1999. [doi:10.1109/42.796283](https://doi.org/10.1109/42.796283); S. Haker, S. Angenent, A. Tannenbaum, R. Kikinis, G. Sapiro, M. Halle. *Conformal surface parameterization for texture mapping.* IEEE Transactions on Visualization and Computer Graphics, 2000. [doi:10.1109/2945.856998](https://doi.org/10.1109/2945.856998)
* **Sphere with minimal distortion**: J. Smith, S. Schaefer. *Bijective parameterization with free boundaries.* ACM Transactions on Graphics, 2015. [doi:10.1145/2766947](https://doi.org/10.1145/2766947)
* **Sulcal depth (sulc)**: M. Kazhdan, J. Solomon, M. Ben-Chen. *Can mean-curvature flow be modified to be non-singular?* Computer Graphics Forum, 2012. [doi:10.1111/j.1467-8659.2012.03179.x](https://doi.org/10.1111/j.1467-8659.2012.03179.x)
* **Remeshing**: M. Botsch, L. Kobbelt. *A remeshing approach to multiresolution modeling.* Symposium on Geometry Processing, 2004. [doi:10.1145/1057432.1057457](https://doi.org/10.1145/1057432.1057457)

## Licence

[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0): free for non-commercial use, which includes any use by public research
organisations, educational institutions, public health organisations and charities. Commercial use requires prior agreement, also to
train, fine-tune or evaluate machine-learning models on the software, its code or its documentation (see `NOTICE`). Contact:
Antoine Legouhy, [alegouhy@proton.me](mailto:alegouhy@proton.me).
