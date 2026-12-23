# posebench

A reproducible benchmark for **detection, segmentation and 6D object pose estimation**: seeded data with exact ground truth, the metrics of the BOP and COCO challenges, a plug-in interface for methods, and a check in continuous integration that fails when a score drops.

![Scenes and estimated poses](figures/examples.jpg)

*Top: input. Bottom: outlines of the poses found by the best method. The four scenes were fixed in advance, not picked by result.*

## Results

300 test scenes, one small network (382,000 parameters) against a method without learning, on a CPU:

<!-- leaderboard -->
| Method | Input | Detection AP | Mask IoU | Pose AR (95 % interval) | ADD(-S) < 10 % | Median time |
| --- | --- | --- | --- | --- | --- | --- |
| `coordinates-depth-icp` | RGB-D | 0.856 | 0.917 | 0.697 (0.677–0.718) | 73.9% | 112 ms |
| `colour-icp` | RGB-D | 0.622 | 0.831 | 0.666 (0.643–0.687) | 80.6% | 842 ms |
| `coordinates-depth` | RGB-D | 0.856 | 0.917 | 0.574 (0.556–0.592) | 66.5% | 34 ms |
| `coordinates-pnp` | RGB | 0.856 | 0.917 | 0.325 (0.307–0.343) | 35.7% | 35 ms |
<!-- /leaderboard -->

- **Learning wins clearly at finding objects**, and it does so several times faster.
- **On clean images there is no clear winner for the pose.** With depth and ICP the network has a slightly higher average recall, but the intervals overlap, and the classical method puts more objects within 10 % of their diameter. Under noise and blur the network is clearly ahead.
- **The network's weak spot is the bracket**, the only part without any symmetry, and objects that are mostly hidden. There the classical method, which tries 40 start rotations, is better.
- **Colour alone is hard at this size.** An object covers about 35 pixels, so one pixel of error moves it by centimetres along the viewing direction.

![Average recall under four image conditions](figures/conditions.png)

Noise, blur and darkness change the colour image only; the depth image stays the same. That helps the depth methods and is a limit of this test.

Average recall by object:

<!-- objects -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- |
| bracket | 0.023 | 0.185 | 0.341 | 0.441 | 231 |
| pin | 0.563 | 0.825 | 0.901 | 0.824 | 233 |
| block | 0.283 | 0.563 | 0.707 | 0.683 | 208 |
| flange | 0.430 | 0.729 | 0.846 | 0.718 | 219 |
<!-- /objects -->

By visible share of the object:

<!-- visibility -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- |
| 10%-50% | 0.004 | 0.036 | 0.066 | 0.217 | 46 |
| 50%-90% | 0.128 | 0.331 | 0.437 | 0.456 | 92 |
| 90%-100% | 0.369 | 0.637 | 0.767 | 0.719 | 753 |
<!-- /visibility -->

More detail, including every partial score and the slowest 5 % of the runs, is in the [dashboard](results/dashboard.html) (download and open it).

## How it works

| Part | What it does |
| --- | --- |
| [`cpp/core.cpp`](cpp/core.cpp) | C++17 rasteriser and nearest-neighbour search, built with CMake |
| [`posebench/objects.py`](posebench/objects.py) | Four machine parts with exact geometry and symmetry groups |
| [`posebench/dataset.py`](posebench/dataset.py) | RGB-D scenes from a seed: clutter, occlusion, light, sensor noise |
| [`posebench/metrics.py`](posebench/metrics.py) | VSD, MSSD, MSPD, ADD, ADD-S, COCO AP, mask IoU |
| [`posebench/model.py`](posebench/model.py) | PyTorch network: class and object coordinates for every pixel, with a loss that knows the symmetries |
| [`posebench/methods.py`](posebench/methods.py) | The methods under test |
| [`posebench/evaluate.py`](posebench/evaluate.py) | Runner, bootstrap intervals, regression check |

**Are the metrics right?** They were compared with the reference implementations: 120 random poses against [`bop_toolkit`](https://github.com/thodan/bop_toolkit) and 30 random detection sets against `pycocotools`. The largest difference was 6 × 10⁻¹⁴. The comparison with `pycocotools` is part of the tests.

**Is the data the same everywhere?** Images are generated, not stored. [`results/manifest.json`](results/manifest.json) holds a SHA-256 checksum of the labels and poses of each split, and the tests check it.

## Run it

```bash
pip install -r requirements.txt matplotlib pytest      # also needs CMake and a C++17 compiler
python -m pytest -q
python -m posebench.evaluate check       # 60 scenes against the published scores, about two minutes
python -m posebench.evaluate run         # everything, about 20 minutes
python -m posebench.train                # optional: train the network again, about one hour on two cores
python -m posebench.report               # tables, figures, dashboard
```

To compare another machine, run `python -m posebench.evaluate run --out results/machines/<name>.json` there and then the report. The dashboard shows all machines.

## Add a method

```python
from posebench.methods import Estimate, register

@register("my-method", inputs="RGB-D")
class MyMethod:
    def __call__(self, rgb, depth):          # uint8 colour image, depth in metres
        return [Estimate(object_id, score, mask, box, rotation, translation)]
```

It then takes part in every table and in the regression check.

## Limits

- The images are synthetic and simple, 160 × 120 pixels. Nothing here says how a method does on real photographs.
- Network and test data come from the same generator, which favours the network.
- Each object appears at most once in a scene.
- The colours of the parts are known to the classical method. With unknown or equal colours it would not work.

## References

- T. Hodaň et al., "BOP Challenge 2020 on 6D Object Localization", *ECCV Workshops*, 2020.
- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", *ECCV*, 2014.
- Z. Li, G. Wang, X. Ji, "CDPN: Coordinates-Based Disentangled Pose Network", *ICCV*, 2019.
- S. Hinterstoisser et al., "Model Based Training, Detection and Pose Estimation of Texture-Less 3D Objects in Heavily Cluttered Scenes", *ACCV*, 2012.
