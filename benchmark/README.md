# posebench

A reproducible benchmark for **detection, segmentation and 6D object pose estimation**: seeded data with exact ground truth, the metrics of the BOP and COCO challenges, a plug-in interface for methods, and a check in continuous integration that fails when a score drops.

![Scenes and estimated poses](figures/examples.jpg)

*Top: input. Bottom: outlines of the poses found by the best method. The four scenes were fixed in advance, not picked by result.*

## Results

300 test scenes, one small network (382,000 parameters) against a method without learning, on a CPU:

<!-- leaderboard -->
| Method | Input | Detection AP | Mask IoU | Pose AR (95 % interval) | ADD(-S) < 10 % | Median time |
| --- | --- | --- | --- | --- | --- | --- |
| `coordinates-depth-search` | RGB-D | 0.856 | 0.917 | 0.801 (0.783–0.819) | 86.4% | 451 ms |
| `coordinates-depth-icp` | RGB-D | 0.856 | 0.917 | 0.697 (0.677–0.718) | 73.9% | 128 ms |
| `colour-icp` | RGB-D | 0.622 | 0.831 | 0.666 (0.643–0.687) | 80.6% | 726 ms |
| `coordinates-depth` | RGB-D | 0.856 | 0.917 | 0.574 (0.556–0.592) | 66.5% | 36 ms |
| `coordinates-pnp` | RGB | 0.856 | 0.917 | 0.326 (0.308–0.344) | 35.5% | 28 ms |
<!-- /leaderboard -->

- **The best method combines both worlds.** `coordinates-depth-search` starts from the network, renders its own result and compares it with the depth image. Where the two disagree, it searches again from 40 rotations, as the classical method does. This raises the average recall from 0.70 to 0.80 and is still faster than the classical method.
- **Learning alone is not enough for the pose.** Without that check, the network with ICP has a slightly higher average recall than the classical method, but the intervals overlap, and it puts fewer objects within 10 % of their diameter.
- **Colour alone is hard at this size.** An object covers about 35 pixels, so one pixel of error moves it by centimetres along the viewing direction.
- **Still open:** the bracket, the only part without any symmetry, and objects that are mostly hidden.

The weakness that led to the search first showed in the test results of the other methods. The search itself was developed on the validation split only, where its acceptance limit was chosen, and then evaluated on the test split.

![Average recall under six conditions](figures/conditions.png)

Noise, blur and darkness change the colour image only. The last two conditions change the depth image only: five times the normal sensor noise, or patches without any reading.

Average recall by object:

<!-- objects -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `coordinates-depth-search` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- | --- |
| bracket | 0.024 | 0.185 | 0.341 | 0.570 | 0.441 | 231 |
| pin | 0.561 | 0.825 | 0.901 | 0.916 | 0.824 | 233 |
| block | 0.287 | 0.563 | 0.707 | 0.850 | 0.683 | 208 |
| flange | 0.433 | 0.729 | 0.846 | 0.876 | 0.718 | 219 |
<!-- /objects -->

By visible share of the object:

<!-- visibility -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `coordinates-depth-search` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- | --- |
| 10%-50% | 0.004 | 0.036 | 0.066 | 0.173 | 0.217 | 46 |
| 50%-90% | 0.126 | 0.331 | 0.437 | 0.610 | 0.456 | 92 |
| 90%-100% | 0.370 | 0.637 | 0.767 | 0.863 | 0.719 | 753 |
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
| [`posebench/runtime.py`](posebench/runtime.py) | The network in PyTorch or ONNX Runtime, with the same output |
| [`posebench/bop.py`](posebench/bop.py) | Writes splits and results in the format of the BOP challenge |
| [`posebench/evaluate.py`](posebench/evaluate.py) | Runner, bootstrap intervals, regression check |

**Are the metrics right?** They were compared with the reference implementations: 120 random poses against [`bop_toolkit`](https://github.com/thodan/bop_toolkit) and 30 random detection sets against `pycocotools`. The largest difference was 6 × 10⁻¹⁴. The comparison with `pycocotools` is part of the tests.

**Is the data the same everywhere?** Images are generated, not stored. [`results/manifest.json`](results/manifest.json) holds a SHA-256 checksum of the labels and poses of each split, and the tests check it.

## Run it

```bash
pip install -r requirements.txt matplotlib pytest      # also needs CMake and a C++17 compiler
python -m pytest -q
python -m posebench.evaluate check       # 60 scenes against the published scores, about three minutes
python -m posebench.evaluate run         # everything, about 45 minutes
python -m posebench.train                # optional: train the network again, about one hour on two cores
python -m posebench.report               # tables, figures, dashboard
```

To compare another machine, run `python -m posebench.evaluate run --out results/machines/<name>.json` there and then the report. The dashboard shows all machines.

### ONNX Runtime

`python -m posebench.runtime` exports the network and compares both runtimes. The outputs differ by at most 6e-06. Median time of the network alone:

| | torch, 1 thread | onnx, 1 thread | torch, 2 threads | onnx, 2 threads |
| --- | --- | --- | --- | --- |
| ms | 16.9 | 15.1 | 11.8 | 8.7 |

With `--runtime onnx`, `evaluate` runs without PyTorch.

### BOP format

```bash
python -m posebench.bop export --split val --out bop/posebench          # images, masks, poses, models
python -m posebench.bop results --split val --out method_posebench-val.csv
```

Where the official `bop_toolkit` is installed, the tests load these files with it.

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
