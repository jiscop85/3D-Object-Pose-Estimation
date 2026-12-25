# posebench

A reproducible benchmark for **detection, segmentation and 6D object pose estimation**: seeded data with exact ground truth, the metrics of the BOP and COCO challenges, a plug-in interface for methods, and a check in continuous integration that fails when a score drops.

![Scenes and estimated poses](figures/examples.jpg)

*Top: input. Bottom: outlines of the poses found by the best method. The four scenes were fixed in advance, not picked by result.*

## Results

300 test scenes, one small network (382,000 parameters) against a method without learning, on a CPU:

<!-- leaderboard -->
| Method | Input | Detection AP | Mask IoU | Pose AR (95 % interval) | ADD(-S) < 10 % | Median time |
| --- | --- | --- | --- | --- | --- | --- |
| `coordinates-depth-search` | RGB-D | 0.856 | 0.917 | 0.873 (0.856–0.889) | 91.4% | 1085 ms |
| `colour-icp` | RGB-D | 0.635 | 0.831 | 0.799 (0.781–0.816) | 88.2% | 1923 ms |
| `coordinates-depth-icp` | RGB-D | 0.856 | 0.917 | 0.697 (0.677–0.718) | 73.9% | 88 ms |
| `coordinates-depth` | RGB-D | 0.856 | 0.917 | 0.574 (0.556–0.592) | 66.5% | 30 ms |
| `coordinates-pnp` | RGB | 0.856 | 0.917 | 0.326 (0.308–0.344) | 35.5% | 26 ms |
<!-- /leaderboard -->

- **The best method combines both worlds.** `coordinates-depth-search` starts from the network, renders its own result and compares it with the depth image. Where the two disagree, it searches again from 160 rotations, with the same search as the classical method; 10 of these start rotations come from the network's own matches. This raises the average recall from 0.70 to 0.87.
- **The classical method is a strong baseline.** With the improved search below, `colour-icp` reaches 0.80, and its interval does not overlap with that of the best method. It needs twice the time and colours that are known in advance.
- **Learning alone is not enough for the pose.** Without that check, the network with ICP puts fewer objects within 10 % of their diameter than the classical method.
- **Colour alone is hard at this size.** An object covers about 35 pixels, so one pixel of error moves it by centimetres along the viewing direction.
- **Still open:** objects that are mostly hidden, where the classical method is still better (0.34 against 0.21), and the bracket, which is still the weakest part.

### Why the bracket was the weakest part

`python -m posebench.diagnose` sorts every missed pose on the validation split into one of five causes. It renders the estimate and the true pose and compares both with the depth image: the input, the same scene from a perfect sensor, and from a perfect sensor with four times the resolution.

| Missed brackets on the validation split (72 in all) | First search: 31 | Visible centre: 20 | Starts from the network: 12 |
| --- | --- | --- | --- |
| Segmentation: nothing found, or less than half of the part in the mask | 1 | 1 | 1 |
| Search: the true pose explains the depth clearly better | 30 | 19 | 11 |
| Sensor noise, resolution, or a view that does not determine the pose | 0 | 0 | 0 |

So the views were not ambiguous, and more pixels would not have helped: a better pose existed, and the search did not find it. In all 30 cases the method knew this, because its own check was below the limit and the search had run. Started even from the true rotation, the search lost it 29 times out of 30. It placed the origin of the part just behind the observed points, and for the bent bracket the origin is not even inside the part. Each start of the search now places the part so that the centre of what the camera would see lies on the centre of the observed points.

Then the number of start rotations, on the validation split ([`results/search_ablation.json`](results/search_ablation.json)):

| Start translation | Rotations | AR | Bracket AR | Median time |
| --- | --- | --- | --- | --- |
| origin behind the points (before) | 40 | 0.791 | 0.482 | 231 ms |
| origin behind the points | 160 | 0.831 | 0.568 | 634 ms |
| visible centre | 40 | 0.804 | 0.484 | 247 ms |
| visible centre | 160 | 0.856 | 0.645 | 730 ms |
| visible centre | 320 | 0.870 | 0.697 | 1354 ms |

The new start alone helps little with 40 rotations, because few of them start close enough to the truth; together with more rotations it adds 0.025 to 0.04. 160 rotations were chosen: 320 double the time for another 0.014. The classical method uses the same search and the same number of rotations. On the test split, evaluated once after these choices, the bracket went from 0.570 to 0.702 and from 0.441 to 0.571 with the classical method. The remaining 19 misses on the validation split were still search failures, so better starts were the next lever.

### Start rotations from the network

For the 19 brackets that were still missed, the nearest of the 160 random start rotations was 16° to 47° from the truth: too far for ICP to find it. Yet in six of them the rotation of the network's single best fit was within about 20° of the truth, and the method still missed them. The network's coordinates on these brackets are 2 to 7 cm off (median of each part), so the single best RANSAC fit is not the only useful one. The search now takes the rotations of the RANSAC samples of four matches that explain most matches within 2 cm, keeps 10 of them that are at least 30° apart, and fills the rest of the 160 starts with random rotations. The budget stays the same as for the classical method, which has no network to ask.

On the validation split ([`results/start_ablation.json`](results/start_ablation.json), `python -m posebench.diagnose starts`):

| Starts from the network | All starts | AR | Bracket AR | Median time |
| --- | --- | --- | --- | --- |
| 0 (before) | 160 | 0.856 | 0.645 | 1145 ms |
| 10 | 160 | 0.887 | 0.764 | 1038 ms |
| 10, each also turned by half a turn (40) | 160 | 0.884 | 0.766 | 1071 ms |
| 20 | 160 | 0.886 | 0.758 | 997 ms |
| 40 | 160 | 0.888 | 0.769 | 1301 ms |
| 10 | 40 | 0.852 | 0.674 | 373 ms |
| 10 | 80 | 0.873 | 0.712 | 614 ms |

10 starts from the network were chosen: 20 or 40 do not score higher. Turning each by half a turn about the object axes brings a start within 30° of the truth for 64 of the 72 brackets instead of 53 (a test checks this), because the network sometimes swaps the ends of the part; but it did not raise the score, so it is off. With only 80 starts in all, the search is better than before with 160 and takes about half the time. The times in this table vary by up to 400 ms between runs of the same setting on this shared machine, so they only show the order of magnitude.

On the test split, evaluated once after these choices, the average recall went from 0.855 to 0.873 and the bracket from 0.702 to 0.773. It rose in all six conditions, by 0.015 to 0.022. Objects that are less than half visible did not gain (0.218 to 0.212). The median time went from 977 to 1085 ms, within the spread seen on the validation split. Of the brackets on the validation split, 11 are still search failures; they are the next lever.

![Average recall under six conditions](figures/conditions.png)

Noise, blur and darkness change the colour image only. The last two conditions change the depth image only: five times the normal sensor noise, or patches without any reading.

Average recall by object:

<!-- objects -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `coordinates-depth-search` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- | --- |
| bracket | 0.024 | 0.185 | 0.341 | 0.773 | 0.571 | 231 |
| pin | 0.561 | 0.825 | 0.901 | 0.931 | 0.934 | 233 |
| block | 0.287 | 0.563 | 0.707 | 0.904 | 0.839 | 208 |
| flange | 0.433 | 0.729 | 0.846 | 0.888 | 0.858 | 219 |
<!-- /objects -->

By visible share of the object:

<!-- visibility -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `coordinates-depth-search` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- | --- |
| 10%-50% | 0.004 | 0.036 | 0.066 | 0.212 | 0.342 | 46 |
| 50%-90% | 0.126 | 0.331 | 0.437 | 0.735 | 0.634 | 92 |
| 90%-100% | 0.370 | 0.637 | 0.767 | 0.930 | 0.847 | 753 |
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
| [`posebench/diagnose.py`](posebench/diagnose.py) | Cause of every missed pose, and the comparison that chose the search settings |

**Are the metrics right?** They were compared with the reference implementations: 120 random poses against [`bop_toolkit`](https://github.com/thodan/bop_toolkit) and 30 random detection sets against `pycocotools`. The largest difference was 6 × 10⁻¹⁴. The comparison with `pycocotools` is part of the tests.

**Is the data the same everywhere?** Images are generated, not stored. [`results/manifest.json`](results/manifest.json) holds a SHA-256 checksum of the labels and poses of each split, and the tests check it.

**Which data were the scores measured on?** [`results/data_versions.json`](results/data_versions.json) lists every version of the splits, what changed and its checksums; so far there is only version 1. The tests check that the latest version is the one in the code (`DATA_VERSION`), that its checksums are those of the manifest, and that each version changes at least one split. `evaluate manifest` refuses to write checksums that no version describes, the published scores name their data version, and `evaluate check` refuses to compare scores from different versions.

## Run it

```bash
pip install -r requirements.txt matplotlib pytest      # also needs CMake and a C++17 compiler
python -m pytest -q
python -m posebench.evaluate check       # 60 scenes against the published scores, about three minutes
python -m posebench.evaluate run         # everything, about three hours
python -m posebench.train                # optional: train the network again, about one hour on two cores
python -m posebench.report               # tables, figures, dashboard
python -m posebench.diagnose             # why poses are missed, on the validation split, about one minute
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
- Times are from one machine (Intel Xeon, 2.3 GHz, two cores) and only show the order of magnitude. The earlier results were measured on a 2.1 GHz Xeon. After the change to the start rotations only `coordinates-depth-search` was measured again; the other methods did not change.

## References

- T. Hodaň et al., "BOP Challenge 2020 on 6D Object Localization", *ECCV Workshops*, 2020.
- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", *ECCV*, 2014.
- Z. Li, G. Wang, X. Ji, "CDPN: Coordinates-Based Disentangled Pose Network", *ICCV*, 2019.
- S. Hinterstoisser et al., "Model Based Training, Detection and Pose Estimation of Texture-Less 3D Objects in Heavily Cluttered Scenes", *ACCV*, 2012.
