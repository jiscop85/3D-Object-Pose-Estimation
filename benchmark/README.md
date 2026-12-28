# posebench

A reproducible benchmark for **detection, segmentation and 6D object pose estimation**: seeded data with exact ground truth, the metrics of the BOP and COCO challenges, a plug-in interface for methods, and a check in continuous integration that fails when a score drops.

![Scenes and estimated poses](figures/examples.jpg)

*Top: input. Bottom: outlines of the poses found by the best method. The four scenes were fixed in advance, not picked by result.*

## Results

300 test scenes, one small network (382,000 parameters) against a method without learning, on a CPU:

<!-- leaderboard -->
| Method | Input | Detection AP | Mask IoU | Pose AR (95 % interval) | ADD(-S) < 10 % | Median time |
| --- | --- | --- | --- | --- | --- | --- |
| `coordinates-depth-search` | RGB-D | 0.861 | 0.907 | 0.914 (0.898–0.928) | 93.5% | 999 ms |
| `colour-icp` | RGB-D | 0.647 | 0.831 | 0.885 (0.867–0.901) | 91.1% | 2571 ms |
| `coordinates-depth-icp` | RGB-D | 0.861 | 0.907 | 0.703 (0.683–0.723) | 74.9% | 92 ms |
| `coordinates-depth` | RGB-D | 0.861 | 0.907 | 0.577 (0.558–0.596) | 66.9% | 34 ms |
| `coordinates-pnp` | RGB | 0.861 | 0.907 | 0.325 (0.306–0.343) | 35.4% | 33 ms |
<!-- /leaderboard -->

- **The best method combines both worlds.** `coordinates-depth-search` starts from the network, renders its own result and compares it with the depth image. Where the two disagree, it searches again from 160 rotations, with the same search as the classical method; 10 of these start rotations come from the network's own matches, and the three best results are finished with point-to-plane ICP. This raises the average recall from 0.70 to 0.91.
- **The classical method is a strong baseline.** With the improved search below, `colour-icp` reaches 0.89. Its 95 % interval (0.867–0.901) now overlaps a little with that of the best method (0.898–0.928), so the lead on clean images is small. It needs 2.5 times the time and colours that are known in advance, and it loses much more under colour noise (0.72 against 0.90).
- **Learning alone is not enough for the pose.** Without that check, the network with ICP puts fewer objects within 10 % of their diameter than the classical method.
- **Colour alone is hard at this size.** An object covers about 35 pixels, so one pixel of error moves it by centimetres along the viewing direction.
- **Still open:** objects that are mostly hidden. On the test split the classical method scores higher (0.47 against 0.36), but on 78 such parts of a larger validation split both score 0.26, and the test difference is within chance (see below). Both are poor there, mostly because the search misses a better pose. The bracket is still the weakest part (0.87).

### Why the bracket was the weakest part

`python -m posebench.diagnose` sorts every missed pose on the validation split into one of five causes. It renders the estimate and the true pose and compares both with the depth image: the input, the same scene from a perfect sensor, and from a perfect sensor with four times the resolution.

| Missed brackets on the validation split (72 in all) | First search: 31 | Visible centre: 20 | Starts from the network: 12 | Grown masks: 11 | Point-to-plane finish: 8 |
| --- | --- | --- | --- | --- | --- |
| Segmentation: nothing found, or less than half of the part in the mask | 1 | 1 | 1 | 1 | 1 |
| Search: the true pose explains the depth clearly better | 30 | 19 | 11 | 10 | 7 |
| Sensor noise, resolution, or a view that does not determine the pose | 0 | 0 | 0 | 0 | 0 |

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

### Masks of parts that are mostly hidden

On parts that are less than half visible the classical method was still clearly better (0.34 against 0.21 on the test split). On the validation split there are only 14 such parts. The network missed 10 of them, and 5 of these misses were segmentation: its mask covered less than half of the part. For four of these five, the masks of the classical method, which segments by the known colour, had an IoU of 0.64 to 0.80 with the part. The network is least sure on these parts and gives much of them to the background when each pixel takes its most likely class.

A pixel now joins an object as soon as the background has a probability below 0.8, but only where it touches the mask of the most likely class, as in hysteresis thresholding: the looser pixels can extend a mask, not start one elsewhere. On the validation split ([`results/mask_ablation.json`](results/mask_ablation.json), `python -m posebench.diagnose masks`):

| Pixel joins an object when its object probability is above | Grown from the strict mask | AR | Less than half visible (14) | 90 %–100 % visible (245) | Mask IoU |
| --- | --- | --- | --- | --- | --- |
| most likely class (before) | – | 0.887 | 0.205 | 0.941 | 0.926 |
| 0.3 | no | 0.888 | 0.256 | 0.933 | 0.919 |
| 0.2 | no | 0.887 | 0.318 | 0.930 | 0.900 |
| 0.1 | no | 0.865 | 0.284 | 0.904 | 0.874 |
| 0.3 | yes | 0.889 | 0.256 | 0.937 | 0.923 |
| 0.2 | yes | **0.896** | 0.318 | 0.942 | 0.916 |
| 0.1 | yes | 0.875 | 0.284 | 0.920 | 0.896 |

Without growing, the looser threshold helps the hidden parts as much, but the extra pixels at the edges of visible parts cost as much as it gains. 0.2 with growing was chosen. With 14 hidden parts one part is worth 0.07 in that column, so the column is a rough guide; the choice was made on the AR of all parts. The segmentation misses on the validation split went from 10 to 6, over all four objects.

On the test split, evaluated once after this choice, the average recall went from 0.873 to 0.878, and from 0.212 to 0.283 on parts less than half visible, where the classical method has 0.342: the gap is smaller but not closed. It rose in all six conditions, by 0.005 to 0.019. The gain over all parts is small, and the 95 % intervals of both runs overlap. Two numbers went down: the mask IoU of the network from 0.917 to 0.907, because the looser masks take in some pixels of neighbouring objects, and the bracket from 0.773 to 0.765. The same masks feed the other three network methods, whose AR changed by at most 0.011 in any condition. The median time went from 1085 to 832 ms; as above, times on this machine vary by several hundred ms between runs.

### Finishing the search with point-to-plane ICP

Of the 10 brackets on the validation split that were still search failures, three already had a pose within 10 % of the diameter among the three finalists of the search. Point-to-point ICP had stopped 6 % to 9 % of the diameter (8 to 12 mm) from the truth, and at that distance a wrong pose explained the depth better (agreement 0.80 against 0.72 in one of them). Started from the true pose, the same ICP stays within 1 %, so the truth was a better minimum that the finish did not reach. A likely reason is that the 1000 model points are sparse, and point-to-point matches move only slowly along the flat faces of the part.

The three finalists are now finished with point-to-plane ICP (Chen and Medioni, 1991): each observed point is pulled onto the tangent plane of its nearest point on the model, using 4000 model samples with the normals of their faces. A test starts 6° and 1 cm away from the true pose of three fully visible brackets: point-to-point ICP stops more than 2 % of the diameter away, point-to-plane within 1 %. `colour-icp` uses the same search, so it gets the same finish.

On the validation split ([`results/finish_ablation.json`](results/finish_ablation.json), `python -m posebench.diagnose finish`):

| Method | Observed points for the finish | AR | Bracket AR | Less than half visible (14) | Median time |
| --- | --- | --- | --- | --- | --- |
| `coordinates-depth-search` | none (before) | 0.896 | 0.775 | 0.318 | 893 ms |
| `coordinates-depth-search` | 200 | **0.926** | 0.878 | 0.330 | 945 ms |
| `coordinates-depth-search` | 400 | 0.923 | 0.866 | 0.330 | 1027 ms |
| `coordinates-depth-search` | 1000 | 0.925 | 0.876 | 0.330 | 1071 ms |
| `colour-icp` | none (before) | 0.783 | 0.446 | 0.228 | 2303 ms |
| `colour-icp` | 200 | 0.854 | 0.616 | 0.290 | 2542 ms |

200 observed points were chosen: more did not score higher. The gain is larger than the three repaired brackets, because the average recall also rewards poses that are already within 10 % but now a few millimetres closer, on every object. The missed brackets went from 11 to 8: four were repaired (scenes 33, 49, 65, 83) and one new miss (scene 54) is 11.5 % of the diameter off. One block that is 16 % visible is now missed as well.

On the test split, evaluated once after this choice, `coordinates-depth-search` went from 0.878 to 0.914, the bracket from 0.765 to 0.867, and parts less than half visible from 0.283 to 0.361. It rose in all six conditions, by 0.036 to 0.054. `colour-icp` gained more, from 0.799 to 0.885 (0.055 to 0.093 in the six conditions), the bracket from 0.571 to 0.767, and hidden parts from 0.342 to 0.474. Its detection AP moved from 0.635 to 0.647, because it ranks its detections by the agreement of the pose it found. So the improvement of the search narrows the lead of the network on clean images to 0.029, and on hidden parts the classical method is now further ahead. The three network methods without the search did not change. The median time of the search went from 832 to 999 ms and of `colour-icp` from 1923 to 2571 ms; these runs were on a 2.1 GHz Xeon and the earlier ones on a 2.3 GHz Xeon, so only part of that is the finish.

### Is the classical method really better on mostly hidden parts?

The table below says it is (0.474 against 0.361 on the test split), but only 46 test parts and 14 of the first 100 validation scenes are less than half visible. The validation split was therefore grown to 500 scenes (data version 2, see below), which gives 78 such parts, and both methods that search were run on all of it, one row per part ([`results/hidden.json`](results/hidden.json), `python -m posebench.diagnose hidden`). The difference is paired: both methods on the same parts, with a 95 % interval from resampling whole scenes.

| Split | Visible share | Parts | `coordinates-depth-search` | `colour-icp` | Difference (95 % interval) |
| --- | --- | --- | --- | --- | --- |
| validation, 500 scenes | 10 %–50 % | 78 | 0.259 | 0.259 | 0.000 (−0.075 to 0.068) |
| validation, 500 scenes | 50 %–90 % | 151 | 0.820 | 0.739 | 0.081 (0.022 to 0.141) |
| validation, 500 scenes | 90 %–100 % | 1260 | 0.966 | 0.915 | 0.051 (0.039 to 0.064) |
| test, 300 scenes (reported only) | 10 %–50 % | 46 | 0.361 | 0.474 | −0.112 (−0.249 to 0.027) |

On the larger validation split the two methods are equal on mostly hidden parts, and on the test split the interval of the difference includes zero. So the lead of the classical method on these parts is not shown by the data: with 46 parts it can be chance. What is shown is that both are poor there: about one in four. The test run of this job reproduces the published test numbers exactly (0.361 and 0.474), so the two ways of counting agree.

Where the parts are lost, on the validation split (a miss is 10 % of the diameter or more):

| | `coordinates-depth-search` | `colour-icp` |
| --- | --- | --- |
| misses of the 78 mostly hidden parts | 47 | 51 |
| of these, segmentation (mask covers less than half of the part) | 20 | 28 |
| of these, search (the true pose explains the depth clearly better) | 27 | 23 |
| sensor noise, resolution or ambiguous view | 0 | 0 |

The network's masks are already better than the colour masks on these parts (22 against 30 masks below half of the part). The largest single cause is now the search: 27 parts where a better pose existed. By object the picture is mixed and each group is small (14 to 30 parts): the network is ahead on the bracket (0.114 against 0.046) and the block, the classical method on the pin (0.685 against 0.468). The earlier sections chose their settings on the first 100 validation scenes; they are unchanged and still reproduce with `--scenes 100`.

![Average recall under six conditions](figures/conditions.png)

Noise, blur and darkness change the colour image only. The last two conditions change the depth image only: five times the normal sensor noise, or patches without any reading.

Average recall by object:

<!-- objects -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `coordinates-depth-search` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- | --- |
| bracket | 0.027 | 0.187 | 0.352 | 0.867 | 0.767 | 231 |
| pin | 0.565 | 0.827 | 0.904 | 0.950 | 0.951 | 233 |
| block | 0.273 | 0.571 | 0.716 | 0.924 | 0.924 | 208 |
| flange | 0.433 | 0.726 | 0.844 | 0.915 | 0.902 | 219 |
<!-- /objects -->

By visible share of the object:

<!-- visibility -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `coordinates-depth-search` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- | --- |
| 10%-50% | 0.001 | 0.038 | 0.058 | 0.361 | 0.474 | 46 |
| 50%-90% | 0.112 | 0.328 | 0.442 | 0.832 | 0.734 | 92 |
| 90%-100% | 0.371 | 0.640 | 0.774 | 0.958 | 0.928 | 753 |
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
| [`posebench/diagnose.py`](posebench/diagnose.py) | Cause of every missed pose, and the comparisons that chose the search, mask and ICP settings |

**Are the metrics right?** They were compared with the reference implementations: 120 random poses against [`bop_toolkit`](https://github.com/thodan/bop_toolkit) and 30 random detection sets against `pycocotools`. The largest difference was 6 × 10⁻¹⁴. The comparison with `pycocotools` is part of the tests.

**Is the data the same everywhere?** Images are generated, not stored. [`results/manifest.json`](results/manifest.json) holds a SHA-256 checksum of the labels and poses of each split, and the tests check it.

**Which data were the scores measured on?** [`results/data_versions.json`](results/data_versions.json) lists every version of the splits, what changed and its checksums. Version 2 grew the validation split from 100 to 500 scenes; test and training scenes did not change, and the first 100 validation scenes, on which all comparisons below were made, are those of version 1 (a test checks this). The tests check that the latest version is the one in the code (`DATA_VERSION`), that its checksums are those of the manifest, and that each version changes at least one split. `evaluate manifest` refuses to write checksums that no version describes, the published scores name their data version, and `evaluate check` compares scores of two versions only if the test scenes are the same in both.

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
- Times are from one machine (Intel Xeon, 2.1 GHz, two cores) and only show the order of magnitude. After the point-to-plane finish all five methods were measured again on that machine; the results before it were partly from a 2.3 GHz Xeon.

## References

- T. Hodaň et al., "BOP Challenge 2020 on 6D Object Localization", *ECCV Workshops*, 2020.
- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", *ECCV*, 2014.
- Z. Li, G. Wang, X. Ji, "CDPN: Coordinates-Based Disentangled Pose Network", *ICCV*, 2019.
- Y. Chen, G. Medioni, "Object Modeling by Registration of Multiple Range Images", *ICRA*, 1991.
- S. Hinterstoisser et al., "Model Based Training, Detection and Pose Estimation of Texture-Less 3D Objects in Heavily Cluttered Scenes", *ACCV*, 2012.
