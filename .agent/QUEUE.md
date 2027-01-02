# Work queue

One project at a time. The next one starts when the previous one is finished, tested and documented.
Each step is one meaningful change with its test. No commits for the sake of a count.

## 1. Benchmark for detection, segmentation and 6D pose (branch `feat/pose-benchmark`)
- [x] C++ core, metrics checked against bop_toolkit and pycocotools, seeded data, network, classical baseline, dashboard, CI
- [x] Search from several rotations where the rendered pose does not explain the depth: AR 0.70 -> 0.80 on `test`
- [x] The bracket is still the weakest object; find out why: neither ambiguous views nor resolution, but the search (start translation). Fixed: bracket AR 0.570 -> 0.702 on `test`, all methods 0.801 -> 0.855
- [x] The remaining bracket misses (19 of 72 on `val`) are still search failures: 10 of the 160 start rotations now come from the network's matches. `val` AR 0.856 -> 0.887, missed brackets 20 -> 12; `test` AR 0.855 -> 0.873, bracket 0.702 -> 0.773 (branch `feat/network-starts`)
- [x] Parts less than half visible: the network's masks missed most of them. Masks now grow into pixels with background probability below 0.8 where they touch the strict mask. `val` AR 0.887 -> 0.896, segmentation misses 10 -> 6; `test` AR 0.873 -> 0.878, hidden parts 0.212 -> 0.283 (classical 0.342) (branch `feat/network-starts`)
- [x] 3 of the 10 remaining bracket search failures had the right pose among the finalists, but point-to-point ICP stopped 8-12 mm short. Finalists are now finished with point-to-plane ICP, in both methods that search. `val` AR 0.896 -> 0.926, missed brackets 11 -> 8; `test` AR 0.878 -> 0.914, bracket 0.765 -> 0.867; colour-icp 0.799 -> 0.885 (branch `feat/network-starts`)
- [x] Is the classical method really ahead on hidden parts (0.47 against 0.36 on `test`, 46 parts)? `val` grown to 500 scenes (data version 2, first 100 unchanged): on its 78 hidden parts both score 0.259, paired difference 0.000 (-0.075 to 0.068); on `test` -0.112 (-0.249 to 0.027), within chance. Both are poor there; misses of the search method: 27 search, 20 segmentation (branch `feat/network-starts`)
- [x] Hidden parts, search failures: 27 of the 78 on the 500-scene `val` had a better pose that the search did not find. Cause: the start translation, because only a piece of the visible side is seen (15-60 mm off; from the true rotation the truth was lost 24 times). Where a part would cover 1.5 times its mask, 8 more start positions. `val` AR 0.914 -> 0.935, hidden 0.259 -> 0.572; `test` AR 0.914 -> 0.929, hidden 0.361 -> 0.508, colour-icp 0.885 -> 0.900. Median time 1.0 -> 1.8 s, colour-icp 2.6 -> 7.2 s (branch `feat/hidden-starts`)
- [x] Hidden parts, segmentation (17 of 27 misses on `val`): 10 masks miss most of the part (6 pins called background), 3 are the wrong piece (a distractor of similar colour is the largest piece), 4 are too large. Where the first pose is rejected, the next 2 mask pieces are tried, in both methods that search. `val` AR 0.935 -> 0.939 (+0.004, 0.001-0.008), hidden 0.572 -> 0.600, colour-icp 0.889 -> 0.903; `test` AR 0.929 -> 0.940, hidden 0.508 -> 0.582, colour-icp 0.899 -> 0.911 (but noise 0.753 -> 0.743) (branch `feat/hidden-starts`)
- [x] Hidden pins the network calls background: pixels of mostly hidden parts weighted 4 times in the segmentation loss (`train --hidden-weight`), against the published recipe trained again on the same machine, on all 500 `val` scenes. Network alone: mostly hidden parts called background 10 -> 3, their pixels found 0.62 -> 0.74; `coordinates-depth-search` AR +0.003 (-0.006 to 0.011), hidden +0.037 (-0.042 to 0.115), both within chance and as large as the gap between two trainings of the same recipe. Not adopted; the published network stays (branch `feat/hidden-pin-training`)
- [x] Separate the loss weight from the chance of training: seeds 1 and 2 of weight 1 and of weight 4 (53-60 min each), compared on all 500 `val` scenes with a rule written down before the runs. Over three seeds, hidden parts +0.040 (+0.0004 to 0.082), all parts +0.003 (-0.001 to 0.007); weight 4 ahead on hidden parts for 3 of 3 seeds, called background 9-10 -> 2-5. Adopted, only just; the seed-1 network is kept as `results/hidden_weight_4_seed_1.npz` (branch `feat/seed-training`)
- [x] Publish the adopted network? Run on everything on `test` (all conditions, 4 network methods): search unchanged (clean 0.940 -> 0.938, paired -0.001, -0.013 to 0.011; hidden +0.040 within chance), but the three plain methods lose 0.005-0.032 in all 18 cells; checked on `val`: weight 4 behind weight 1 of the same seed in all three plain methods for both seeds. Not published, decided with the owner; `results/publication_check.json`, `diagnose plain` (branch `feat/publish-hidden-weight`)
- [ ] Masks that are too large (4 hidden parts on `val`): trim pixels whose depth cannot belong to the posed part, then pose again; also find out why `colour-icp` fell under colour noise with the other pieces
- [ ] The extra start positions cost time: about a third of all start rotations trigger them, mostly wrong ones; try them only for the best rotations after a first pass, compared on `val` for AR and time
- [ ] 4 brackets on the first 100 `val` scenes are still search failures (was 7); the looser masks still cost mask IoU (0.917 -> 0.907)
- [x] BOP-format writer (`scene_gt.json`, `scene_camera.json`, results CSV), tested against `bop_toolkit`
- [x] ONNX export of the network with equal outputs, and its latency as a second hardware/runtime target in the dashboard
- [x] Depth degradation conditions (missing patches, stronger noise)
- [x] Data versioning: `results/data_versions.json`, checked together with the checksums; published scores name their data version

## 2. ROS 2 pick-and-place in simulation (starts after 1; new repository only if the owner creates it)
- [ ] C++ behaviour tree or state machine core without ROS dependency, with unit tests
- [ ] ROS 2 Jazzy node around it, built and tested in CI with the official container
- [ ] Perception node that wraps a method from the benchmark
- [ ] Simulated arm: motion plan around an obstacle, grasp from the estimated pose, recovery after a failed grasp
- [ ] Integration test that reruns the task after any component changes and records the cause of each failure
