# posebench

A reproducible benchmark for **detection, segmentation and 6D object pose estimation**: seeded data with exact ground truth, the metrics of the BOP and COCO challenges, a plug-in interface for methods, and a check in continuous integration that fails when a score drops.

![Scenes and estimated poses](figures/examples.jpg)

*Top: input. Bottom: outlines of the poses found by the best method. The four scenes were fixed in advance, not picked by result.*

## Results

300 test scenes, one small network (382,000 parameters) against a method without learning, on a CPU:

<!-- leaderboard -->
| Method | Input | Detection AP | Mask IoU | Pose AR (95 % interval) | ADD(-S) < 10 % | Median time |
| --- | --- | --- | --- | --- | --- | --- |
| `coordinates-depth-search` | RGB-D | 0.870 | 0.921 | 0.940 (0.926–0.952) | 95.5% | 1672 ms |
| `colour-icp` | RGB-D | 0.650 | 0.839 | 0.911 (0.895–0.925) | 93.7% | 6894 ms |
| `coordinates-depth-icp` | RGB-D | 0.861 | 0.907 | 0.703 (0.683–0.723) | 74.9% | 92 ms |
| `coordinates-depth` | RGB-D | 0.861 | 0.907 | 0.577 (0.558–0.596) | 66.9% | 34 ms |
| `coordinates-pnp` | RGB | 0.861 | 0.907 | 0.325 (0.306–0.343) | 35.4% | 33 ms |
<!-- /leaderboard -->

- **The best method combines both worlds.** `coordinates-depth-search` starts from the network, renders its own result and compares it with the depth image. Where the two disagree, it searches again from 160 rotations, with the same search as the classical method; 10 of these start rotations come from the network's own matches, and where a part looks mostly hidden, each rotation is also tried at 8 more positions. The three best results are finished with point-to-plane ICP. Where even that pose does not explain the depth, the next two pieces of the mask are tried as well. This raises the average recall from 0.70 to 0.94.
- **The classical method is a strong baseline.** With the improved search below, `colour-icp` reaches 0.91. On the same test instances the best method is ahead by 0.029 (paired 95 % interval 0.013–0.044), a small but clear lead on clean images. The classical method needs four times the time and colours that are known in advance, and it loses much more under colour noise (0.74 against 0.92).
- **Learning alone is not enough for the pose.** Without that check, the network with ICP puts fewer objects within 10 % of their diameter than the classical method.
- **Colour alone is hard at this size.** An object covers about 35 pixels, so one pixel of error moves it by centimetres along the viewing direction.
- **Mostly hidden parts are no longer lost mainly by the search.** Both methods scored about one in four on them; with more start positions for the search, and with the other pieces of a mask, the network method reaches 0.58 on the test split and 0.60 on 78 such parts of the validation split (see below). Most remaining misses there are masks that cover less than half of the part: the network calls most of a hidden pin background, and that is not changed here.
- **The price is time.** The extra start positions nearly double the median time of the best method (1.0 to 1.7 s) and nearly triple that of the classical one (2.6 to 6.9 s). The bracket is still the weakest part (0.91).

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

The test split said it was (0.474 against 0.361), but only 46 test parts and 14 of the first 100 validation scenes are less than half visible. The validation split was therefore grown to 500 scenes (data version 2, see below), which gives 78 such parts, and both methods that search were run on all of it, one row per part (`python -m posebench.diagnose hidden`; the numbers in this section are from before the extra start positions of the next section, and of the section after it; [`results/hidden.json`](results/hidden.json) holds the latest state, the earlier ones are in its history). The difference is paired: both methods on the same parts, with a 95 % interval from resampling whole scenes.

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

The network's masks are already better than the colour masks on these parts (22 against 30 masks below half of the part). The largest single cause is now the search: 27 parts where a better pose existed. By object the picture is mixed and each group is small (14 to 30 parts): the network is ahead on the bracket (0.114 against 0.046) and the block, the classical method on the pin (0.685 against 0.468). The earlier sections chose their settings on the first 100 validation scenes; they are unchanged and still reproduce with `--scenes 100`, because those jobs switch off what was added after them.

### More start positions for mostly hidden parts

After the work above, the 78 mostly hidden parts of the 500 validation scenes were still missed by `coordinates-depth-search` 47 times, 27 of them by the search. For each of these 27, the search was started once from the true rotation, with the network's mask and observed points (a one-off check, not part of the package; the test below repeats it for the 14 hidden parts of the first 100 scenes). It lost the truth in 24 of them, although ICP started from the true pose kept it in 26. The reason is the start translation: it puts the centre of the visible side of the part on the centre of the observed points, but of a mostly hidden part the camera sees only a piece of that side, and the image does not say which piece. The start was 15 to 60 mm from the true position (median 40 mm); trying to correct it with the rendered pixels that fall inside the mask did not help, because a shift within the image plane leaves those pixels inside the mask.

So the start translation is no longer one guess. Where the part, rendered with the start rotation, would cover at least 1.5 times as many pixels as its mask, the centre of the observed points is also put on 8 points of its visible side, spread as far apart as possible (farthest point sampling), and ICP runs from each. From the true rotation, 25 of the 27 were then found. A test checks the 14 hidden parts of the first 100 validation scenes (9 found without, 14 with) and that no fully visible part of the first 20 scenes gets more than one start at its true rotation. `colour-icp` uses the same search, so it gets the same starts.

Chosen on all 500 validation scenes, because only 78 parts are mostly hidden ([`results/offset_ablation.json`](results/offset_ablation.json), `python -m posebench.diagnose offsets`):

| Method | More positions | Where the part would cover its mask | AR | Less than half visible (78) | 50 %–90 % visible (151) | Bracket AR | Median time | Slowest 5 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `coordinates-depth-search` | 0 (before) | – | 0.914 | 0.259 | 0.820 | 0.854 | 1072 ms | 2.8 s |
| `coordinates-depth-search` | 4 | 2 times | 0.928 | 0.496 | 0.832 | 0.883 | 1325 ms | 5.7 s |
| `coordinates-depth-search` | 8 | 2 times | 0.932 | 0.557 | 0.839 | 0.890 | 1467 ms | 9.9 s |
| `coordinates-depth-search` | 16 | 2 times | 0.932 | 0.554 | 0.839 | 0.895 | 1386 ms | 15.4 s |
| `coordinates-depth-search` | 8 | 1.5 times | **0.935** | 0.572 | 0.860 | 0.906 | 1729 ms | 10.3 s |
| `colour-icp` | 0 (before) | – | 0.862 | 0.259 | 0.739 | 0.694 | 2760 ms | 4.2 s |
| `colour-icp` | 8 | 2 times | 0.887 | 0.491 | 0.818 | 0.752 | 4338 ms | 13.2 s |

8 positions and 1.5 times were chosen; 16 positions did not score higher, and a lower limit than 1.5 was not tried. The differences between the last four settings of the network method are small (0.003 in AR, a few parts). With the chosen setting `colour-icp` scores 0.889 on the validation split ([`results/piece_ablation.json`](results/piece_ablation.json), rows without other pieces). Parts that are fully visible did not change (0.966). These runs shared the two cores of the machine with a second job, so their times are only a rough guide.

The extra starts are expensive because they are not only tried where a part really is hidden: on the first 30 validation scenes about a third of all start rotations (35 % for the network method, 31 % for the classical one) render a larger area than 1.5 times the mask, mostly wrong rotations that show a long side of the part. `colour-icp` searches every object it finds (90 searches in these scenes), the network method only those whose first pose fails its own check (47), so the classical method pays more.

On the test split, evaluated once after this choice:

| | `coordinates-depth-search` before | after | `colour-icp` before | after |
| --- | --- | --- | --- | --- |
| AR, clean | 0.914 | 0.929 | 0.885 | 0.900 |
| less than half visible (46) | 0.361 | 0.508 | 0.474 | 0.505 |
| bracket | 0.867 | 0.891 | 0.767 | 0.802 |
| lowest and highest gain of the six conditions | | 0.009 to 0.016 | | 0.012 to 0.031 |
| median time, clean | 999 ms | 1780 ms | 2571 ms | 7205 ms |

The test runs also ran two at a time on the two cores. On mostly hidden parts the two methods are now equal on the test split as well (paired difference 0.003, −0.160 to 0.166); on the validation split the network method is ahead by 0.081 (−0.025 to 0.192), within chance. On the first 100 validation scenes the missed brackets went from 8 to 5, 4 of them still search failures ([`results/diagnosis.json`](results/diagnosis.json), stage `offsets`; the stage before is `finish`).

Where the mostly hidden parts of the validation split were lost after this step:

| | `coordinates-depth-search` | `colour-icp` |
| --- | --- | --- |
| misses of the 78 mostly hidden parts | 27 (before 47) | 33 (before 51) |
| of these, segmentation (mask covers less than half of the part) | 17 | 24 |
| of these, search (the true pose explains the depth clearly better) | 10 | 9 |
| sensor noise, resolution or ambiguous view | 0 | 0 |

Segmentation is now the larger cause. The clearest group is the pin, where the network's masks miss 7 of the hidden ones and the classical method is ahead (0.699 against 0.484 on 16 parts); the remaining search failures are mostly brackets (9).

### The other pieces of a mask

The 17 segmentation misses of `coordinates-depth-search` above were looked at one by one, with the network's class probabilities and the true labels of the validation split (a one-off check, not part of the package). They fall into three groups:

- **Most of the part is not in the mask (10).** For 6 hidden pins the network calls most of the part background (median background probability 0.48 to 0.91 on the missed pixels); no rule on these probabilities finds them, only better training could (tried [below](#training-with-more-weight-on-mostly-hidden-parts-helps-the-search-on-hidden-parts-costs-the-network-not-published)). For 4 more (2 blocks, 2 brackets) the mask covers a piece of the part and the rest is called background or another part.
- **The mask is the wrong piece (3).** The strict mask of the part has several separate pieces, and the largest is not the part at all but a distractor box of a similar colour: in scene 316 of `val` a piece of 1,029 pixels on a box 28 cm in front of the pin, against 128 pixels on the pin itself. The method takes only the largest piece, so it posed the box.
- **The mask is too large (4).** It covers the part, but also about as many pixels that do not belong to it.

The second group has a simple fix that needs nothing new: the method already checks its pose against the depth image. Where the pose from the largest piece is rejected (agreement below 0.75), the next two pieces of the strict mask with at least 20 pixels are tried too, each grown and searched in the same way, and the pose that explains the depth best is kept. Pieces are never merged, and no other piece is tried where the first pose is accepted, so such parts cost nothing extra. `colour-icp` takes the largest piece of its colour mask in the same way, so it gets the same rule. A test checks three such parts of the validation split (scene 316, the pin; 322, the flange, for the network method; 282, the flange, for the classical one): each is found with the other pieces and missed without them.

Chosen on all 500 validation scenes, only two settings compared, none (as before) and two more pieces ([`results/piece_ablation.json`](results/piece_ablation.json), `python -m posebench.diagnose pieces`; the rows without other pieces are those of [`results/hidden.json`](results/hidden.json) before this change, which the same code reproduces exactly on the 73 scenes with mostly hidden parts; [`results/hidden.json`](results/hidden.json) now holds the rows with two more pieces):

| | `coordinates-depth-search` none | two more | `colour-icp` none | two more |
| --- | --- | --- | --- | --- |
| AR, all 1,489 parts | 0.935 | 0.939 | 0.889 | 0.903 |
| paired difference (95 % interval) | | +0.004 (0.001 to 0.008) | | +0.014 (0.008 to 0.021) |
| less than half visible (78) | 0.572 | 0.600 | 0.491 | 0.512 |
| hidden pins (16) | 0.484 | 0.547 | 0.699 | 0.800 |
| segmentation misses of hidden parts | 17 | 14 | 24 | 24 |
| parts that changed: better / worse | | 9 / 2 | | 26 / 4 |

The gain of the network method is small; 5 of its 9 gains are fully visible parts. In its 2 losses (a bracket in scene 345, a block in scene 459) the first pose was rejected and the pose from another piece was kept, and it was wrong. The classical method gains more; 5 of its 26 gains are fully visible pins. Other numbers of pieces were not tried.

On the test split, evaluated once after this choice:

| | `coordinates-depth-search` before | after | `colour-icp` before | after |
| --- | --- | --- | --- | --- |
| AR, clean | 0.929 | 0.940 | 0.899 | 0.911 |
| paired difference (95 % interval) | | +0.010 (0.003 to 0.018) | | +0.011 (0.005 to 0.018) |
| less than half visible (46) | 0.508 | 0.582 | 0.505 | 0.551 |
| bracket | 0.891 | 0.906 | 0.802 | 0.806 |
| mask IoU | 0.907 | 0.921 | 0.831 | 0.839 |
| lowest and highest change of the six conditions | | +0.008 to +0.012 | | −0.010 to +0.027 |
| median time, clean | 1780 ms | 1672 ms | 7205 ms | 6894 ms |

The network method rose in all six conditions. The classical method fell under colour noise (0.753 to 0.743; the cause was not looked into) and rose in the other five. Detection AP and mask IoU of `coordinates-depth-search` are now a little higher than those of the three network methods without the search, because its mask is the piece whose pose it kept. On clean images the median time did not rise (the clean run of the network method, repeated, took 1679 ms; the times before were measured in other runs, also two jobs on two cores). Under depth noise the network method now takes 5.2 s instead of 4.2 s, and under colour noise the classical one 13.1 s instead of 10.6 s.

On mostly hidden parts the network method and the classical one are still equal within chance, on the test split (paired difference 0.031, −0.119 to 0.192) and on the validation split (0.089, −0.025 to 0.204). Of the 78 mostly hidden parts of the validation split, the network method now misses 25 (14 segmentation, 10 search, 1 ambiguous view), the classical one 31 (24 segmentation, 7 search).

On the first 100 validation scenes the two blocks that were missed are now found, both segmentation misses before; the 5 missed brackets did not change ([`results/diagnosis.json`](results/diagnosis.json), stage `after`).

### Training with more weight on mostly hidden parts (helps the search on hidden parts, costs the network; not published)

The network calls most of several mostly hidden pins background, and no rule on its probabilities finds them (see above). These pixels are few in the training loss: about one training scene in five has a part less than half visible. `python -m posebench.train --hidden-weight 4` counts the pixels of such parts 4 times in the segmentation loss; with weight 1 the loss is the one the published network was trained with, and a test checks both. Only one weight was tried, chosen before any run.

A single training run of each setting would not tell the weight apart from the chance of training, so the published recipe was trained again on the same machine, same seed and same number of steps, as the reference. Each training took about 65 to 75 minutes on two cores. The three networks were compared on all 500 validation scenes, alone and inside `coordinates-depth-search` ([`results/training_ablation.json`](results/training_ablation.json), `python -m posebench.diagnose training --weights A.npz B.npz ...`; the rows of the published network are exactly those of [`results/hidden.json`](results/hidden.json)). The two new networks are not in the repository; training again on another machine gives a somewhat different network. "Called background" counts mostly hidden parts where less than half of the pixels get the part's label, even with the looser labels the masks grow into.

| | published | weight 1, trained again | weight 4 |
| --- | --- | --- | --- |
| **network alone** | | | |
| mostly hidden parts called background (of 78) | 12 (8 pins) | 10 (5 pins) | 3 (3 pins) |
| share of their pixels given to the part, strict labels | 0.615 | 0.623 | 0.738 |
| IoU of the strict labels, all parts | 0.896 | 0.896 | 0.895 |
| **`coordinates-depth-search`** | | | |
| AR, all 1,489 parts | 0.939 | 0.935 | 0.938 |
| paired difference to weight 1 (95 % interval) | +0.004 (−0.003 to 0.012) | | +0.003 (−0.006 to 0.011) |
| less than half visible (78) | 0.600 | 0.594 | 0.631 |
| paired difference to weight 1 (95 % interval) | +0.007 (−0.079 to 0.090) | | +0.037 (−0.042 to 0.115) |
| 50 % to 90 % visible (151) | 0.856 | 0.876 | 0.856 |
| hidden pins (16) | 0.547 | 0.628 | 0.671 |
| segmentation misses of hidden parts | 14 | 16 | 14 |
| parts that changed against weight 1: better / worse | 302 / 293 | | 301 / 264 |

The weight does what it was meant to do in the network: 3 instead of 10 mostly hidden parts are called background, and 74 % instead of 62 % of their pixels get the right label, at almost no cost in IoU. But the poses gain little. On the hidden parts the average recall rose by 0.037 with an interval that includes zero, and on all parts by 0.003, also within chance; two segmentation misses fewer. The difference between the published network and the same recipe trained again is as large (0.004 on all parts, 8 against 5 pins called background, 0.547 against 0.628 on hidden pins), so one run of each setting cannot separate the weight from the chance of training. After this one seed the published network therefore stayed; adopting another network would also mean running all methods and conditions again. What would settle it is several training seeds of each setting, about an hour each.

#### Over three training seeds

**Plan, written down before the runs.** Seeds 1 and 2 of weight 1 and of weight 4 are trained with the same recipe (6,000 steps, same data) and compared on all 500 validation scenes, alone and inside `coordinates-depth-search`, exactly as above. Seed 0 is the pair above. For every seed the paired difference is weight 4 minus weight 1 of the same seed; over all three seeds together the mean of these differences gets its 95 % interval from resampling whole scenes, the same scenes for every seed (`python -m posebench.diagnose seeds --runs A.json B.json ...` -> `results/seed_ablation.json`). Weight 4 is adopted only if all three hold: the pooled difference on mostly hidden parts is above zero with its whole interval, weight 4 is ahead on them for at least two of the three seeds, and the pooled difference on all parts is not below zero. If it is adopted, the published network is replaced by the weight-4 network of the seed closest to the pooled result and every method and condition is run again on `test`; if not, the published network stays. The test split is not looked at for this choice.

**Result.** The four new trainings took 53 to 60 minutes each on two cores. Seed 0 is the pair of the table above; seeds 1 and 2 were trained and run in a later session on a machine of the same kind. All rows are in [`results/seed_ablation.json`](results/seed_ablation.json).

| | seed 0: weight 1 / 4 | seed 1: weight 1 / 4 | seed 2: weight 1 / 4 |
| --- | --- | --- | --- |
| **network alone** | | | |
| mostly hidden parts called background (of 78) | 10 / 3 | 9 / 2 | 9 / 5 |
| share of their pixels given to the part, strict labels | 0.623 / 0.738 | 0.655 / 0.761 | 0.646 / 0.754 |
| **`coordinates-depth-search`** | | | |
| AR, less than half visible (78) | 0.594 / 0.631 | 0.585 / 0.611 | 0.576 / 0.633 |
| paired difference, weight 4 minus weight 1 | +0.037 (−0.042 to 0.115) | +0.026 (−0.057 to 0.112) | +0.057 (−0.010 to 0.129) |
| AR, all 1,489 parts | 0.935 / 0.938 | 0.934 / 0.934 | 0.935 / 0.941 |
| paired difference, weight 4 minus weight 1 | +0.003 (−0.006 to 0.011) | +0.000 (−0.007 to 0.007) | +0.006 (−0.001 to 0.013) |
| segmentation misses of hidden parts | 16 / 14 | 17 / 10 | 20 / 11 |

Over the three seeds together the difference on mostly hidden parts is **+0.040 (+0.0004 to 0.082)**, and on all parts +0.003 (−0.001 to 0.007); on parts 50 % to 90 % visible it is −0.004 (−0.026 to 0.016), on those at least 90 % visible +0.001 (−0.002 to 0.005). In the network alone weight 4 did its job for every seed: 2 to 5 instead of 9 or 10 mostly hidden parts called background, 11 points more of their pixels. Weight 4 is ahead on the hidden parts for all three seeds, and the gain between seeds (0.026 to 0.057) is larger than the spread of weight 1 between seeds (0.576 to 0.594). By the rule written down above, **weight 4 is adopted**.

Said plainly: the lower end of the interval is only just above zero (0.0004; 0.0009 with 10,000 resamplings instead of 2,000), so the gain on hidden parts is small and near the edge of what 78 parts per seed can show. The gain on all parts is within chance; it is not a loss. The first version of `diagnose seeds` applied the rule to the rounded interval (0.000) and said "not adopted"; the rule was written for the interval itself, so the code now uses the unrounded values, and a test checks this.

The plan names the weight-4 network of the seed closest to the pooled result. That is seed 0 (+0.037), but it was not kept; of the two that were, seed 1 (+0.026) is closer than seed 2 (+0.057). It is kept as [`results/hidden_weight_4_seed_1.npz`](results/hidden_weight_4_seed_1.npz) (0.7 MB, the size of the published network), so that the next step runs exactly the network compared here. The rule looked at `coordinates-depth-search` only. Running everything with this network showed what it had left out (below).

#### Run on everything: not published

With the seed-1 network of weight 4 in place of the published one, all four methods that use the network were run on all 300 test scenes under all six conditions, and both methods that search on the test instances (commands and all rows in [`results/publication_check.json`](results/publication_check.json); processor 2.30 GHz instead of 2.10 GHz for the published run). `colour-icp` does not use the network and was not run again: its 891 rows on the clean test split came out identical.

| AR on `test`, clean | published | weight 4, seed 1 |
| --- | --- | --- |
| `coordinates-depth-search` | 0.940 | 0.938; paired −0.001 (−0.013 to 0.011) |
| … less than half visible (46) | 0.582 | 0.621; paired +0.040 (−0.089 to 0.161) |
| … 50 % to 90 % visible (92) | 0.897 | 0.866; paired −0.031 (−0.080 to 0.020) |
| `coordinates-depth-icp` | 0.703 | 0.674 |
| `coordinates-depth` | 0.577 | 0.549 |
| `coordinates-pnp` | 0.325 | 0.292 |
| detection AP / mask IoU of the network | 0.861 / 0.907 | 0.857 / 0.898 |

Over all six conditions the search is ahead in two (colour noise +0.008, depth noise +0.009) and behind in four (by 0.001 to 0.013, most under blur); the three methods without a search are behind in all 18 cells, by 0.005 to 0.032.

This loss of the plain methods was first seen here, on `test`. It was then checked on `val`, where the choice has to be made (`python -m posebench.diagnose plain --weights ...`, [`results/plain_methods.json`](results/plain_methods.json), all 500 scenes, clean):

| AR on `val` | published | weight 1, seed 1 | weight 4, seed 1 | weight 1, seed 2 | weight 4, seed 2 |
| --- | --- | --- | --- | --- | --- |
| `coordinates-depth-icp` | 0.707 | 0.702 | 0.694 | 0.700 | 0.695 |
| `coordinates-depth` | 0.583 | 0.581 | 0.562 | 0.588 | 0.586 |
| `coordinates-pnp` | 0.331 | 0.327 | 0.312 | 0.338 | 0.335 |

For both seeds weight 4 is behind weight 1 of the same seed in all three methods (by 0.008 to 0.019 for seed 1, 0.002 to 0.005 for seed 2). The weight moves the network's effort from the coordinates to the labels of hidden pixels; the search repairs poorer coordinates, the plain methods cannot. So the network was not replaced: on the headline method it changes nothing measurable on `test`, and it makes the three plain methods worse on both splits. This was decided with the owner after these runs. The published network and every published score stay as they were; the weight-4 network stays in [`results/hidden_weight_4_seed_1.npz`](results/hidden_weight_4_seed_1.npz), and a test checks that it gives the rows of `results/seed_ablation.json`. The lesson for the next comparison of networks: its rule has to name every method that uses the network, not only the best one.

![Average recall under six conditions](figures/conditions.png)

Noise, blur and darkness change the colour image only. The last two conditions change the depth image only: five times the normal sensor noise, or patches without any reading.

Average recall by object:

<!-- objects -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `coordinates-depth-search` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- | --- |
| bracket | 0.027 | 0.187 | 0.352 | 0.906 | 0.806 | 231 |
| pin | 0.565 | 0.827 | 0.904 | 0.954 | 0.978 | 233 |
| block | 0.273 | 0.571 | 0.716 | 0.960 | 0.927 | 208 |
| flange | 0.433 | 0.726 | 0.844 | 0.942 | 0.934 | 219 |
<!-- /objects -->

By visible share of the object:

<!-- visibility -->
| | `coordinates-pnp` | `coordinates-depth` | `coordinates-depth-icp` | `coordinates-depth-search` | `colour-icp` | Instances |
| --- | --- | --- | --- | --- | --- | --- |
| 10%-50% | 0.001 | 0.038 | 0.058 | 0.582 | 0.551 | 46 |
| 50%-90% | 0.112 | 0.328 | 0.442 | 0.897 | 0.832 | 92 |
| 90%-100% | 0.371 | 0.640 | 0.774 | 0.967 | 0.942 | 753 |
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
| [`posebench/diagnose.py`](posebench/diagnose.py) | Cause of every missed pose, and the comparisons that chose the search, mask, ICP and start settings |

**Are the metrics right?** They were compared with the reference implementations: 120 random poses against [`bop_toolkit`](https://github.com/thodan/bop_toolkit) and 30 random detection sets against `pycocotools`. The largest difference was 6 × 10⁻¹⁴. The comparison with `pycocotools` is part of the tests.

**Is the data the same everywhere?** Images are generated, not stored. [`results/manifest.json`](results/manifest.json) holds a SHA-256 checksum of the labels and poses of each split, and the tests check it.

**Which data were the scores measured on?** [`results/data_versions.json`](results/data_versions.json) lists every version of the splits, what changed and its checksums. Version 2 grew the validation split from 100 to 500 scenes; test and training scenes did not change, and the first 100 validation scenes, on which all comparisons below were made, are those of version 1 (a test checks this). The tests check that the latest version is the one in the code (`DATA_VERSION`), that its checksums are those of the manifest, and that each version changes at least one split. `evaluate manifest` refuses to write checksums that no version describes, the published scores name their data version, and `evaluate check` compares scores of two versions only if the test scenes are the same in both.

## Run it

```bash
pip install -r requirements.txt matplotlib pytest      # also needs CMake and a C++17 compiler
python -m pytest -q
python -m posebench.evaluate check       # 60 scenes against the published scores, about twelve minutes
python -m posebench.evaluate run         # everything, about six to seven hours on one core
python -m posebench.train                # optional: train the network again, about one hour on two cores
python -m posebench.train --hidden-weight 4 --out other.npz   # the variant compared below, not the published one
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
- Times are from one machine (Intel Xeon, 2.1 GHz, two cores) and only show the order of magnitude. After the point-to-plane finish all five methods were measured again on that machine; the results before it were partly from a 2.3 GHz Xeon. The two methods that search were measured again after the extra start positions, two runs at a time, one on each core, and again after the other pieces of a mask.

## References

- T. Hodaň et al., "BOP Challenge 2020 on 6D Object Localization", *ECCV Workshops*, 2020.
- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", *ECCV*, 2014.
- Z. Li, G. Wang, X. Ji, "CDPN: Coordinates-Based Disentangled Pose Network", *ICCV*, 2019.
- Y. Chen, G. Medioni, "Object Modeling by Registration of Multiple Range Images", *ICRA*, 1991.
- S. Hinterstoisser et al., "Model Based Training, Detection and Pose Estimation of Texture-Less 3D Objects in Heavily Cluttered Scenes", *ACCV*, 2012.
