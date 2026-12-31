# Find near-duplicate photos with CLIP

By [Yohannes Azeze (@yazeze2)](https://github.com/yazeze2) · [Python pipeline](src/deduper.py) · [Grouping algorithm](src/similarity.py) · [Example configuration](config.example.yaml)

A burst of photos can capture the same moment with small changes in framing, light or expression. A file hash would treat every shot as different. This project uses [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) to find visually similar photos within a month and group them for review.

In a [recorded run on 22 photos](notebooks/explore_end_to_end.ipynb), CLIP produced one 512-dimensional vector per photo. With a 0.95 threshold, the notebook found **three groups** and moved **four files**. The run shows how the pipeline behaves on one batch. Measuring the false-match rate would require labels for the individual photos.

**The full pipeline moves files.** Start with the in-memory example below. Use a fresh copy of a small, local photo folder for the full run. A high similarity score can still join two pictures you want to keep.

## How three photos become one group

Suppose a burst contains three photos. At a threshold of 0.95, A matches B, and B matches C. A and C fall below the threshold, yet all three belong to the same group because B connects them. The implementation uses union-find to follow those connections.

| Pair | Cosine similarity | Direct match |
| --- | ---: | --- |
| A and B | 0.97 | Yes |
| B and C | 0.96 | Yes |
| A and C | 0.90 | No |

### Try the grouping logic without moving files

From the repository root, use a Python environment with NumPy and PyTorch. Run `cd src`, then start Python. This example uses illustrative scores and requires no photos or model download.

```python
import numpy as np
from similarity import group_duplicates

photos = ["A.jpg", "B.jpg", "C.jpg"]
scores = np.array([
    [1.00, 0.97, 0.90],
    [0.97, 1.00, 0.96],
    [0.90, 0.96, 1.00],
])
print(group_duplicates(scores, photos, threshold=0.95))
# [['A.jpg', 'B.jpg', 'C.jpg']]
print(group_duplicates(scores, photos, threshold=0.97))
# [['A.jpg', 'B.jpg']]
```

At 0.97, C stands alone. The function returns only groups with at least two members.

## Run the photo pipeline on a copy

1. From the repository root in a fresh Python environment, install the [dependencies](requirements.txt). The embedding code uses the tensor output of Transformers 4.x.

   ```sh
   python -m pip install -r requirements.txt "transformers>=4.52,<5"
   ```

2. Copy [config.example.yaml](config.example.yaml) to `config.yaml` in the repository root. Create the top-level `logs/` folder before running. Put copies of at least two JPEG or PNG images in `data/demo-gallery/2024/06/`. A pair of identical copies with different names makes a useful first check.

   ```text
   config.yaml
   logs/
   data/demo-gallery/2024/06/
       A.jpg
       B.jpg
   src/
   ```

3. From the root, run the following commands. The working directory matters because the default configuration and log paths are relative to `src/`. The first model load needs access to the pretrained weights unless they are already cached.

   ```sh
   cd src
   python -c "from deduper import run_deduplication_for_months; run_deduplication_for_months([(2024, 6)])"
   ```

4. Review the files and both CSV summaries before applying any decisions to your own collection.

## What happens to the photos

- [Scan and resize](src/preprocess.py) — The [scanner](src/scan.py) searches each selected month recursively for nonempty JPG, JPEG and PNG files. Readable images become 224 × 224 RGB inputs.
- [Embed and compare](src/embedder.py) — The model runs locally on CUDA when available, otherwise on the CPU. A dot product between normalized image vectors gives their cosine similarity.
- [Group and move](src/file_ops.py) — The first file encountered in each group stays in place. The rest move to the month's `duplicates/` folder. There is no ranking for sharpness or composition.
- **Review the log** — For this example, the paths are `logs/dedupe_log_2024.csv` and `data/demo-gallery/2024/duplicates_summary/dedupe_log.csv`. The logs include file paths. Keep them private. Check console warnings too, since skipped months can appear as “No duplicates found.”

## Limits that matter in practice

Photos in different months are never compared. The pipeline holds a month's images in memory and builds a full similarity matrix. Doubling the photo count quadruples the number of matrix entries. Test the largest month separately before planning a larger run.

A repeat scan also visits `duplicates/`. Start each experiment from a fresh copy. The full runner has no preview mode or automatic undo.
