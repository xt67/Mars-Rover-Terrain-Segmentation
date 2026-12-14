<h1 align="center">Mars Rover Terrain Segmentation</h1>
<p align="center"><strong>DeepLabV3+ · ResNet-50 · AI4MARS</strong></p>
<p align="center"><a href="https://mars-rover-terrain-segmentation.streamlit.app/"><b>Inspect a terrain mask ↗</b></a></p>

![Mars terrain segmentation example](https://github.com/user-attachments/assets/7ea32937-23fd-47a5-a517-4e5c106dd7ac)

Explore a rover image one pixel at a time. Compare the color overlay with the original scene or download the raw mask for analysis.

**Terrain classes** · Soil · Bedrock · Sand · Big rock

The included synthetic example demonstrates the interface. Predictions on new images require a trained DeepLabV3+ checkpoint with a ResNet-50 encoder.

## How to read a prediction

Instead of assigning one label to the whole scene, semantic segmentation assigns a terrain class to each pixel. A single frame can contain all four classes.

| View | What to inspect |
| --- | --- |
| Rover image | Find an area where sand meets rock or a shadow crosses the surface. |
| Overlay | Check whether predicted boundaries follow the visible terrain. |
| Raw mask | Use the class IDs for pixel counts or comparison with annotated masks. |

When evaluating a trained checkpoint, inspect results for each class separately. A strong score on soil can hide missed rocks.

## Run locally

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Train and evaluate

Prepare the dataset using the technical notes below. Then run the training and evaluation commands from the repository root.

```sh
python -m mars_terrain.train --epochs 20 --batch-size 4 --size 256
python -m mars_terrain.evaluate --checkpoint runs/mars/best.pt
python -m mars_terrain.predict input/rover.jpg --checkpoint runs/mars/best.pt
```

[AI4MARS dataset](https://huggingface.co/datasets/hassanjbara/AI4MARS) ·
[Detailed setup and technical notes](https://github.com/xt67/Mars-Rover-Terrain-Segmentation/blob/74ea8646367b6f7697f54e1428c2270c1dd9b468/README.md)

