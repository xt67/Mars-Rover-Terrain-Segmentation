<h1 align="center">Mars Rover Terrain Segmentation</h1>
<p align="center"><a href="https://mars-rover-terrain-segmentation.streamlit.app/"><b>Inspect a terrain mask ↗</b></a></p>

![Mars terrain segmentation example](https://github.com/user-attachments/assets/7ea32937-23fd-47a5-a517-4e5c106dd7ac)

Explore a rover image one pixel at a time. Compare the color overlay with the original scene or download the raw mask for analysis.

**Terrain classes** · Soil · Bedrock · Sand · Big rock

The included synthetic example demonstrates the interface. Predictions on new images require a trained DeepLabV3+ checkpoint with a ResNet-50 encoder.

### Run locally

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

[AI4MARS dataset](https://huggingface.co/datasets/hassanjbara/AI4MARS) ·
[Detailed setup and technical notes](https://github.com/xt67/Mars-Rover-Terrain-Segmentation/blob/74ea8646367b6f7697f54e1428c2270c1dd9b468/README.md)
