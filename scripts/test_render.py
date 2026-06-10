import pandas as pd
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import io
import random

df = pd.read_parquet("../data/raw/elements/data/train-00000-of-00004.parquet")

desktop_df = df[df["key_name"].str.startswith("default_")]

row = desktop_df.sample(n=1, random_state=random.randint(0, 999999)).iloc[0]

img_obj = row["image"]

if isinstance(img_obj, Image.Image):
    img = img_obj.copy()
elif isinstance(img_obj, dict) and "bytes" in img_obj:
    img = Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
else:
    img = Image.open(io.BytesIO(img_obj)).convert("RGB")

draw = ImageDraw.Draw(img)

count = 0

for labels, box in zip(row["labels"], row["borderBoxes"]):
    x1, y1, x2, y2 = box

    if x2 <= x1 or y2 <= y1:
        continue

    draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
    draw.text((x1, y1), "/".join(labels[:2]), fill="red")

    count += 1

print("Viewport:", row["key_name"])
print("Boxes drawn:", count)

plt.figure(figsize=(16, 9))
plt.imshow(img)
plt.axis("off")
plt.show()