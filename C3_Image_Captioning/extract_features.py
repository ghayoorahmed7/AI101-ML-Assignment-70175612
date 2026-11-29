import sys, os, time
import numpy as np, pandas as pd, torch
from torchvision import transforms, models
from PIL import Image

name = sys.argv[1] if len(sys.argv) > 1 else "resnet50"      # resnet50 or efficientnet_b0
torch.set_num_threads(4)

caps = pd.read_csv("data/captions.txt")
images = sorted(caps["image"].unique())
print(name, "- images:", len(images), flush=True)

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
if name == "resnet50":
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Identity()
elif name == "efficientnet_b0":
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = torch.nn.Identity()
else:
    raise SystemExit("use: python extract_features.py resnet50   or   efficientnet_b0")
m.eval()

feats, t0 = [], time.time()
with torch.no_grad():
    for i in range(0, len(images), 32):
        batch = torch.stack([tf(Image.open(f"data/Images/{n}").convert("RGB")) for n in images[i:i + 32]])
        feats.append(m(batch).numpy())
        if (i // 32) % 10 == 0:
            print(f"{i}/{len(images)}  {time.time() - t0:.0f}s", flush=True)

np.save(f"data/feats_{name}.npy", np.concatenate(feats).astype("float32"))
with open("data/feat_images.txt", "w") as f:
    f.write("\n".join(images))
print("done", name, f"{time.time() - t0:.0f}s", flush=True)
