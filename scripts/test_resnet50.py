# test_resnet50.py
import torch
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

# -------------------------
# 1) Class Labels
# -------------------------
class_names = ["CAN", "HDPEM", "GLASS", "PET"]

# -------------------------
# 2) Transform (same as training)
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# -------------------------
# 3) Load model
# -------------------------
model = models.resnet50()
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load("waste_resnet50.pth", map_location="cpu"))
model.eval()

# -------------------------
# 4) Load image
# -------------------------
import sys
img_path = sys.argv[1]  # image path from command line
img = Image.open(img_path).convert("RGB")
img_tensor = transform(img).unsqueeze(0)  # add batch dimension

# -------------------------
# 5) Prediction
# -------------------------
with torch.no_grad():
    outputs = model(img_tensor)
    probs = torch.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probs, 1)

pred_class = class_names[predicted.item()]
conf_value = confidence.item()

print(f"Prediction: {pred_class} (Confidence={conf_value:.3f})")

# -------------------------
# 6) Show image with title
# -------------------------
plt.imshow(img)
plt.axis("off")
plt.title(f"{pred_class} ({conf_value:.2f})")
plt.show()
