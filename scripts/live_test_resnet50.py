import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Classes list
classes = [ "HDPEM","CAN", "GLASS", "PET"]

# Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained model
model = models.resnet50(weights=None)
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, len(classes))
model.load_state_dict(torch.load("waste_resnet50.pth", map_location=device))
model = model.to(device)
model.eval()

# Image transform (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

# Open webcam
cap = cv2.VideoCapture(0)   # 0 = default camera

print("📷 Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame (OpenCV BGR → PIL RGB)
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img)

    # Preprocess
    input_tensor = transform(pil_img).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    label = f"{classes[pred]} ({conf.item():.2f})"

    # Show result on frame
    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Live Waste Classification", frame)

    # Exit if q pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
