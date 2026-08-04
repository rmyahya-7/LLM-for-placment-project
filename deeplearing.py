# ===========================================
# STEP 1 : Import Libraries
# ===========================================

import torch
import torch.nn as nn
import torch.optim as optim


# ===========================================
# STEP 2 : Training Dataset
# Features:
# [CGPA, DSA Solved, Communication]
# ===========================================

X = torch.tensor([
    [9.1, 450, 9],
    [8.8, 380, 8],
    [7.2, 120, 6],
    [6.5, 80, 5],
    [8.5, 320, 8],
    [5.8, 50, 4],
    [9.5, 500, 10],
    [7.8, 250, 7]
], dtype=torch.float32)

y = torch.tensor([
    [1],
    [1],
    [0],
    [0],
    [1],
    [0],
    [1],
    [1]
], dtype=torch.float32)


# ===========================================
# STEP 3 : Create Neural Network
# ===========================================

class PlacementAI(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(3, 8)
        self.fc2 = nn.Linear(8, 4)
        self.fc3 = nn.Linear(4, 1)

    def forward(self, x):

        x = self.fc1(x)
        x = torch.relu(x)

        x = self.fc2(x)
        x = torch.relu(x)

        x = self.fc3(x)

        return x


# ===========================================
# STEP 4 : Create Model
# ===========================================

model = PlacementAI()


# ===========================================
# STEP 5 : Loss Function
# ===========================================

criterion = nn.BCEWithLogitsLoss()


# ===========================================
# STEP 6 : Optimizer
# ===========================================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)


# ===========================================
# STEP 7 : Training
# ===========================================

for epoch in range(500):

    outputs = model(X)

    loss = criterion(outputs, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch [{epoch+1}/500], Loss: {loss.item():.4f}")


# ===========================================
# STEP 8 : Prediction
# ===========================================

model.eval()

with torch.no_grad():

    student = torch.tensor([[8.9, 420, 9]], dtype=torch.float32)

    output = model(student)

    probability = torch.sigmoid(output)

    print("Placement Probability :", probability.item())

    if probability >= 0.5:
        print("Prediction : Placed")
    else:
        print("Prediction : Not Placed")