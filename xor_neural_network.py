"""
XOR - Neural Network
"""

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

data = pd.read_csv('xor_data.csv')

X = data[['x1', 'x2']].values
y = data['y'].values.reshape(-1, 1)

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

class XOR_NN(nn.Module):
    def __init__(self):
        super(XOR_NN, self).__init__()
        self.hidden_layer = nn.Linear(2, 4)
        self.output_layer = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.sigmoid(self.hidden_layer(x))
        x = self.sigmoid(self.output_layer(x))
        return x

model = XOR_NN()
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.1)

epochs = 5000
for epoch in range(epochs):
    output = model(X)
    loss = criterion(output, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.6f}")

model.eval()
with torch.no_grad():
    pred = model(X)
    print(pred.round())

