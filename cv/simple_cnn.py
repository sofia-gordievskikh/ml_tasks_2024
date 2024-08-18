import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


torch.manual_seed(11)

# фейковые картинки, тут главное проверить форму для cnn
X = torch.randn(120, 1, 16, 16)
y = (X.mean(dim=(1, 2, 3)) > 0).long()

loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)

model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(16 * 8 * 8, 2),
)

opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(3):
    total_loss = 0.0
    for xb, yb in loader:
        pred = model(xb)
        loss = loss_fn(pred, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += float(loss)
    print("epoch", epoch, total_loss)

# TODO: заменить случайные данные на mnist/cifar
