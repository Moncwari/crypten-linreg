# %%
import time
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import numpy as np

# фиксируем сиды
torch.manual_seed(42)
np.random.seed(42)

# %% [markdown]
# # Генерация данных

# %%
n_samples = 10_000  # общее кол-во экземпляров
embedding_dim = 64  # размер эмбеддинга
noise_std = 0.05    # уровень шума

X = torch.randn(n_samples, embedding_dim) * 2
w_true = torch.randn(embedding_dim, 1) * 0.7
b_true = torch.tensor([0.7])

# таргет = sigmoid(linear + noise) -> значения в (0,1)
linear = X @ w_true + b_true
y = torch.sigmoid(linear + noise_std * torch.randn_like(linear)).squeeze(1)

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X.numpy(), y.numpy(), test_size=0.2, random_state=42
)
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test,  dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test  = torch.tensor(y_test,  dtype=torch.float32).unsqueeze(1)

# нормализация признаков (только по train)
mean = X_train.mean(0, keepdim=True)
std  = X_train.std(0, keepdim=True) + 1e-6
X_train_norm = (X_train - mean) / std
X_test_norm  = (X_test  - mean) / std

# %%
print(f'X_train_norm size:\t{X_train_norm.size()}')
print(f'y_train size:\t\t{y_train.size()}\n')
print(f'X_test_norm size:\t{X_test_norm.size()}')
print(f'y_test size:\t\t{y_test.size()}')

# %%
# Сохранение исходных данных (не используется в MPC, но полезно для отладки)
import os
os.makedirs('../data/worker1', exist_ok=True)
os.makedirs('../data/worker2', exist_ok=True)
os.makedirs('../data/homework', exist_ok=True)

torch.save(X_train, '../data/worker1/x_train.pth')
torch.save(X_train_norm, '../data/worker1/x_train_norm.pth')
torch.save(X_test, '../data/worker1/x_test.pth')
torch.save(X_test_norm, '../data/worker1/x_test_norm.pth')

torch.save(y_train, '../data/worker2/y_train.pth')
torch.save(y_test, '../data/worker2/y_test.pth')

# %%
# --- Подготовка данных для MPC сценария Data Augmentation ---
n_train_shared = 3200
X_train_shared = X_train_norm[:n_train_shared]      # 3200 x 64
y_train_shared = y_train[:n_train_shared]           # 3200 x 1

# Разделяем признаки: первые 32 — у worker1, последние 32 — у worker2
X_train_part1 = X_train_shared[:, :32]   # 3200 x 32
X_train_part2 = X_train_shared[:, 32:]   # 3200 x 32

# Таргеты — полные у обеих сторон (как в схеме Dataset Augmentation)
y_train_part1 = y_train_shared  # 3200 x 1
y_train_part2 = y_train_shared  # 3200 x 1

# Тестовые данные: worker1 имеет признаки и таргеты
n_test_shared = 800
X_test_shared = X_test_norm[:n_test_shared]   # 800 x 64
y_test_shared = y_test[:n_test_shared]        # 800 x 1

X_test_part1 = X_test_shared[:, :32]   # 800 x 32
X_test_part2 = X_test_shared[:, 32:]   # 800 x 32

# Сохранение данных для MPC
torch.save(X_train_part1, '../data/homework/x_train_norm_worker1.pth')
torch.save(y_train_part1, '../data/homework/y_train_worker1.pth')

torch.save(X_train_part2, '../data/homework/x_train_norm_worker2.pth')
torch.save(y_train_part2, '../data/homework/y_train_worker2.pth')

torch.save(X_test_part1, '../data/homework/x_test_norm_worker1.pth')
torch.save(X_test_part2, '../data/homework/x_test_norm_worker2.pth') # Добавлено
torch.save(y_test_shared, '../data/homework/y_test_worker1.pth')

# %% [markdown]
# # SGD (baseline)

# %% [markdown]
# ## Model

# %%
class LinearRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    def forward(self, x):
        return self.linear(x)

model = LinearRegressor(embedding_dim)
nn.init.normal_(model.linear.weight, mean=0.0, std=0.01)
nn.init.constant_(model.linear.bias, 0.0)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

# %% [markdown]
# ## Обучение

# %%
t0 = time.time()

batch_size = 512
n_epochs = 30
dataset = torch.utils.data.TensorDataset(X_train_shared, y_train_shared) # Используем объединенные признаки
loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

for epoch in range(n_epochs):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
    if (epoch+1) % 5 == 0 or epoch == 0:
        print(f"[Epoch {epoch+1:02d}] loss={loss:.6f}")

print(f"Elapsed time: {time.time() - t0:.4f} seconds")

# %% [markdown]
# # Валидация

# %%
def metrics(y_true, y_pred):
    mse = torch.mean((y_true - y_pred) ** 2).item()
    return mse

# %%
model.eval()
with torch.no_grad():
    y_pred_sgd = model(X_test_shared) # Используем объединенные тестовые признаки
    mse_s = metrics(y_test_shared, y_pred_sgd)
    print(f"SGD (MSELoss):   MSE={mse_s:.6f}")

# %%
# Очистка для следующего этапа
del X_train, X_test, y_train, y_test, X_train_norm, X_test_norm, X_train_shared, X_test_shared, y_train_shared, y_test_shared, X_train_part1, X_train_part2, X_test_part1, X_test_part2, y_train_part1, y_train_part2, y_test_shared
