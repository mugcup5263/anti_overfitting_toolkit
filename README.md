# Anti-Overfitting Toolkit for PyTorch

This project is a toolkit designed to help prevent overfitting in PyTorch models. It provides several common techniques for regularization, data augmentation, and early stopping.

This project was bootstrapped and implemented by the Gemini CLI.

## Features

*   **Regularization:** L1 and L2 regularization as simple-to-use PyTorch modules.
*   **Data Augmentation:** A convenient function to get a set of common image augmentations for training.
*   **Early Stopping:** A callback-style class to stop training when the validation loss stops improving.

## Installation

To install the toolkit, you can clone this repository and install it using pip:

```bash
git clone https://github.com/yourusername/anti_overfitting_toolkit.git
cd anti_overfitting_toolkit
pip install .
```

## Usage

Here's how you can use the different components of this toolkit in your PyTorch training loop.

### Regularization

You can apply L1 or L2 regularization by wrapping your loss calculation with the `L1_Regularizer` or `L2_Regularizer`.

```python
import torch
import torch.nn as nn
from anti_overfit_kit import L1_Regularizer, L2_Regularizer

# Your model, criterion, and optimizer
model = YourModel()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Initialize regularizer
l2_regularizer = L2_Regularizer(model, lambda_l2=0.01)

# In your training loop
for inputs, labels in dataloader:
    optimizer.zero_grad()
    
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    
    # Apply regularization
    loss = l2_regularizer(loss)
    
    loss.backward()
    optimizer.step()
```

### Data Augmentation

The `get_train_transforms` function provides a standard set of image augmentations.

```python
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from anti_overfit_kit import get_train_transforms, get_validation_transforms
from torchvision import transforms

# Image dimensions
image_size = (224, 224)

# Get default augmentations
train_transforms = get_train_transforms(image_size=image_size)

# Or define your own
custom_augmentations = [
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
]
custom_train_transforms = get_train_transforms(image_size=image_size, augmentation_list=custom_augmentations)


val_transforms = get_validation_transforms(image_size=image_size)


# Apply to your datasets
train_dataset = ImageFolder(root='/path/to/your/train_data', transform=train_transforms)
val_dataset = ImageFolder(root='/path/to/your/val_data', transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
```

### Early Stopping

The `EarlyStopper` can be used to monitor your validation loss and stop training when it plateaus.

```python
import torch
from anti_overfit_kit import EarlyStopper

# Initialize EarlyStopper
early_stopper = EarlyStopper(patience=5, verbose=True, path='best_model.pt')

# Your training loop
for epoch in range(num_epochs):
    # ... training phase ...
    
    # Validation phase
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
    val_loss /= len(val_loader)
    
    # Early stopping check
    early_stopper(val_loss, model)
    
    if early_stopper.early_stop:
        print("Early stopping")
        break

# Load the best model weights
model.load_state_dict(torch.load('best_model.pt'))
```

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.
