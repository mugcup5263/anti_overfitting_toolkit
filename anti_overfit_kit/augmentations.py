from torchvision import transforms

IMAGENET_STATS = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

def get_train_transforms(image_size=(224, 224), augmentation_list=None, normalization_stats=IMAGENET_STATS):
    """
    Returns a composition of common image augmentations for training.

    Args:
        image_size (tuple): The target image size (height, width).
        augmentation_list (list): A list of torchvision transforms to apply.
        normalization_stats (dict): A dictionary with 'mean' and 'std' for normalization.

    Returns:
        torchvision.transforms.Compose: A composition of transforms.
    """
    if augmentation_list is None:
        augmentation_list = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ]

    return transforms.Compose([
        transforms.Resize(image_size),
        *augmentation_list,
        transforms.ToTensor(),
        transforms.Normalize(mean=normalization_stats["mean"], std=normalization_stats["std"]),
    ])

def get_validation_transforms(image_size=(224, 224), normalization_stats=IMAGENET_STATS):
    """
    Returns a composition of transforms for validation (no augmentation).

    Args:
        image_size (tuple): The target image size (height, width).
        normalization_stats (dict): A dictionary with 'mean' and 'std' for normalization.

    Returns:
        torchvision.transforms.Compose: A composition of transforms.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=normalization_stats["mean"], std=normalization_stats["std"]),
    ])
