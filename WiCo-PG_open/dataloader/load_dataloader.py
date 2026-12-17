# Importing Libraries
import torch

from dataloader import load_mnist, load_cifar10
from dataloader.RGB import CustomImageDataset, CustomPLDataset, RGBDDataset
from dataloader.RGB2PL import RGB2PLDataset, RGB2PLAlignedDataset, RGBD2PLDataset
from torch.utils.data import ConcatDataset

import os
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from PIL import Image

import random
from torch.utils.data import SubsetRandomSampler

# RGB_50+70+80-10 / pl_50+70+80-10 / RGB2PL_50+70+80-10 共用：同一随机种子保证三种 name 抽到相同的 10 个全局下标。
RNG_SEED_50_70_80_SUBSET10 = 50708010
SUBSET10_SIZE = 10


def load_dataloader(
    name: str = "mnist",
    batch_size: int = 2,
    image_size: int = 256,
    num_workers: int = 4,
    save_path: str = "data",
) -> torch.utils.data.DataLoader:
    """Load the data loader for the given name.

    Args:
        name (str, optional): The name of the data loader. Defaults to "mnist".
        batch_size (int, optional): The batch size. Defaults to 2.
        image_size (int, optional): The image size. Defaults to 256.
        num_workers (int, optional): The number of workers to use for the dataloader. Defaults to 4.
        save_path (str, optional): The path to save the data to. Defaults to "data".

    Returns:
        torch.utils.data.DataLoader: The data loader.
    """

    if name == "mnist":
        return load_mnist(
            batch_size=batch_size,
            image_size=image_size,
            num_workers=num_workers,
            save_path=save_path,
        )

    elif name == "cifar10":
        return load_cifar10(
            batch_size=batch_size,
            image_size=image_size,
            num_workers=num_workers,
            save_path=save_path,
        )
    
### 多频段数据集加载 RGB，PL以及 RGB2PL
    elif name == "RGB_all":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6/train/RGB"
        data_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/train/RGB"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        data_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        data_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomImageDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_15ghz = CustomImageDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomImageDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset_80 = CustomImageDataset(data_dir=data_dir_80, transform=transform)
        dataset_50 = CustomImageDataset(data_dir=data_dir_50, transform=transform)
        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz + dataset_80 + dataset_50

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "pl_all":
        data_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6/train/pl"
        data_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/train/pl"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/70-28/train/pl"
        data_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        data_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomPLDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_15ghz = CustomPLDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomPLDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset_80 = CustomPLDataset(data_dir=data_dir_80, transform=transform)
        dataset_50 = CustomPLDataset(data_dir=data_dir_50, transform=transform)
        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz + dataset_80 + dataset_50

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    


    elif name == "RGB2PL_all":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6/train/RGB"
        pl_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6/train/pl"

        rgb_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/train/RGB"
        pl_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/train/pl"

        rgb_dir_28ghz = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28ghz = "/data1/smr_data/WiCo_data/70-28/train/pl"

        rgb_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        pl_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/pl"

        rgb_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)
        dataset_28ghz = RGB2PLDataset(data_dir=rgb_dir_28ghz, data_dir2=pl_dir_28ghz, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_80 = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_50 = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz + dataset_80 + dataset_50
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    


    elif name == "RGB_1.6+15":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/train/RGB"
        data_dir_15ghz = "/data1/smr_data/WiCo_data/70-15-f/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomImageDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_15ghz = CustomImageDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset = dataset_sub6 + dataset_15ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_200_28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200_28 = CustomImageDataset(data_dir=data_dir_200_28, transform=transform)
        dataset = dataset_200_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    
    elif name == "RGB_300_28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_300_28 = "/data1/smr_data/WiCo_data/300-28/train/RGB"
        
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_300_28 = CustomImageDataset(data_dir=data_dir_300_28, transform=transform)
        dataset = dataset_300_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_200_28_500":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200_28 = CustomImageDataset(data_dir=data_dir_200_28, transform=transform)
        dataset = dataset_200_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_250_28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_250_28 = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_250_28 = CustomImageDataset(data_dir=data_dir_250_28, transform=transform)
        dataset = dataset_250_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_250_15":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_250_15 = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_250_15 = CustomImageDataset(data_dir=data_dir_250_15, transform=transform)
        dataset = dataset_250_15

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_250_sub6":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_250_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_250_sub6 = CustomImageDataset(data_dir=data_dir_250_sub6, transform=transform)
        dataset = dataset_250_sub6

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "RGB_50+70":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_50 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50-28/train/RGB"
        data_dir_70 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50 = CustomImageDataset(data_dir=data_dir_50, transform=transform)
        dataset_70 = CustomImageDataset(data_dir=data_dir_70, transform=transform)
        dataset = dataset_50 + dataset_70

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "RGB_70+80":
        """Load a custom dataset with no categories (all images in a single folder)."""
        
        data_dir_70 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-28/train/RGB"
        data_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_80 = CustomImageDataset(data_dir=data_dir_80, transform=transform)
        dataset_70 = CustomImageDataset(data_dir=data_dir_70, transform=transform)
        dataset = dataset_80 + dataset_70

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "RGB_50+80":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_50 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50-28/train/RGB"
        data_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50 = CustomImageDataset(data_dir=data_dir_50, transform=transform)
        dataset_80 = CustomImageDataset(data_dir=data_dir_80, transform=transform)
        dataset = dataset_50 + dataset_80

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    


    elif name == "RGB_50+70+80":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        data_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/train/RGB"
        data_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50 = CustomImageDataset(data_dir=data_dir_50, transform=transform)
        dataset_70 = CustomImageDataset(data_dir=data_dir_70, transform=transform)
        dataset_80 = CustomImageDataset(data_dir=data_dir_80, transform=transform)
        dataset = dataset_50 + dataset_70 + dataset_80

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_50+70+80-10":
        """与 RGB_50+70+80 同分布，但随机固定 10 条；与 pl_50+70+80-10、RGB2PL_50+70+80-10 使用相同全局下标。"""
        data_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        data_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/train/RGB"
        data_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        dataset_50 = CustomImageDataset(data_dir=data_dir_50, transform=transform)
        dataset_70 = CustomImageDataset(data_dir=data_dir_70, transform=transform)
        dataset_80 = CustomImageDataset(data_dir=data_dir_80, transform=transform)
        dataset = dataset_50 + dataset_70 + dataset_80
        n = len(dataset)
        random.seed(RNG_SEED_50_70_80_SUBSET10)
        k = min(SUBSET10_SIZE, n)
        indices = sorted(random.sample(range(n), k)) if k > 0 else []
        dataset = Subset(dataset, indices)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB_200+250":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        data_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200 = CustomImageDataset(data_dir=data_dir_200, transform=transform)
        dataset_250 = CustomImageDataset(data_dir=data_dir_250, transform=transform)
        dataset = dataset_200 + dataset_250

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "RGB_200+300":
        """Load a custom dataset with no categories (all images in a single folder)."""
        
        data_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        data_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200 = CustomImageDataset(data_dir=data_dir_200, transform=transform)
        dataset_300 = CustomImageDataset(data_dir=data_dir_300, transform=transform)
        dataset = dataset_200 + dataset_300

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "RGB_250+300":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        data_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_250 = CustomImageDataset(data_dir=data_dir_250, transform=transform)
        dataset_300 = CustomImageDataset(data_dir=data_dir_300, transform=transform)
        dataset = dataset_250 + dataset_300

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    


    elif name == "RGB_200+250+300":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        data_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        data_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200 = CustomImageDataset(data_dir=data_dir_200, transform=transform)
        dataset_250 = CustomImageDataset(data_dir=data_dir_250, transform=transform)
        dataset_300 = CustomImageDataset(data_dir=data_dir_300, transform=transform)
        dataset = dataset_200 + dataset_250 + dataset_300

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    

    elif name == "RGB_1.6+28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/train/RGB"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/70-28-f/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomImageDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_28ghz = CustomImageDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_sub6 + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_250_15+28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15ghz = CustomImageDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomImageDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_15ghz + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_250_15+sub6":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        data_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15ghz = CustomImageDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_sub6 = CustomImageDataset(data_dir=data_dir_sub6, transform=transform)
        dataset = dataset_15ghz + dataset_sub6

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_250_sub6+28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomImageDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_28ghz = CustomImageDataset(data_dir=data_dir_28ghz, transform=transform)
        
        dataset = dataset_sub6 + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_15+28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_15ghz = "/data1/smr_data/WiCo_data/70-15-f/train/RGB"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/70-28-f/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15ghz = CustomImageDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomImageDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_15ghz + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_15":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_15ghz = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-15/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15ghz = CustomImageDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset = dataset_15ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_sub6+15+28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6/train/RGB"
        data_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/train/RGB"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomImageDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_15ghz = CustomImageDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomImageDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_250_sub6+15+28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        data_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomImageDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_15ghz = CustomImageDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomImageDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_6_sz_ck":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_6_sz = "/data1/smr_data/WiCo_data/70-1.6/train/RGB"
        data_dir_6_ck = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_6_sz = CustomImageDataset(data_dir=data_dir_6_sz, transform=transform)
        dataset_6_ck = CustomImageDataset(data_dir=data_dir_6_ck, transform=transform)
        dataset = dataset_6_sz + dataset_6_ck

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_15_sz_ck":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_15_sz = "/data1/smr_data/WiCo_data/70-15/train/RGB"
        data_dir_15_ck = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15_sz = CustomImageDataset(data_dir=data_dir_15_sz, transform=transform)
        dataset_15_ck = CustomImageDataset(data_dir=data_dir_15_ck, transform=transform)
        dataset = dataset_15_sz + dataset_15_ck

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_28_sz_ck":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_28_sz = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        data_dir_28_ck = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28_sz = CustomImageDataset(data_dir=data_dir_28_sz, transform=transform)
        dataset_28_ck = CustomImageDataset(data_dir=data_dir_28_ck, transform=transform)
        dataset = dataset_28_sz + dataset_28_ck

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_1.6":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_sub6 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-1.6/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomImageDataset(data_dir=data_dir_sub6, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "RGB_28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "RGB_50_28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "RGB_80_28":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_28 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_15_20":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(20, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_15_50":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_15_70":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_15_100":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_15_150":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_15_200":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_15_300":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader



    elif name == "RGB_70_28_5":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader



    elif name == "RGB_70_28_100":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_28_200":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_28_300":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_28_20":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(20, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_28_50":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_28_70":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_28_100":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_28_130":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(130, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_28_150":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_28_200":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader    


    elif name == "RGB_70_sub6_20":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(20, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_sub6_50":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_sub6_70":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_sub6_100":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    

    elif name == "RGB_70_sub6_150":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_sub6_200":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader 


    elif name == "RGB_70_sub6_300":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader    

    elif name == "RGB_70_28_300":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_80_500":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader



    elif name == "RGB_80_100":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_80_200":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_80_300":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_80_400":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_100":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_200":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_300":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_70_500":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_70_600":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(600, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

        

    elif name == "RGB_70_400":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_50_100":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_50_500":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_50_600":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(600, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_50_700":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(700, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_50_800":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(800, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_50_900":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(900, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_50_28_500":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_50_28_300":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_50_28_400":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader



    elif name == "RGB_50_400":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_50_200":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_50_300":
        """Load a custom dataset with no categories (all images in a single folder) and randomly sample 100 samples with fixed seed."""
        
        
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = CustomImageDataset(data_dir=data_dir_28, transform=transform)
        dataset = dataset_28
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_1.6+15":
        data_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/train/pl"
        data_dir_15ghz = "/data1/smr_data/WiCo_data/70-15-f/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomPLDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_15ghz = CustomPLDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset = dataset_sub6 + dataset_15ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_6_sz_ck":
        data_dir_6_sz = "/data1/smr_data/WiCo_data/70-1.6/train/pl"
        data_dir_6_ck = "/data1/smr_data/WiCo_data/250-1.6/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_6_sz = CustomPLDataset(data_dir=data_dir_6_sz, transform=transform)
        dataset_6_ck = CustomPLDataset(data_dir=data_dir_6_ck, transform=transform)
        dataset = dataset_6_sz + dataset_6_ck

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_15_sz_ck":
        data_dir_15_sz = "/data1/smr_data/WiCo_data/70-15/train/pl"
        data_dir_15_ck = "/data1/smr_data/WiCo_data/250-15/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15_sz = CustomPLDataset(data_dir=data_dir_15_sz, transform=transform)
        dataset_15_ck = CustomPLDataset(data_dir=data_dir_15_ck, transform=transform)
        dataset = dataset_15_sz + dataset_15_ck

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_28_sz_ck":
        data_dir_28_sz = "/data1/smr_data/WiCo_data/70-28/train/pl"
        data_dir_28_ck = "/data1/smr_data/WiCo_data/250-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28_sz = CustomPLDataset(data_dir=data_dir_28_sz, transform=transform)
        dataset_28_ck = CustomPLDataset(data_dir=data_dir_28_ck, transform=transform)
        dataset = dataset_28_sz + dataset_28_ck

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_250_15+28":
        data_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/pl"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15ghz = CustomPLDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomPLDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_15ghz + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_250_15+sub6":
        data_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/pl"
        data_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15ghz = CustomPLDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_sub6 = CustomPLDataset(data_dir=data_dir_sub6, transform=transform)
        dataset = dataset_15ghz + dataset_sub6

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    



    elif name == "pl_250_sub6+28":
        data_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/pl"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomPLDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_28ghz = CustomPLDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_sub6 + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_200_28":
        data_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200_28 = CustomPLDataset(data_dir=data_dir_200_28, transform=transform)
        dataset = dataset_200_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_300_28":
        data_dir_300_28 = "/data1/smr_data/WiCo_data/300-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_300_28 = CustomPLDataset(data_dir=data_dir_300_28, transform=transform)
        dataset = dataset_300_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_200_28_500":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_200_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader



    
    elif name == "pl_250_28":
        data_dir_250_28 = "/data1/smr_data/WiCo_data/250-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_250_28 = CustomPLDataset(data_dir=data_dir_250_28, transform=transform)
        dataset = dataset_250_28

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    


    elif name == "pl_250_15":
        data_dir_250_15 = "/data1/smr_data/WiCo_data/250-15/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_250_15 = CustomPLDataset(data_dir=data_dir_250_15, transform=transform)
        dataset = dataset_250_15

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_250_sub6":
        data_dir_250_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_250_sub6 = CustomPLDataset(data_dir=data_dir_250_sub6, transform=transform)
        dataset = dataset_250_sub6

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_50+70":
        data_dir_50 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50-28/train/pl"
        data_dir_70 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50 = CustomPLDataset(data_dir=data_dir_50, transform=transform)
        dataset_70 = CustomPLDataset(data_dir=data_dir_70, transform=transform)
        dataset = dataset_50 + dataset_70

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "pl_70+80":
        data_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"
        data_dir_70 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_80 = CustomPLDataset(data_dir=data_dir_80, transform=transform)
        dataset_70 = CustomPLDataset(data_dir=data_dir_70, transform=transform)
        dataset = dataset_80 + dataset_70

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "pl_50+80":
        data_dir_50 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50-28/train/pl"
        data_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50 = CustomPLDataset(data_dir=data_dir_50, transform=transform)
        dataset_80 = CustomPLDataset(data_dir=data_dir_80, transform=transform)
        dataset = dataset_50 + dataset_80

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    


    elif name == "pl_50+70+80":
        data_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        data_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/train/pl"
        data_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50 = CustomPLDataset(data_dir=data_dir_50, transform=transform)
        dataset_70 = CustomPLDataset(data_dir=data_dir_70, transform=transform)
        dataset_80 = CustomPLDataset(data_dir=data_dir_80, transform=transform)
        dataset = dataset_50 + dataset_70 + dataset_80

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_50+70+80-10":
        """与 pl_50+70+80 同分布，但随机固定 10 条；与 RGB_50+70+80-10、RGB2PL_50+70+80-10 使用相同全局下标。"""
        data_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        data_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/train/pl"
        data_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset_50 = CustomPLDataset(data_dir=data_dir_50, transform=transform)
        dataset_70 = CustomPLDataset(data_dir=data_dir_70, transform=transform)
        dataset_80 = CustomPLDataset(data_dir=data_dir_80, transform=transform)
        dataset = dataset_50 + dataset_70 + dataset_80
        n = len(dataset)
        random.seed(RNG_SEED_50_70_80_SUBSET10)
        k = min(SUBSET10_SIZE, n)
        indices = sorted(random.sample(range(n), k)) if k > 0 else []
        dataset = Subset(dataset, indices)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader



    elif name == "pl_200+250":
        data_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/pl"
        data_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200 = CustomPLDataset(data_dir=data_dir_200, transform=transform)
        dataset_250 = CustomPLDataset(data_dir=data_dir_250, transform=transform)
        dataset = dataset_200 + dataset_250

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "pl_200+300":
        data_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/pl"
        data_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200 = CustomPLDataset(data_dir=data_dir_200, transform=transform)
        dataset_300 = CustomPLDataset(data_dir=data_dir_300, transform=transform)
        dataset = dataset_200 + dataset_300

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    

    elif name == "pl_250+300":
        data_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/pl"
        data_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_250 = CustomPLDataset(data_dir=data_dir_250, transform=transform)
        dataset_300 = CustomPLDataset(data_dir=data_dir_300, transform=transform)
        dataset = dataset_250 + dataset_300

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    


    elif name == "pl_200+250+300":
        data_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/pl"
        data_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/pl"
        data_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_200 = CustomPLDataset(data_dir=data_dir_200, transform=transform)
        dataset_250 = CustomPLDataset(data_dir=data_dir_250, transform=transform)
        dataset_300 = CustomPLDataset(data_dir=data_dir_300, transform=transform)
        dataset = dataset_200 + dataset_250 + dataset_300

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_15":
        data_dir_15ghz = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-15/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15ghz = CustomPLDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset = dataset_15ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_1.6+28":
        data_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/train/pl"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/70-28-f/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomPLDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_28ghz = CustomPLDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_sub6 + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_15+28":
        data_dir_15ghz = "/data1/smr_data/WiCo_data/70-15-f/train/pl"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/70-28-f/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_15ghz = CustomPLDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomPLDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_15ghz + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_sub6+15+28":
        data_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6/train/pl"
        data_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/train/pl"

        data_dir_28ghz = "/data1/smr_data/WiCo_data/70-28/train/pl"
        # Define the transform for the images
        
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomPLDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_15ghz = CustomPLDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomPLDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_250_sub6+15+28":
        data_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/pl"
        data_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/pl"
        # Define the transform for the images
        data_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/pl"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_sub6 = CustomPLDataset(data_dir=data_dir_sub6, transform=transform)
        dataset_15ghz = CustomPLDataset(data_dir=data_dir_15ghz, transform=transform)
        dataset_28ghz = CustomPLDataset(data_dir=data_dir_28ghz, transform=transform)
        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    
    elif name == "pl_1.6":
        data_dir_sub6 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-1.6/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_sub6, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_28":
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_80_28":
        data_dir_28 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_80_100":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_80_500":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_15_20":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(20, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_15_50":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_15_70":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_15_100":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_15_150":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_15_200":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_15_300":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader



    elif name == "pl_70_28_20":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(20, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_28_50":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_28_70":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_28_100":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_28_150":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_28_200":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_28_300":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_sub6_20":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(20, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_sub6_50":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_sub6_70":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_sub6_100":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_sub6_150":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_sub6_200":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_sub6_300":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_100":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader



    elif name == "pl_70_500":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_600":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(600, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_70_400":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_50_100":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_50_500":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_50_700":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(700, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_50_800":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(800, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_50_900":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(900, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader




    elif name == "pl_50_28_500":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_50_28_300":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_50_28_400":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_50_400":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_80_200":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_80_300":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_80_50":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_80_400":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_200":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_70_300":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_50_200":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "pl_50_300":
        """Load a custom PL dataset and randomly sample 100 samples with fixed seed."""
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_28":
        data_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir_28, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "RGB2PL_1.6+15":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/train/RGB"
        pl_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/train/pl"

        rgb_dir_15ghz = "/data1/smr_data/WiCo_data/70-15-f/train/RGB"
        pl_dir_15ghz = "/data1/smr_data/WiCo_data/70-15-f/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)

        dataset = dataset_sub6 + dataset_15ghz
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_250_15+28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        pl_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/pl"

        rgb_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        pl_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)
        dataset_28ghz = RGB2PLDataset(data_dir=rgb_dir_28ghz, data_dir2=pl_dir_28ghz, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_15ghz + dataset_28ghz
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_250_15+sub6":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        pl_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/pl"

        rgb_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        pl_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)

        dataset = dataset_15ghz + dataset_sub6
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_6_sz_ck":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_6_sz = "/data1/smr_data/WiCo_data/70-1.6/train/RGB"
        pl_dir_6_sz = "/data1/smr_data/WiCo_data/70-1.6/train/pl"

        rgb_dir_6_ck = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        pl_dir_6_ck = "/data1/smr_data/WiCo_data/250-1.6/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_6_sz = RGB2PLDataset(data_dir=rgb_dir_6_sz, data_dir2=pl_dir_6_sz, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset_6_ck = RGB2PLDataset(data_dir=rgb_dir_6_ck, data_dir2=pl_dir_6_ck, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)

        dataset = dataset_6_sz + dataset_6_ck
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_15_sz_ck":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_15_sz = "/data1/smr_data/WiCo_data/70-15/train/RGB"
        pl_dir_15_sz = "/data1/smr_data/WiCo_data/70-15/train/pl"

        rgb_dir_15_ck = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        pl_dir_15_ck = "/data1/smr_data/WiCo_data/250-15/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_15_sz = RGB2PLDataset(data_dir=rgb_dir_15_sz, data_dir2=pl_dir_15_sz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)
        dataset_15_ck = RGB2PLDataset(data_dir=rgb_dir_15_ck, data_dir2=pl_dir_15_ck, transform=transform, transform2=transform2, freq_id=1, freq_value=15)

        dataset = dataset_15_sz + dataset_15_ck
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_28_sz_ck":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_28_sz = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28_sz = "/data1/smr_data/WiCo_data/70-28/train/pl"

        rgb_dir_28_ck = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        pl_dir_28_ck = "/data1/smr_data/WiCo_data/250-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28_sz = RGB2PLDataset(data_dir=rgb_dir_28_sz, data_dir2=pl_dir_28_sz, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_28_ck = RGB2PLDataset(data_dir=rgb_dir_28_ck, data_dir2=pl_dir_28_ck, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_28_sz + dataset_28_ck
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_250_sub6+28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        pl_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/pl"

        rgb_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        pl_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28ghz = RGB2PLDataset(data_dir=rgb_dir_28ghz, data_dir2=pl_dir_28ghz, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)

        dataset = dataset_sub6 + dataset_28ghz
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_50+70":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50-28/train/RGB"
        pl_dir_50 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50-28/train/pl"

        rgb_dir_70 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-28/train/RGB"
        pl_dir_70 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_50 = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2, freq_id=0, freq_value=50)
        dataset_70 = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2, freq_id=1, freq_value=70)

        dataset = dataset_50 + dataset_70
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_200_28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        pl_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/train/pl"

        

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_200_28 = RGB2PLDataset(data_dir=rgb_dir_200_28, data_dir2=pl_dir_200_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        

        dataset = dataset_200_28
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_300_28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_300_28 = "/data1/smr_data/WiCo_data/300-28/train/RGB"
        pl_dir_300_28 = "/data1/smr_data/WiCo_data/300-28/train/pl"

        

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_300_28 = RGB2PLDataset(data_dir=rgb_dir_300_28, data_dir2=pl_dir_300_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        

        dataset = dataset_300_28
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_200_28_500":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        pl_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_200_28, data_dir2=pl_dir_200_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    


    elif name == "RGB2PL_250_28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_250_28 = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        pl_dir_250_28 = "/data1/smr_data/WiCo_data/250-28/train/pl"

        

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_250_28 = RGB2PLDataset(data_dir=rgb_dir_250_28, data_dir2=pl_dir_250_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        

        dataset = dataset_250_28
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader



    elif name == "RGB2PL_250_15":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_250_15 = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        pl_dir_250_15 = "/data1/smr_data/WiCo_data/250-15/train/pl"

        

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_250_15 = RGB2PLDataset(data_dir=rgb_dir_250_15, data_dir2=pl_dir_250_15, transform=transform, transform2=transform2, freq_id=1, freq_value=15)
        

        dataset = dataset_250_15
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_250_sub6":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_250_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        pl_dir_250_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/pl"

        

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_250_sub6 = RGB2PLDataset(data_dir=rgb_dir_250_sub6, data_dir2=pl_dir_250_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        

        dataset = dataset_250_sub6
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50+80":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50-28/train/RGB"
        pl_dir_50 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50-28/train/pl"

        rgb_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        pl_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_50 = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_80 = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_50 + dataset_80
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_70+80":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_70 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-28/train/RGB"
        pl_dir_70 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-28/train/pl"

        rgb_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        pl_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_70 = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_80 = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_70 + dataset_80
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50+70+80":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        rgb_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/train/RGB"
        pl_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/train/pl"

        rgb_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        pl_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_50 = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_70 = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_80 = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_50 + dataset_70 + dataset_80
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50+70+80-10":
        """与 RGB2PL_50+70+80 同分布，但随机固定 10 条；与 RGB_50+70+80-10、pl_50+70+80-10 使用相同全局下标。"""
        rgb_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_50 = "/data1/smr_data/WiCo_data/50-28/train/pl"
        rgb_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/train/RGB"
        pl_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/train/pl"
        rgb_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        pl_dir_80 = "/data1/smr_data/WiCo_data/80-28/train/pl"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset_50 = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_70 = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_80 = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_50 + dataset_70 + dataset_80
        n = len(dataset)
        random.seed(RNG_SEED_50_70_80_SUBSET10)
        k = min(SUBSET10_SIZE, n)
        indices = sorted(random.sample(range(n), k)) if k > 0 else []
        dataset = Subset(dataset, indices)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_200+250":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        pl_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/pl"

        rgb_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        pl_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_200 = RGB2PLDataset(data_dir=rgb_dir_200, data_dir2=pl_dir_200, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_250 = RGB2PLDataset(data_dir=rgb_dir_250, data_dir2=pl_dir_250, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_200 + dataset_250
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_200+300":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        pl_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/pl"

        rgb_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/RGB"
        pl_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_200 = RGB2PLDataset(data_dir=rgb_dir_200, data_dir2=pl_dir_200, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_300 = RGB2PLDataset(data_dir=rgb_dir_300, data_dir2=pl_dir_300, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_200 + dataset_300
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_250+300":
        """Load a custom dataset with no categories (all images in a single folder)."""

        

        rgb_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        pl_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/pl"

        rgb_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/RGB"
        pl_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_250 = RGB2PLDataset(data_dir=rgb_dir_250, data_dir2=pl_dir_250, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_300 = RGB2PLDataset(data_dir=rgb_dir_300, data_dir2=pl_dir_300, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_250 + dataset_300
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_200+250+300":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/RGB"
        pl_dir_200 = "/data1/smr_data/WiCo_data/200-28/train/pl"

        rgb_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        pl_dir_250 = "/data1/smr_data/WiCo_data/250-28/train/pl"

        rgb_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/RGB"
        pl_dir_300 = "/data1/smr_data/WiCo_data/300-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_200 = RGB2PLDataset(data_dir=rgb_dir_200, data_dir2=pl_dir_200, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_250 = RGB2PLDataset(data_dir=rgb_dir_250, data_dir2=pl_dir_250, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset_300 = RGB2PLDataset(data_dir=rgb_dir_300, data_dir2=pl_dir_300, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_200 + dataset_250 + dataset_300
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_15":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_15ghz = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-15/train/RGB"
        pl_dir_15ghz = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-15/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)

        dataset = dataset_15ghz
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_1.6+28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/train/RGB"
        pl_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/train/pl"

        rgb_dir_28ghz = "/data1/smr_data/WiCo_data/70-28-f/train/RGB"
        pl_dir_28ghz = "/data1/smr_data/WiCo_data/70-28-f/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset_28ghz = RGB2PLDataset(data_dir=rgb_dir_28ghz, data_dir2=pl_dir_28ghz, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 + dataset_28ghz
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_15+28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_15ghz = "/data1/smr_data/WiCo_data/70-15-f/train/RGB"
        pl_dir_15ghz = "/data1/smr_data/WiCo_data/70-15-f/train/pl"

        rgb_dir_28ghz = "/data1/smr_data/WiCo_data/70-28-f/train/RGB"
        pl_dir_28ghz = "/data1/smr_data/WiCo_data/70-28-f/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)
        dataset_28ghz = RGB2PLDataset(data_dir=rgb_dir_28ghz, data_dir2=pl_dir_28ghz, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_15ghz + dataset_28ghz
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_sub6+15+28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6/train/RGB"
        pl_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6/train/pl"

        rgb_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/train/RGB"
        pl_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/train/pl"

        rgb_dir_28ghz = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28ghz = "/data1/smr_data/WiCo_data/70-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)
        dataset_28ghz = RGB2PLDataset(data_dir=rgb_dir_28ghz, data_dir2=pl_dir_28ghz, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_250_sub6+15+28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/RGB"
        pl_dir_sub6 = "/data1/smr_data/WiCo_data/250-1.6/train/pl"

        rgb_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/RGB"
        pl_dir_15ghz = "/data1/smr_data/WiCo_data/250-15/train/pl"

        rgb_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/RGB"
        pl_dir_28ghz = "/data1/smr_data/WiCo_data/250-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)
        dataset_28ghz = RGB2PLDataset(data_dir=rgb_dir_28ghz, data_dir2=pl_dir_28ghz, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 + dataset_15ghz + dataset_28ghz
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_1.6":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_sub6 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-1.6/train/RGB"
        pl_dir_sub6 = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-1.6/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_50_28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_28 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGB2PL_80_28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_28 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        pl_dir_28 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_28 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_80_100":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB_80"
        pl_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl_80"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_100":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_100":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader



    elif name == "RGB2PL_80_500":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_80_400":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_15_20":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(20, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_15_50":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_15_70":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_15_100":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_15_150":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_15_200":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_15_300":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-15-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader



    elif name == "RGB2PL_70_sub6_20":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(20, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_sub6_50":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_sub6_70":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_sub6_100":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_sub6_150":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_sub6_300":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    
    

    elif name == "RGB2PL_70_28_50":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(50, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGB2PL_70_28_70":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(70, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_28_100":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(100, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_28_150":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(150, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_28_200":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_28_300":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28-f/val/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_500":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_600":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(600, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_400":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_700":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(700, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_50_800":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(800, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_500":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_900":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(900, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_28_500":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(500, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_28_300":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_28_400":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_400":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(400, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader



    elif name == "RGB2PL_80_200":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_80_300":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/80-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_200":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_300":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_200":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(200, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_50_300":
        """Load a custom RGB2PL dataset and randomly sample 100 samples with fixed seed."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/train/pl"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)
        dataset = dataset_28 
        
        # Set fixed random seed to ensure reproducible sampling
        random.seed(42)  # Fixed seed for reproducible results
        torch.manual_seed(42)
        
        # Randomly sample 100 indices from the dataset
        total_samples = len(dataset)
        sample_size = min(300, total_samples)  # Ensure we don't exceed available samples
        random_indices = random.sample(range(total_samples), sample_size)
        
        # Reset random state to avoid affecting other parts of the code
        random.seed()
        
        # Create a sampler for the random subset
        sampler = SubsetRandomSampler(random_indices)

        # Create a DataLoader for the dataset with the random sampler
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,  # Use sampler instead of shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGB2PL_28":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28/train/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_28 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGB2PL_1.6_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/test/RGB"
        pl_dir_sub6 = "/data1/smr_data/WiCo_data/70-1.6-f/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_sub6, data_dir2=pl_dir_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    




    elif name == "RGB2PL_200_28_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/test/RGB"
        pl_dir_200_28 = "/data1/smr_data/WiCo_data/200-28/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_200_28, data_dir2=pl_dir_200_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_300_28_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_300_28 = "/data1/smr_data/WiCo_data/300-28/test/RGB"
        pl_dir_300_28 = "/data1/smr_data/WiCo_data/300-28/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_300_28, data_dir2=pl_dir_300_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_250_28_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_250_28 = "/data1/smr_data/WiCo_data/250-28/test/RGB"
        pl_dir_250_28 = "/data1/smr_data/WiCo_data/250-28/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_250_28, data_dir2=pl_dir_250_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_250_15_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_250_15 = "/data1/smr_data/WiCo_data/250-15/test/RGB"
        pl_dir_250_15 = "/data1/smr_data/WiCo_data/250-15/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_250_15, data_dir2=pl_dir_250_15, transform=transform, transform2=transform2, freq_id=1, freq_value=15)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_250_sub6_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_250_sub6 = "/data1/smr_data/WiCo_data/250-1.6/test/RGB"
        pl_dir_250_sub6 = "/data1/smr_data/WiCo_data/250-1.6/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_250_sub6, data_dir2=pl_dir_250_sub6, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_80_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_80 = "/data1/smr_data/WiCo_data/80-28/test/RGB"
        pl_dir_80 = "/data1/smr_data/WiCo_data/80-28/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    


    elif name == "RGB2PL_70_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/test/RGB"
        pl_dir_70 = "/data1/smr_data/WiCo_data/70-28-f/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_50_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/data1/smr_data/WiCo_data/50-28/test/RGB"
        pl_dir_50 = "/data1/smr_data/WiCo_data/50-28/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_sub6 = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_sub6 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    


    elif name == "RGB2PL_15_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/test/RGB"
        pl_dir_15ghz = "/data1/smr_data/WiCo_data/70-15/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)

        dataset = dataset_15ghz 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_50_28_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/50-28/test/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/50-28/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_28 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGB2PL_80_28_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_28 = "/home/smr/smr_base_model/VQGAN/data/data_random/test/RGB_80"
        pl_dir_28 = "/home/smr/smr_base_model/VQGAN/data/data_random/test/pl_80"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=2, freq_value=28)

        dataset = dataset_28 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGB2PL_15_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_15ghz = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-15/test/RGB"
        pl_dir_15ghz = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70-15/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_15ghz = RGB2PLDataset(data_dir=rgb_dir_15ghz, data_dir2=pl_dir_15ghz, transform=transform, transform2=transform2, freq_id=1, freq_value=15)

        dataset = dataset_15ghz 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGB2PL_28_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-28/test/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-28/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=0, freq_value=28)

        dataset = dataset_28 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_70_sub6_test":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/test/RGB"
        pl_dir_28 = "/data1/smr_data/WiCo_data/70-1.6-f/test/pl"

        

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_28 = RGB2PLDataset(data_dir=rgb_dir_28, data_dir2=pl_dir_28, transform=transform, transform2=transform2, freq_id=0, freq_value=28)

        dataset = dataset_28 
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

#### 微调的数据集RGBD、pl、RGBD2PL
###63-50_400s
    elif name == "RGB_D_50_400s":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_400/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_400/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_400s":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_400/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGBD2PL_50_400s":
        "Load a custom dataset with no categories (all images in a singleee folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_400/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_400/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_400/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGB2PL_70_15ghz":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/dataset_kaiyuan//"
        dep_dir = "/home/smr/smr_base_model/VQGAN/data/dataset_kaiyuan/dep/"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/dataset_kaiyuan/dep"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGB2PL_70_kk":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/dataset_kaiyuan/RGB/"
       
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/dataset_kaiyuan/pl/"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader



    ###63-50_500s
    elif name == "RGB_D_50_500s":
        "Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_500/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_500/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_500s":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_500/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGBD2PL_50_500s":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_500/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_500/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_500/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    


    ###63-50_300s
    elif name == "RGB_D_50_300s":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_300/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_300/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_300s":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_300/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGBD2PL_50_300s":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_300/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_300/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_300/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    ###63-50_200s
    elif name == "RGB_D_50_200s":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_200/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_200/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_200s":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_200/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGBD2PL_50_200s":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_200/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_200/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_200/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    ###63-50_100s
    elif name == "RGB_D_50_100s":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_100/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_100/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_100s":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_100/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGBD2PL_50_100s":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_100/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_100/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_100/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    ###63-50_50s
    elif name == "RGB_D_50_50s":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_50/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_50/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_50s":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_50/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGBD2PL_50_50s":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_50/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_50/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_50/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    ###63-50_40s
    elif name == "RGB_D_50_40s":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_40/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_40/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_40s":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_40/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGBD2PL_50_40s":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_40/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_40/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_40/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    ###63-50_30s
    elif name == "RGB_D_50_30s":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_30/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_30/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "pl_50_30s":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_30/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGBD2PL_50_30s":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_30/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_30/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train_30/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB_63_input_height":
        """Load a custom dataset with no categories (all images in a single folder)."""

        data_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomImageDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_63":
        """Load a custom dataset with no categories (all images in a single folder)."""

        data_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomImageDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_D_63":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/train/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/train/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_50":
        """Load a custom dataset with no categories (all images in a single folder)."""

        data_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomImageDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "RGB_D_50":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
    elif name == "RGB_D_70":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/train/RGB"
        dep_data_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/train/dep"

        # Define the transform for the images
        rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        dep_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = RGBDDataset(rgb_dir=rgb_data_dir, dep_dir=dep_data_dir, rgb_transform=rgb_transform, dep_transform=dep_transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader
    
   

    elif name == "RGB_70":
        """Load a custom dataset with no categories (all images in a single folder)."""

        data_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomImageDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_80":
        """Load a custom dataset with no categories (all images in a single folder)."""

        data_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomImageDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_multi_height_50+63+70":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_50m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        data_dir_63m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        data_dir_70m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        data_dir_80m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomImageDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomImageDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomImageDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomImageDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_50m + dataset_63m + dataset_70m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_multi_height_50+63+80":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_50m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        data_dir_63m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        data_dir_70m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        data_dir_80m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomImageDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomImageDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomImageDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomImageDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_50m + dataset_63m + dataset_80m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_multi_height_50+70+80":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_50m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        data_dir_63m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        data_dir_70m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        data_dir_80m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomImageDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomImageDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomImageDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomImageDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_50m + dataset_70m + dataset_80m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader

    elif name == "RGB_multi_height_63+70+80":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_50m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        data_dir_63m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        data_dir_70m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        data_dir_80m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomImageDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomImageDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomImageDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomImageDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_63m + dataset_70m + dataset_80m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "RGB_all_height":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir_50m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        data_dir_63m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        data_dir_70m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        data_dir_80m = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomImageDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomImageDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomImageDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomImageDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_50m + dataset_63m + dataset_70m + dataset_80m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        return dataloader


    elif name == "pl_50":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
   

    elif name == "pl_63":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/train/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "pl_70":
        # 创建数据集和数据加载器
        data_dir = '/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/train/pl'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "pl_80":
        # 创建数据集和数据加载器
        data_dir = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80'

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset = CustomPLDataset(data_dir=data_dir, transform=transform)

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "pl_multi_height_50+63+70":
        # 创建数据集和数据加载器
        data_dir_50m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50'
        data_dir_63m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63'
        data_dir_70m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70'
        data_dir_80m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80'
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomPLDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomPLDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomPLDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomPLDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_50m + dataset_63m + dataset_70m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "pl_multi_height_50+63+80":
        # 创建数据集和数据加载器
        data_dir_50m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50'
        data_dir_63m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63'
        data_dir_70m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70'
        data_dir_80m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80'
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomPLDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomPLDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomPLDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomPLDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_50m + dataset_63m + dataset_80m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "pl_multi_height_50+70+80":
        # 创建数据集和数据加载器
        data_dir_50m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50'
        data_dir_63m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63'
        data_dir_70m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70'
        data_dir_80m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80'
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomPLDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomPLDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomPLDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomPLDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_50m + dataset_70m + dataset_80m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "pl_multi_height_63+70+80":
        # 创建数据集和数据加载器
        data_dir_50m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50'
        data_dir_63m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63'
        data_dir_70m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70'
        data_dir_80m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80'
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomPLDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomPLDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomPLDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomPLDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_63m + dataset_70m + dataset_80m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )


    elif name == "pl_all_height":
        # 创建数据集和数据加载器
        data_dir_50m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50'
        data_dir_63m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63'
        data_dir_70m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70'
        data_dir_80m = '/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80'
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])

        # Create the dataset from the folder of images
        dataset_50m = CustomPLDataset(data_dir=data_dir_50m, transform=transform)
        dataset_63m = CustomPLDataset(data_dir=data_dir_63m, transform=transform)
        dataset_70m = CustomPLDataset(data_dir=data_dir_70m, transform=transform)
        dataset_80m = CustomPLDataset(data_dir=data_dir_80m, transform=transform)
        dataset = dataset_50m + dataset_63m + dataset_70m + dataset_80m

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL":
        """Load a custom dataset with no categories (all images in a single folder)."""
        data_dir = "/home/smr/smr_base_model/VQGAN/data/my_data/RGB_63m"
        # 创建数据集和数据加载器
        folder_path = "/home/smr/smr_base_model/VQGAN/data/my_data/pl_63m"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=data_dir, data_dir2=folder_path, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_50":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_63":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGBD2PL_63":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/train/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/train/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    

    elif name == "RGBD2PL_50":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGBD2PL_70":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/train/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/train/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/train/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
        
    
    


    elif name == "RGB2PL_80":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_80_test":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/test/RGB_80"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/test/pl_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGBD2PL_63_test":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/test/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/test/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/test/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGBD2PL_50_test":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/test/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/test/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/50_28/test/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader
    
    elif name == "RGBD2PL_70_test":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/test/RGB"
        dep_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/test/dep"
        # 创建数据集和数据加载器
        pl_dir = "/mnt/wwn-0x5000c500f6ba760d/SMR_dataset/70m_full/test/pl"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGBD2PLDataset(data_dir=rgb_dir, data_dir2=dep_dir, data_dir3=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    

    elif name == "RGB2PL_70_1.6ghz_test":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/test/RGB_70"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/test/pl_70_1.6"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_5.9ghz_test":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/5.9ghz/test/RGB_70"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/5.9ghz/test/pl_70_5.9"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_70_15ghz_test":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/test/RGB_70"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/test/pl_70_15"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_63_test":
        """Load a custom dataset with no categories (all images in a single folder)."""
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/test/RGB_63"
        # 创建数据集和数据加载器
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_random/test/pl_63"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])
        # Create the dataset from the folder of images
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2)
        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    

    elif name == "RGB2PL_multi_height_50+63+70":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        pl_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50"

        rgb_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        pl_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63"

        rgb_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        pl_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70"

        rgb_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        pl_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_50m = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2)
        dataset_63m = RGB2PLDataset(data_dir=rgb_dir_63, data_dir2=pl_dir_63, transform=transform, transform2=transform2)
        dataset_70m = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2)
        dataset_80m = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2)

        dataset = dataset_50m +dataset_63m + dataset_70m
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_multi_height_50+70+80":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        pl_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50"

        rgb_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        pl_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63"

        rgb_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        pl_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70"

        rgb_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        pl_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_50m = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2)
        dataset_63m = RGB2PLDataset(data_dir=rgb_dir_63, data_dir2=pl_dir_63, transform=transform, transform2=transform2)
        dataset_70m = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2)
        dataset_80m = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2)

        dataset = dataset_50m + dataset_70m + dataset_80m
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_multi_height_50+63+80":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        pl_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50"

        rgb_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        pl_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63"

        rgb_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        pl_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70"

        rgb_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        pl_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_50m = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2)
        dataset_63m = RGB2PLDataset(data_dir=rgb_dir_63, data_dir2=pl_dir_63, transform=transform, transform2=transform2)
        dataset_70m = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2)
        dataset_80m = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2)

        dataset = dataset_50m +dataset_63m + dataset_80m
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_multi_height_63+70+80":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        pl_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50"

        rgb_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        pl_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63"

        rgb_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        pl_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70"

        rgb_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        pl_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_50m = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2)
        dataset_63m = RGB2PLDataset(data_dir=rgb_dir_63, data_dir2=pl_dir_63, transform=transform, transform2=transform2)
        dataset_70m = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2)
        dataset_80m = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2)

        dataset = dataset_63m + dataset_70m + dataset_80m
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader


    elif name == "RGB2PL_all_height":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_50"
        pl_dir_50 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_50"

        rgb_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_63"
        pl_dir_63 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_63"

        rgb_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_70"
        pl_dir_70 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_70"

        rgb_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/RGB_80"
        pl_dir_80 = "/home/smr/smr_base_model/VQGAN/data/data_random/train/pl_80"
        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_50m = RGB2PLDataset(data_dir=rgb_dir_50, data_dir2=pl_dir_50, transform=transform, transform2=transform2)
        dataset_63m = RGB2PLDataset(data_dir=rgb_dir_63, data_dir2=pl_dir_63, transform=transform, transform2=transform2)
        dataset_70m = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2)
        dataset_80m = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2)

        dataset = dataset_50m + dataset_63m + dataset_70m + dataset_80m
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        return dataloader

    elif name == "RGB2PL_multi_height_63+80":
        """Load a custom dataset with no categories (all images in a single folder)."""

        rgb_dir_63 = "/home/smr/smr_base_model/VQGAN/data/my_data/RGB_63m"
        pl_dir_63 = "/home/smr/smr_base_model/VQGAN/data/my_data/pl_63m"

        rgb_dir_70 = "/home/smr/smr_base_model/VQGAN/data/my_data/RGB_70m"
        pl_dir_70 = "/home/smr/smr_base_model/VQGAN/data/my_data/pl_70m"

        rgb_dir_80 = "/home/smr/smr_base_model/VQGAN/data/my_data/RGB_80m"
        pl_dir_80 = "/home/smr/smr_base_model/VQGAN/data/my_data/pl_80m"

        # Define the transform for the images
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize the images
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize images to the target size
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize the images
        ])


        # Create the dataset from the folder of images
        dataset_63m = RGB2PLDataset(data_dir=rgb_dir_63, data_dir2=pl_dir_63, transform=transform, transform2=transform2)
        dataset_70m = RGB2PLDataset(data_dir=rgb_dir_70, data_dir2=pl_dir_70, transform=transform, transform2=transform2)
        dataset_80m = RGB2PLDataset(data_dir=rgb_dir_80, data_dir2=pl_dir_80, transform=transform, transform2=transform2)

        dataset = dataset_80m + dataset_63m
        #print('dataset',dataset[])

        # Create a DataLoader for the dataset
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )


        # 遍历数据集
        '''for batch_idx, (rgb_images, pl_images) in enumerate(dataloader):
            # rgb_images 包含 RGB 图像，pl_images 包含单通道图像
            # 注意：rgb_images 和 pl_images 的形状和内容取决于你的 dataset 和 transform

            # 打印批次索引和图像形状
            print(f"Batch {batch_idx + 1}:")
            print(f"  RGB Image Shape: {rgb_images.shape}")
            print(f"  PL Image Shape: {pl_images.shape}")'''



        return dataloader

    elif name == "RGB2PL_70_1.6ghz":
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/1.6ghz/train/RGB_70"
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/1.6ghz/train/pl_70_1.6"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        return dataloader
    elif name == "RGB2PL_70_15ghz":
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/train/RGB_70"
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/train/pl_70_15"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2, freq_id=1, freq_value=15.0)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        return dataloader
    elif name == "RGB2PL_70_28ghz":
        rgb_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/28ghz/train/RGB_70"
        pl_dir = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/28ghz/train/pl_70_28"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset = RGB2PLDataset(data_dir=rgb_dir, data_dir2=pl_dir, transform=transform, transform2=transform2, freq_id=2, freq_value=28.0)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        return dataloader
    elif name == "RGB2PL_70_1.6+15ghz":
        rgb_dir_1 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/1.6ghz/train/RGB_70"
        pl_dir_1 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/1.6ghz/train/pl_70_1.6"
        rgb_dir_2 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/train/RGB_70"
        pl_dir_2 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/train/pl_70_15"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset1 = RGB2PLDataset(data_dir=rgb_dir_1, data_dir2=pl_dir_1, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset2 = RGB2PLDataset(data_dir=rgb_dir_2, data_dir2=pl_dir_2, transform=transform, transform2=transform2, freq_id=1, freq_value=15.0)
        dataset = ConcatDataset([dataset1, dataset2])
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        return dataloader
    elif name == "RGB2PL_70_1.6+28ghz":
        rgb_dir_1 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/1.6ghz/train/RGB_70"
        pl_dir_1 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/1.6ghz/train/pl_70_1.6"
        rgb_dir_2 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/28ghz/train/RGB_70"
        pl_dir_2 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/28ghz/train/pl_70_28"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset1 = RGB2PLDataset(data_dir=rgb_dir_1, data_dir2=pl_dir_1, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset2 = RGB2PLDataset(data_dir=rgb_dir_2, data_dir2=pl_dir_2, transform=transform, transform2=transform2, freq_id=2, freq_value=28.0)
        dataset = ConcatDataset([dataset1, dataset2])
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        return dataloader
    elif name == "RGB2PL_70_15+28ghz":
        rgb_dir_1 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/train/RGB_70"
        pl_dir_1 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/train/pl_70_15"
        rgb_dir_2 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/28ghz/train/RGB_70"
        pl_dir_2 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/28ghz/train/pl_70_28"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset1 = RGB2PLDataset(data_dir=rgb_dir_1, data_dir2=pl_dir_1, transform=transform, transform2=transform2, freq_id=1, freq_value=15.0)
        dataset2 = RGB2PLDataset(data_dir=rgb_dir_2, data_dir2=pl_dir_2, transform=transform, transform2=transform2, freq_id=2, freq_value=28.0)
        dataset = ConcatDataset([dataset1, dataset2])
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        return dataloader
    elif name == "RGB2PL_70_1.6+15+28ghz":
        rgb_dir_1 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/1.6ghz/train/RGB_70"
        pl_dir_1 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/1.6ghz/train/pl_70_1.6"
        rgb_dir_2 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/train/RGB_70"
        pl_dir_2 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/15ghz/train/pl_70_15"
        rgb_dir_3 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/28ghz/train/RGB_70"
        pl_dir_3 = "/home/smr/smr_base_model/VQGAN/data/data_70_multi_fc/28ghz/train/pl_70_28"
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        transform2 = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        dataset1 = RGB2PLDataset(data_dir=rgb_dir_1, data_dir2=pl_dir_1, transform=transform, transform2=transform2, freq_id=0, freq_value=1.6)
        dataset2 = RGB2PLDataset(data_dir=rgb_dir_2, data_dir2=pl_dir_2, transform=transform, transform2=transform2, freq_id=1, freq_value=15.0)
        dataset3 = RGB2PLDataset(data_dir=rgb_dir_3, data_dir2=pl_dir_3, transform=transform, transform2=transform2, freq_id=2, freq_value=28.0)
        dataset = ConcatDataset([dataset1, dataset2, dataset3])
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        return dataloader