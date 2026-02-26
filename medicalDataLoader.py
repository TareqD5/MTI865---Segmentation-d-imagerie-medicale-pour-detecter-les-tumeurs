from __future__ import print_function, division
import os
import torch
import pandas as pd
from skimage import io, transform
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from PIL import Image, ImageOps
from random import random, randint

# Ignore warnings
import warnings

import pdb

warnings.filterwarnings("ignore")


def make_dataset(root, mode):
    assert mode in ['train','val', 'test', 'unlabeled']
    items = []

    if mode == 'train':
        train_img_path = os.path.join(root, 'train', 'Img')
        train_mask_path = os.path.join(root, 'train', 'GT')

        images = os.listdir(train_img_path)
        labels = os.listdir(train_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(train_img_path, it_im), os.path.join(train_mask_path, it_gt))
            items.append(item)
    
    elif mode == 'unlabeled':
        unlabeled_img_path = os.path.join(root, 'train', 'Img-Unlabeled')
        
        if os.path.exists(unlabeled_img_path):
            images = os.listdir(unlabeled_img_path)
            images.sort()
            
            for it_im in images:
                item = os.path.join(unlabeled_img_path, it_im)
                items.append(item)


    elif mode == 'val':
        val_img_path = os.path.join(root, 'val', 'Img')
        val_mask_path = os.path.join(root, 'val', 'GT')

        images = os.listdir(val_img_path)
        labels = os.listdir(val_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(val_img_path, it_im), os.path.join(val_mask_path, it_gt))
            items.append(item)
    else:
        test_img_path = os.path.join(root, 'test', 'Img')
        test_mask_path = os.path.join(root, 'test', 'GT')

        images = os.listdir(test_img_path)
        labels = os.listdir(test_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(test_img_path, it_im), os.path.join(test_mask_path, it_gt))
            items.append(item)

    return items


class MedicalImageDataset(Dataset):
    """Face Landmarks dataset."""

    def __init__(self, mode, root_dir, transform=None, mask_transform=None, augment=False, equalize=False):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.mask_transform = mask_transform
        self.imgs = make_dataset(root_dir, mode)
        self.augmentation = augment
        self.equalize = equalize
        self.mode = mode

    def __len__(self):
        return len(self.imgs)

    def augment(self, img, mask):
        # Vertical flip
        if random() > 0.5:
            img = ImageOps.flip(img)
            mask = ImageOps.flip(mask)
        # Horizontal flip (mirror)
        if random() > 0.5:
            img = ImageOps.mirror(img)
            mask = ImageOps.mirror(mask)
        # Rotation
        if random() > 0.5:
            angle = random() * 60 - 30
            img = img.rotate(angle, resample=Image.BILINEAR)
            mask = mask.rotate(angle, resample=Image.NEAREST) 
        # Brightness adjustment
        if random() > 0.5:
            import random as rnd
            factor = 0.8 + random() * 0.4  # 0.8 to 1.2
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(factor)
        # Contrast adjustment
        if random() > 0.5:
            factor = 0.8 + random() * 0.4  # 0.8 to 1.2
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(factor)
        return img, mask

    def __getitem__(self, index):
        img_path, mask_path = self.imgs[index]
        img = Image.open(img_path)
        mask = Image.open(mask_path).convert('L')

        if self.equalize:
            img = ImageOps.equalize(img)

        if self.augmentation:
            img, mask = self.augment(img, mask)

        if self.transform:
            img = self.transform(img)
            mask = self.mask_transform(mask)

        return [img, mask, img_path]


class UnlabeledMedicalImageDataset(Dataset):
    """
    Dataset for unlabeled images used in semi-supervised learning.
    Can return two differently augmented versions of the same image for consistency regularization.
    """
    
    def __init__(self, root_dir, transform=None, augment_weak=False, augment_strong=False, equalize=False):
        """
        Args:
            root_dir: Root directory containing the data
            transform: Base transform (usually ToTensor)
            augment_weak: Whether to apply weak augmentation (for teacher)
            augment_strong: Whether to apply strong augmentation (for student)
            equalize: Whether to apply histogram equalization
        """
        self.root_dir = root_dir
        self.transform = transform
        self.augment_weak = augment_weak
        self.augment_strong = augment_strong
        self.equalize = equalize
        self.imgs = make_dataset(root_dir, 'unlabeled')
    
    def __len__(self):
        return len(self.imgs)
    
    def augment_weak_fn(self, img):
        """Weak augmentation"""
        if random() > 0.5:
            img = ImageOps.flip(img)
        if random() > 0.5:
            img = ImageOps.mirror(img)
        if random() > 0.5:
            angle = random() * 20 - 10
            img = img.rotate(angle)
        return img
    
    def augment_strong_fn(self, img):
        """Strong augmentation"""
        if random() > 0.5:
            img = ImageOps.flip(img)
        if random() > 0.5:
            img = ImageOps.mirror(img)
        if random() > 0.5:
            angle = random() * 60 - 30
            img = img.rotate(angle)
        return img
    
    def __getitem__(self, index):
        img_path = self.imgs[index]
        img = Image.open(img_path)
        
        if self.equalize:
            img = ImageOps.equalize(img)
        
        # Create two versions: one for teacher (weak aug) and one for student (strong aug)
        img_weak = img.copy()
        img_strong = img.copy()
        
        if self.augment_weak:
            img_weak = self.augment_weak_fn(img_weak)
        if self.augment_strong:
            img_strong = self.augment_strong_fn(img_strong)
        
        if self.transform:
            img_weak = self.transform(img_weak)
            img_strong = self.transform(img_strong)
        
        # Return both versions for consistency loss
        return [img_weak, img_strong, img_path]