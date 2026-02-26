import numpy as np
import pickle
import os

# Supervised model results
supervised_dsc = np.load('Results/Statistics/Valenciennes_NET/DSC_Validation.npy')
supervised_loss = np.load('Results/Statistics/Valenciennes_NET/Losses_Validation.npy')
with open('Results/Statistics/Valenciennes_NET/DSC_PerClass_Validation.pkl', 'rb') as f:
    supervised_dsc_per_class = pickle.load(f)

# Semi-supervised model results
semi_dsc = np.load('Results/Statistics/Boosted_Valenciennes_NET/DSC_Validation.npy')
semi_loss = np.load('Results/Statistics/Boosted_Valenciennes_NET/Losses_Validation.npy')
with open('Results/Statistics/Boosted_Valenciennes_NET/DSC_PerClass_Validation.pkl', 'rb') as f:
    semi_dsc_per_class = pickle.load(f)

# Find best epoch for each model (minimum validation loss)
supervised_best_epoch = np.argmin(supervised_loss)
semi_best_epoch = np.argmin(semi_loss)

# Extract best results
supervised_best_dsc = supervised_dsc[supervised_best_epoch]
supervised_best_loss = supervised_loss[supervised_best_epoch]
supervised_best_dsc_per_class = supervised_dsc_per_class[supervised_best_epoch]

semi_best_dsc = semi_dsc[semi_best_epoch]
semi_best_loss = semi_loss[semi_best_epoch]
semi_best_dsc_per_class = semi_dsc_per_class[semi_best_epoch]

# Calculate relative gains
dsc_gain = ((semi_best_dsc - supervised_best_dsc) / supervised_best_dsc) * 100
loss_reduction = ((supervised_best_loss - semi_best_loss) / supervised_best_loss) * 100

print("="*60)
print("SUPERVISED MODEL (Valenciennes_NET)")
print("="*60)
print(f"Best epoch: {supervised_best_epoch + 1}")
print(f"DSC Global: {supervised_best_dsc:.4f}")
print(f"Loss Validation: {supervised_best_loss:.4f}")
print(f"Background: {supervised_best_dsc_per_class['Background']:.4f}")
print(f"RV: {supervised_best_dsc_per_class['RV']:.4f}")
print(f"Myocardium: {supervised_best_dsc_per_class['Myocardium']:.4f}")
print(f"LV: {supervised_best_dsc_per_class['LV']:.4f}")

print("\n" + "="*60)
print("SEMI-SUPERVISED MODEL (Boosted_Valenciennes_NET)")
print("="*60)
print(f"Best epoch: {semi_best_epoch + 1}")
print(f"DSC Global: {semi_best_dsc:.4f}")
print(f"Loss Validation: {semi_best_loss:.4f}")
print(f"Background: {semi_best_dsc_per_class['Background']:.4f}")
print(f"RV: {semi_best_dsc_per_class['RV']:.4f}")
print(f"Myocardium: {semi_best_dsc_per_class['Myocardium']:.4f}")
print(f"LV: {semi_best_dsc_per_class['LV']:.4f}")

print("\n" + "="*60)
print("COMPARATIVE GAINS")
print("="*60)
print(f"DSC Global gain: +{dsc_gain:.2f}%")
print(f"Loss reduction: -{loss_reduction:.2f}%")
print(f"Background gain: +{((semi_best_dsc_per_class['Background'] - supervised_best_dsc_per_class['Background']) / supervised_best_dsc_per_class['Background']) * 100:.2f}%")
print(f"RV gain: +{((semi_best_dsc_per_class['RV'] - supervised_best_dsc_per_class['RV']) / supervised_best_dsc_per_class['RV']) * 100:.2f}%")
print(f"Myocardium gain: +{((semi_best_dsc_per_class['Myocardium'] - supervised_best_dsc_per_class['Myocardium']) / supervised_best_dsc_per_class['Myocardium']) * 100:.2f}%")
print(f"LV gain: +{((semi_best_dsc_per_class['LV'] - supervised_best_dsc_per_class['LV']) / supervised_best_dsc_per_class['LV']) * 100:.2f}%")

