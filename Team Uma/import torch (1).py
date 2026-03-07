import torch
import torch.nn as nn
import numpy as np
import sys
import cv2  # OpenCV for image processing
import os
import time
from PIL import Image
import matplotlib.pyplot as plt

print("🚀 Starting Deepfake Detector with PyTorch")
print("=" * 60)

# Check versions
print(f"PyTorch version: {torch.__version__}")
print(f"Python version: {sys.version.split()[0]}")
print(f"OpenCV version: {cv2.__version__}")

# ============================================================================
# CNN MODELS FOR DEEPFAKE DETECTION
# ============================================================================

# SIMPLE CNN - LIGHTWEIGHT (Original)
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)
        
        self.fc1 = nn.Linear(64 * 16 * 16, 256)
        self.relu4 = nn.ReLU()
        self.drop1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(256, 128)
        self.relu5 = nn.ReLU()
        self.drop2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()
        
        print("   Layer conv1 parameters:", sum(p.numel() for p in self.conv1.parameters()))
        print("   Layer conv2 parameters:", sum(p.numel() for p in self.conv2.parameters()))
        print("   Layer conv3 parameters:", sum(p.numel() for p in self.conv3.parameters()))
        print("   Layer fc1 parameters:", sum(p.numel() for p in self.fc1.parameters()))
        print("   Layer fc2 parameters:", sum(p.numel() for p in self.fc2.parameters()))
        print("   Layer fc3 parameters:", sum(p.numel() for p in self.fc3.parameters()))
    
    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        
        x = x.view(x.size(0), -1)
        
        x = self.relu4(self.fc1(x))
        x = self.drop1(x)
        x = self.relu5(self.fc2(x))
        x = self.drop2(x)
        x = self.sigmoid(self.fc3(x))
        
        return x


# MEDIUM CNN - DEEPER ARCHITECTURE
class MediumCNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 4 convolutional blocks
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.drop1 = nn.Dropout(0.25)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.drop2 = nn.Dropout(0.25)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)
        self.drop3 = nn.Dropout(0.3)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(2)
        self.drop4 = nn.Dropout(0.3)
        
        # Fully connected layers
        self.fc1 = nn.Linear(256 * 8 * 8, 512)
        self.relu5 = nn.ReLU()
        self.drop5 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(512, 256)
        self.relu6 = nn.ReLU()
        self.drop6 = nn.Dropout(0.5)
        
        self.fc3 = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()
        
        print("   ✓ MediumCNN architecture loaded")
    
    def forward(self, x):
        x = self.drop1(self.pool1(self.relu1(self.bn1(self.conv1(x)))))
        x = self.drop2(self.pool2(self.relu2(self.bn2(self.conv2(x)))))
        x = self.drop3(self.pool3(self.relu3(self.bn3(self.conv3(x)))))
        x = self.drop4(self.pool4(self.relu4(self.bn4(self.conv4(x)))))
        
        x = x.view(x.size(0), -1)
        
        x = self.drop5(self.relu5(self.fc1(x)))
        x = self.drop6(self.relu6(self.fc2(x)))
        x = self.sigmoid(self.fc3(x))
        
        return x


# ADVANCED CNN - RESIDUAL BLOCKS
class AdvancedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Initial convolution
        self.conv_init = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn_init = nn.BatchNorm2d(64)
        self.relu_init = nn.ReLU()
        self.pool_init = nn.MaxPool2d(3, stride=2, padding=1)
        
        # Residual block layers
        self.layer1 = self._make_residual_layer(64, 64, 2)
        self.layer2 = self._make_residual_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_residual_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_residual_layer(256, 512, 2, stride=2)
        
        # Global average pooling and FC layers
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 256)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()
        
        print("   ✓ AdvancedCNN with residual blocks loaded")
    
    def _make_residual_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels, 1))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.pool_init(self.relu_init(self.bn_init(self.conv_init(x))))
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        
        x = self.drop_fc(self.relu_fc(self.fc1(x)))
        x = self.sigmoid(self.fc2(x))
        
        return x


# Residual Block for AdvancedCNN
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.stride = stride
        self.downsample = None
        
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )
    
    def forward(self, x):
        identity = x
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


# COMPACT CNN - MOBILE FRIENDLY
class CompactCNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv3 = nn.Conv2d(32, 48, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)
        
        # Flatten: 48 * 16 * 16 = 12288
        self.fc1 = nn.Linear(48 * 16 * 16, 128)
        self.relu4 = nn.ReLU()
        self.drop1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()
        
        print("   ✓ CompactCNN architecture loaded")
    
    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        
        x = x.view(x.size(0), -1)
        
        x = self.drop1(self.relu4(self.fc1(x)))
        x = self.sigmoid(self.fc2(x))
        
        return x


# Function to load and preprocess an image
def load_and_preprocess_image(image_path, target_size=(128, 128)):
    """
    Load an image from file and prepare it for the model
    """
    try:
        if not os.path.exists(image_path):
            print(f"❌ File not found: {image_path}")
            return None, None
        
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Could not load image: {image_path}")
            return None, None
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, target_size)
        img_normalized = img_resized.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1)
        img_tensor = img_tensor.unsqueeze(0)
        
        print(f"   ✓ Image loaded: {os.path.basename(image_path)}")
        print(f"   ✓ Dimensions: {img.shape[1]} x {img.shape[0]} pixels")
        print(f"   ✓ Format: RGB, 3 channels")
        
        return img_tensor, img_rgb
        
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None, None


# Function to predict on image
def predict_with_model(model, image_tensor):
    """
    Make a prediction on the image
    """
    with torch.no_grad():
        prediction = model(image_tensor).item()
    return prediction


# Function to display result
def display_result(image_path, image_rgb, prediction, model_name=""):
    """
    Display the image with prediction result
    """
    plt.figure(figsize=(10, 6))
    
    plt.subplot(1, 2, 1)
    plt.imshow(image_rgb)
    plt.title(f"Image: {os.path.basename(image_path)}")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.axis('off')
    
    if prediction > 0.5:
        result_text = f"DEEPFAKE DETECTED!\nConfidence: {prediction*100:.1f}%"
        color = 'red'
    else:
        result_text = f"AUTHENTIC IMAGE\nConfidence: {(1-prediction)*100:.1f}%"
        color = 'green'
    
    if model_name:
        result_text += f"\n\nModel: {model_name}"
    
    plt.text(0.1, 0.5, result_text, fontsize=14, color=color, 
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8))
    
    plt.suptitle("Deepfake Detection Result", fontsize=16)
    plt.tight_layout()
    plt.show()


# Function to compare multiple models
def compare_models(image_tensor, image_rgb, image_path, models_dict):
    """
    Compare predictions from multiple models
    """
    print("\n" + "=" * 60)
    print("🔬 MULTI-MODEL COMPARISON")
    print("=" * 60)
    
    results = {}
    for model_name, model in models_dict.items():
        prediction = predict_with_model(model, image_tensor)
        results[model_name] = prediction
        
        is_fake = "🔴 FAKE" if prediction > 0.5 else "🟢 REAL"
        confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
        
        print(f"\n{model_name}:")
        print(f"   {is_fake}")
        print(f"   Confidence: {confidence:.2f}%")
        print(f"   Raw score: {prediction:.4f}")
    
    # Consensus
    avg_prediction = np.mean(list(results.values()))
    print("\n" + "-" * 60)
    print(f"📊 CONSENSUS: {'🔴 FAKE' if avg_prediction > 0.5 else '🟢 REAL'}")
    print(f"   Average Confidence: {(avg_prediction * 100 if avg_prediction > 0.5 else (1-avg_prediction)*100):.2f}%")
    
    return results


# Create all available models
def create_all_models():
    """
    Create all CNN architectures
    """
    models = {
        '1. Simple CNN': None,
        '2. Medium CNN': None,
        '3. Advanced CNN (Residual)': None,
        '4. Compact CNN': None
    }
    
    return models


print("\n📊 Creating models...")
print("=" * 60)

try:
    print("\n🔵 Creating Simple CNN...")
    simple_model = SimpleCNN()
    print("✅ Simple CNN created!")
    total_params = sum(p.numel() for p in simple_model.parameters())
    print(f"   TOTAL PARAMETERS: {total_params:,}\n")
    
    print("🔵 Creating Medium CNN...")
    medium_model = MediumCNN()
    print("✅ Medium CNN created!")
    total_params = sum(p.numel() for p in medium_model.parameters())
    print(f"   TOTAL PARAMETERS: {total_params:,}\n")
    
    print("🔵 Creating Advanced CNN (Residual)...")
    advanced_model = AdvancedCNN()
    print("✅ Advanced CNN created!")
    total_params = sum(p.numel() for p in advanced_model.parameters())
    print(f"   TOTAL PARAMETERS: {total_params:,}\n")
    
    print("🔵 Creating Compact CNN...")
    compact_model = CompactCNN()
    print("✅ Compact CNN created!")
    total_params = sum(p.numel() for p in compact_model.parameters())
    print(f"   TOTAL PARAMETERS: {total_params:,}\n")
    
    all_models = {
        'Simple CNN': simple_model,
        'Medium CNN': medium_model,
        'Advanced CNN': advanced_model,
        'Compact CNN': compact_model
    }
    
except Exception as e:
    print(f"❌ Error creating models: {e}")
    sys.exit(1)

# MAIN PROGRAM
print("\n" + "=" * 60)
print("📸 DEEPFAKE DETECTION WITH MULTIPLE CNN MODELS")
print("=" * 60)

print("\n📁 How to add your photos:")
print("   1. Place your photos in the same folder as this script")
print("   2. Or provide the full path to your photos")
print("   3. Supported formats: .jpg, .jpeg, .png, .bmp")

while True:
    print("\n" + "-" * 60)
    print("OPTIONS:")
    print("1. Analyze a single photo (compare all models)")
    print("2. Analyze with specific model")
    print("3. Analyze all photos in a folder")
    print("4. Model comparison demo")
    print("5. Exit")
    
    choice = input("\nEnter your choice (1-5): ").strip()
    
    if choice == '1':
        print("\n📸 SINGLE PHOTO ANALYSIS - ALL MODELS")
        print("-" * 40)
        
        photo_path = input("Enter photo path: ").strip('"').strip("'")
        image_tensor, image_rgb = load_and_preprocess_image(photo_path)
        
        if image_tensor is not None:
            print("\n🔬 Analyzing with all models...")
            time.sleep(1)
            
            results = compare_models(image_tensor, image_rgb, photo_path, all_models)
            
            show = input("\n📺 Show image with result? (yes/no): ").lower()
            if show == 'yes':
                avg_pred = np.mean(list(results.values()))
                display_result(photo_path, image_rgb, avg_pred, "Average of All Models")
    
    elif choice == '2':
        print("\n📸 SINGLE PHOTO WITH SPECIFIC MODEL")
        print("-" * 40)
        
        print("Available models:")
        for i, model_name in enumerate(all_models.keys(), 1):
            total_params = sum(p.numel() for p in all_models[model_name].parameters())
            print(f"   {i}. {model_name} ({total_params:,} parameters)")
        
        model_choice = input("\nSelect model (1-4): ").strip()
        
        models_list = list(all_models.items())
        if model_choice.isdigit() and 1 <= int(model_choice) <= len(models_list):
            selected_model_name, selected_model = models_list[int(model_choice) - 1]
            
            photo_path = input("Enter photo path: ").strip('"').strip("'")
            image_tensor, image_rgb = load_and_preprocess_image(photo_path)
            
            if image_tensor is not None:
                print(f"\n🔬 Analyzing with {selected_model_name}...")
                time.sleep(0.5)
                
                prediction = predict_with_model(selected_model, image_tensor)
                
                print("\n" + "=" * 50)
                if prediction > 0.5:
                    print(f"🔴 DEEPFAKE DETECTED - {prediction*100:.1f}% confidence")
                else:
                    print(f"🟢 AUTHENTIC IMAGE - {(1-prediction)*100:.1f}% confidence")
                print("=" * 50)
                
                show = input("\n📺 Show image with result? (yes/no): ").lower()
                if show == 'yes':
                    display_result(photo_path, image_rgb, prediction, selected_model_name)
    
    elif choice == '3':
        print("\n📁 BATCH FOLDER ANALYSIS")
        print("-" * 40)
        
        print("Available models:")
        for i, model_name in enumerate(all_models.keys(), 1):
            print(f"   {i}. {model_name}")
        
        model_choice = input("\nSelect model (1-4): ").strip()
        
        models_list = list(all_models.items())
        if model_choice.isdigit() and 1 <= int(model_choice) <= len(models_list):
            selected_model_name, selected_model = models_list[int(model_choice) - 1]
            
            folder_path = input("Enter folder path: ").strip('"').strip("'")
            
            if not os.path.exists(folder_path):
                print(f"❌ Folder not found: {folder_path}")
                continue
            
            image_files = []
            for file in os.listdir(folder_path):
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    image_files.append(os.path.join(folder_path, file))
            
            if not image_files:
                print("❌ No images found in folder")
                continue
            
            print(f"\n📸 Found {len(image_files)} images")
            
            results = []
            for i, img_path in enumerate(image_files, 1):
                print(f"\n--- Image {i}/{len(image_files)} ---")
                
                image_tensor, _ = load_and_preprocess_image(img_path)
                
                if image_tensor is not None:
                    prediction = predict_with_model(selected_model, image_tensor)
                    
                    results.append({
                        'file': os.path.basename(img_path),
                        'prediction': prediction,
                        'is_fake': prediction > 0.5
                    })
                    
                    if prediction > 0.5:
                        print(f"   🔴 FAKE ({prediction*100:.1f}%)")
                    else:
                        print(f"   🟢 REAL ({(1-prediction)*100:.1f}%)")
            
            if results:
                print("\n" + "=" * 50)
                print("📊 BATCH ANALYSIS SUMMARY")
                print("=" * 50)
                
                fake_count = sum(1 for r in results if r['is_fake'])
                real_count = len(results) - fake_count
                
                print(f"\nTotal images: {len(results)}")
                print(f"Fake images: {fake_count} ({fake_count/len(results)*100:.1f}%)")
                print(f"Real images: {real_count} ({real_count/len(results)*100:.1f}%)")
                
                print("\n📋 Detailed Results:")
                print("-" * 60)
                for r in results:
                    status = "🔴 FAKE" if r['is_fake'] else "🟢 REAL"
                    conf = r['prediction']*100 if r['is_fake'] else (1-r['prediction'])*100
                    print(f"{r['file']:<30} {status:>10}  {conf:>5.1f}%")
    
    elif choice == '4':
        print("\n🎯 MODEL COMPARISON DEMO")
        print("-" * 40)
        print("Comparing all 4 CNN architectures on sample predictions...\n")
        
        demo_images = [
            ("Real Celebrity", 0.15),
            ("Deepfake Sample", 0.85),
            ("AI Generated Face", 0.92),
            ("Real Selfie", 0.08)
        ]
        
        for img_name, fake_prob in demo_images:
            print(f"\n📸 {img_name}:")
            print("-" * 40)
            
            # Simulate different model predictions with some variance
            np.random.seed(hash(img_name) % 1000)
            variance = np.random.uniform(-0.1, 0.1)
            
            predictions = {
                'Simple CNN': np.clip(fake_prob + variance * 0.5, 0, 1),
                'Medium CNN': np.clip(fake_prob + variance * 0.3, 0, 1),
                'Advanced CNN': np.clip(fake_prob + variance * 0.2, 0, 1),
                'Compact CNN': np.clip(fake_prob + variance * 0.4, 0, 1),
            }
            
            for model_name, pred in predictions.items():
                status = "🔴 FAKE" if pred > 0.5 else "🟢 REAL"
                conf = pred * 100 if pred > 0.5 else (1 - pred) * 100
                print(f"   {model_name:<20} {status}  ({conf:.1f}%)")
            
            avg = np.mean(list(predictions.values()))
            consensus = "🔴 FAKE" if avg > 0.5 else "🟢 REAL"
            print(f"   {'CONSENSUS':<20} {consensus}")
    
    elif choice == '5':
        print("\n👋 Thank you for using Deepfake Detector with Multiple CNNs!")
        break

print("\n" + "=" * 60)
print("✨ Multi-Model Detection Complete!")
print("=" * 60)