#!/usr/bin/env python3
"""
Simple test script to verify the Tulsi Disease Detection API is working correctly.
"""

import requests
import os
import sys
from pathlib import Path

def test_server_health():
    """Test if the server is running and healthy."""
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            print("✅ Server is running!")
            print(f"   Status: {health_data.get('status')}")
            print(f"   Models loaded: {health_data.get('models_loaded')}")
            print(f"   Chatbot: {health_data.get('chatbot')}")
            return True
        else:
            print(f"❌ Server returned status code: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to server. Is it running on http://localhost:8000?")
        return False
    except Exception as e:
        print(f"❌ Error testing server: {e}")
        return False

def test_models_endpoint():
    """Test the models endpoint."""
    try:
        response = requests.get("http://localhost:8000/models", timeout=5)
        if response.status_code == 200:
            models = response.json()
            print(f"✅ Models endpoint working. Available models: {models.get('models')}")
            return True
        else:
            print(f"❌ Models endpoint returned status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error testing models endpoint: {e}")
        return False

def test_prediction_with_sample_image():
    """Test prediction with a sample image from the dataset."""
    # Look for a sample image in the dataset
    sample_images = []
    for root, dirs, files in os.walk("dataset"):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                sample_images.append(os.path.join(root, file))
                if len(sample_images) >= 3:  # Test with a few images
                    break
        if len(sample_images) >= 3:
            break
    
    if not sample_images:
        print("❌ No sample images found in dataset directory")
        return False
    
    print(f"✅ Found {len(sample_images)} sample images")
    
    for i, image_path in enumerate(sample_images[:3]):
        try:
            print(f"\n🧪 Testing prediction with: {os.path.basename(image_path)}")
            
            with open(image_path, 'rb') as f:
                files = {'file': f}
                data = {'model_name': 'vgg16'}
                
                response = requests.post(
                    "http://localhost:8000/predict",
                    files=files,
                    data=data,
                    timeout=30
                )
            
            if response.status_code == 200:
                result = response.json()
                prediction = result.get('prediction', {})
                disease = prediction.get('predicted_disease', 'Unknown')
                confidence = prediction.get('confidence', 0)
                
                print(f"   ✅ Prediction successful!")
                print(f"   Disease: {disease}")
                print(f"   Confidence: {confidence:.2f}")
                print(f"   Model used: {result.get('model_used')}")
                
            else:
                print(f"   ❌ Prediction failed with status: {response.status_code}")
                try:
                    error = response.json()
                    print(f"   Error: {error.get('detail', 'Unknown error')}")
                except:
                    print(f"   Error: {response.text}")
                    
        except Exception as e:
            print(f"   ❌ Error testing prediction: {e}")
    
    return True

def main():
    """Run all tests."""
    print("🔍 Testing Tulsi Disease Detection API...")
    print("=" * 50)
    
    # Test 1: Server health
    print("\n1. Testing server health...")
    if not test_server_health():
        print("\n❌ Server health check failed. Please ensure the server is running.")
        sys.exit(1)
    
    # Test 2: Models endpoint
    print("\n2. Testing models endpoint...")
    if not test_models_endpoint():
        print("\n❌ Models endpoint test failed.")
        sys.exit(1)
    
    # Test 3: Prediction with sample image
    print("\n3. Testing prediction with sample images...")
    test_prediction_with_sample_image()
    
    print("\n" + "=" * 50)
    print("✅ All tests completed!")

if __name__ == "__main__":
    main()
