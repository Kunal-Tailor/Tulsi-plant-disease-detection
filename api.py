# http://localhost:8000/?
import os
import io
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from tensorflow.keras.models import load_model
from detector import TulsiDiseaseDetector

# Import chatbot (make sure chatbot.py is in the same directory)
try:
    from chatbot import chatbot_app, initialize_chatbot
    CHATBOT_AVAILABLE = True
except ImportError:
    CHATBOT_AVAILABLE = False
    print("Chatbot module not available")

APP_STATIC_DIR = os.path.join(os.path.dirname(__file__), "frontend")

MODEL_FILES = {
    "vgg16": "best_VGG16_Transfer_model.h5",
    "mobilenet": "best_MobileNet_Transfer_model.h5",
    "custom_cnn": "best_Custom_CNN_model.h5",
}

detectors = {}
config_path = ""

def _ensure_model_files_exist():
    global config_path
    config_path = os.path.join(os.path.dirname(__file__), "model_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError("model_config.json not found in project root")

    for model_key, model_file in MODEL_FILES.items():
        model_path = os.path.join(os.path.dirname(__file__), model_file)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"{model_file} not found for model '{model_key}'")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global detectors
    _ensure_model_files_exist()
    print("Loading models...")
    for model_key, model_file in MODEL_FILES.items():
        model_path = os.path.join(os.path.dirname(__file__), model_file)
        print(f" -> Loading '{model_key}' from {model_file}")
        detectors[model_key] = TulsiDiseaseDetector(model_path, config_path)
    print("All models loaded successfully!")
    
    # Initialize chatbot if available
    if CHATBOT_AVAILABLE:
        initialize_chatbot()
        print("Chatbot initialized successfully")
    
    yield
    
    # Shutdown
    print("Shutting down...")

app = FastAPI(title="Tulsi Disease Detection API", version="2.0.0", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include chatbot routes if available
if CHATBOT_AVAILABLE:
    app.mount("/chatbot", chatbot_app)
    print("Chatbot routes mounted at /chatbot")

@app.get("/models")
def get_models():
    return {"models": list(detectors.keys())}

@app.get("/health")
def health_check():
    chatbot_status = "available" if CHATBOT_AVAILABLE else "unavailable"
    return {
        "status": "ok", 
        "chatbot": chatbot_status,
        "models_loaded": len(detectors)
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = Form(...)):
    if model_name not in detectors:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")

    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        # Create a safe filename
        import uuid
        import os.path
        file_ext = os.path.splitext(file.filename)[1].lower()
        safe_filename = f"{uuid.uuid4()}{file_ext}"
        
        temp_dir = os.path.join(os.path.dirname(__file__), "_uploads")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, safe_filename)
        
        with open(temp_path, "wb") as f:
            f.write(contents)
        
        try:
            selected_detector = detectors[model_name]
            result = selected_detector.predict(temp_path)
            recommendation = selected_detector.get_treatment_recommendation(result)

            response = {
                "prediction": result,
                "recommendation": recommendation,
                "model_used": model_name,
            }
            return JSONResponse(content=response)
        finally:
            # Clean up temporary file
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception:
                pass  # Ignore cleanup errors
                
    except HTTPException:
        raise
    except Exception as e:
        print(f"Prediction error: {str(e)}")  # Log the error for debugging
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# Chat endpoint that proxies to chatbot if available
@app.post("/chat")
async def chat_proxy(message: dict):
    if not CHATBOT_AVAILABLE:
        raise HTTPException(
            status_code=501, 
            detail="Chatbot service not available. Please ensure GEMINI_API_KEY is set and chatbot dependencies are installed."
        )
    
    try:
        # Import the chatbot function
        from chatbot import initialize_chatbot, chatbot
        
        # Get the user message and context
        user_message = message.get("message", "")
        context = message.get("context", {})
        
        if not user_message:
            raise HTTPException(status_code=400, detail="Message is required")
        
        # Try to get response from chatbot
        try:
            # Ensure chatbot is initialized
            if chatbot is None:
                initialize_chatbot()
            
            # Get response from chatbot
            response = chatbot.get_response(user_message, context)
            context_used = bool(context and context.get('hasAnalysis'))
            
            return {
                "response": response,
                "context_used": context_used
            }
            
        except Exception as chatbot_error:
            # If chatbot fails, return fallback response
            return get_fallback_response(user_message)
        
    except HTTPException:
        raise
    except Exception as e:
        return get_fallback_response(message.get("message", ""))

def get_fallback_response(user_message: str) -> dict:
    """Provide fallback responses when chatbot is not available"""
    user_msg_lower = user_message.lower()
    
    if any(word in user_msg_lower for word in ['hello', 'hi', 'hey']):
        response = "Hello! I'm your Tulsi plant assistant. I can help you with plant care advice, disease information, and treatment recommendations. How can I assist you today?"
    elif any(word in user_msg_lower for word in ['project', 'about', 'what is']):
        response = "This is a Tulsi (Holy Basil) plant disease detection system powered by AI. It can analyze leaf images to identify diseases and provide treatment recommendations. The system uses multiple AI models including VGG16, MobileNet, and Custom CNN for accurate diagnosis."
    elif any(word in user_msg_lower for word in ['care', 'grow', 'water', 'soil']):
        response = "For Tulsi plant care: Use well-draining soil, water when topsoil is dry, provide 6-8 hours of sunlight, maintain temperature 20-30°C, and fertilize monthly during growing season. Avoid overwatering to prevent root rot."
    elif any(word in user_msg_lower for word in ['disease', 'sick', 'problem', 'yellow', 'spots']):
        response = "Common Tulsi diseases include fungal infections (powdery mildew, leaf spot), bacterial infections, and pest infestations. Upload a photo of your plant for AI diagnosis, or try organic treatments like neem oil for pests and proper drainage for root issues."
    else:
        response = "I'm here to help with Tulsi plant care! You can upload a photo for disease diagnosis, or ask about growing conditions, watering, soil requirements, or pest control. How can I assist you?"
    
    return {
        "response": response,
        "context_used": False
    }

# Mount frontend static files
if os.path.isdir(APP_STATIC_DIR):
    app.mount("/frontend", StaticFiles(directory=APP_STATIC_DIR), name="frontend")
    # Also serve index.html at root
    @app.get("/")
    async def read_index():
        return FileResponse(os.path.join(APP_STATIC_DIR, "index.html"))

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)