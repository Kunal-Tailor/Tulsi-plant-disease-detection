# chatbot.py
import os
import json
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ChatRequest(BaseModel):
    message: str
    context: Optional[Dict] = None

class ChatResponse(BaseModel):
    response: str
    context_used: bool

class TulsiChatbot:
    def __init__(self, api_key: str = None):
        self.conversation_history = []
        self.knowledge_base = self._create_knowledge_base()
        
    def _create_knowledge_base(self) -> Dict[str, str]:
        """Create a comprehensive knowledge base for Tulsi plant care"""
        return {
            "greeting": "Hello! I'm your Tulsi plant assistant. I can help you with plant care advice, disease information, and treatment recommendations. How can I assist you today?",
            
            "project_info": "This is a Tulsi (Holy Basil) plant disease detection system powered by AI. It can analyze leaf images to identify diseases and provide treatment recommendations. The system uses multiple AI models including VGG16, MobileNet, and Custom CNN for accurate diagnosis.",
            
            "basic_care": """For optimal Tulsi plant care:
• **Soil**: Well-draining, fertile soil with pH 6.0-7.5
• **Watering**: Water when topsoil is dry, avoid overwatering
• **Sunlight**: 6-8 hours of direct sunlight daily
• **Temperature**: 20-30°C (68-86°F)
• **Fertilizer**: Monthly during growing season with organic fertilizer
• **Pruning**: Regular pruning to encourage bushier growth""",
            
            "watering": """Watering Guidelines for Tulsi:
• Check soil moisture by inserting finger 1 inch deep
• Water thoroughly until water drains from bottom
• Allow soil to dry slightly between waterings
• Reduce watering in winter months
• Avoid wetting leaves to prevent fungal diseases""",
            
            "soil": """Soil Requirements for Tulsi:
• Use well-draining potting mix
• Add compost or organic matter
• Ensure good drainage with perlite/vermiculite
• pH level between 6.0-7.5
• Repot annually in spring if root-bound""",
            
            "sunlight": """Sunlight Requirements:
• 6-8 hours of direct sunlight daily
• Can tolerate partial shade but may grow leggy
• Indoor plants: Place near south-facing window
• Outdoor plants: Morning sun with afternoon shade in hot climates
• Rotate pot regularly for even growth""",
            
            "common_diseases": """Common Tulsi Diseases:
• **Fungal Issues**: Powdery mildew, leaf spot, root rot
• **Bacterial**: Bacterial leaf spot, wilt
• **Pests**: Aphids, whiteflies, spider mites, mealybugs
• **Environmental**: Overwatering, underwatering, nutrient deficiency
• **Treatment**: Neem oil, proper drainage, organic fungicides""",
            
            "pest_control": """Organic Pest Control:
• **Aphids**: Spray with soapy water or neem oil
• **Whiteflies**: Yellow sticky traps, neem oil
• **Spider Mites**: Increase humidity, neem oil spray
• **Mealybugs**: Rubbing alcohol on cotton swab
• **Prevention**: Regular inspection, good air circulation""",
            
            "fertilizer": """Fertilization Guide:
• Use organic fertilizers like compost tea
• Apply monthly during growing season (spring-summer)
• Reduce frequency in fall and winter
• Avoid over-fertilizing which can burn roots
• Consider fish emulsion or seaweed extract""",
            
            "harvesting": """Harvesting Tulsi:
• Harvest leaves regularly to encourage growth
• Best time: Morning after dew has dried
• Pinch off individual leaves or small branches
• Leave at least 2-3 sets of leaves on stems
• Can harvest throughout growing season""",
            
            "propagation": """Propagating Tulsi:
• **From Seeds**: Sow in spring, germination in 7-14 days
• **From Cuttings**: Take 4-6 inch cuttings, root in water or soil
• **Division**: Divide mature plants in spring
• **Layering**: Bend stem to soil, cover with soil until roots form""",
            
            "medicinal": """Medicinal Properties of Tulsi:
• Traditional Ayurvedic herb with adaptogenic properties
• Contains antioxidants and anti-inflammatory compounds
• May help with stress, immunity, and respiratory health
• Can be consumed as tea, fresh leaves, or supplements
• Consult healthcare provider for medical advice""",
            
            "troubleshooting": """Common Problems & Solutions:
• **Yellow Leaves**: Overwatering, nutrient deficiency, or too much sun
• **Drooping**: Underwatering or root rot
• **Brown Spots**: Fungal infection or sunburn
• **Slow Growth**: Insufficient light or nutrients
• **Wilting**: Check soil moisture and drainage"""
        }
    
    def get_response(self, user_message: str, context: Optional[Dict] = None) -> str:
        """Get intelligent response based on user input"""
        user_msg_lower = user_message.lower().strip()
        
        # Add to conversation history
        self.conversation_history.append({"user": user_message, "bot": ""})
        
        # Context-aware responses
        if context and context.get('hasAnalysis'):
            diagnosis = context.get('diagnosis', '')
            recommendation = context.get('recommendation', '')
            
            if 'healthy' in diagnosis.lower():
                response = f"Great news! Your Tulsi plant appears to be healthy based on the analysis. Continue with regular care including proper watering, adequate sunlight, and monthly fertilization during growing season."
            else:
                response = f"Based on the analysis showing '{diagnosis}', I recommend following the treatment plan provided. For additional care tips, ensure proper drainage, adequate sunlight, and consider organic treatments like neem oil for pest-related issues."
        else:
            # Pattern matching for responses
            response = self._match_pattern(user_msg_lower)
        
        # Update conversation history
        if self.conversation_history:
            self.conversation_history[-1]["bot"] = response
        
        return response
    
    def _match_pattern(self, user_msg_lower: str) -> str:
        """Match user input to appropriate response patterns"""
        
        # Greeting patterns
        if any(word in user_msg_lower for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening']):
            return self.knowledge_base["greeting"]
        
        # Project information
        if any(word in user_msg_lower for word in ['project', 'about', 'what is', 'what does', 'system', 'ai', 'detection']):
            return self.knowledge_base["project_info"]
        
        # Care questions
        if any(word in user_msg_lower for word in ['care', 'grow', 'planting', 'maintain', 'look after']):
            return self.knowledge_base["basic_care"]
        
        # Watering
        if any(word in user_msg_lower for word in ['water', 'watering', 'moisture', 'dry', 'wet']):
            return self.knowledge_base["watering"]
        
        # Soil
        if any(word in user_msg_lower for word in ['soil', 'potting', 'drainage', 'ph', 'compost']):
            return self.knowledge_base["soil"]
        
        # Sunlight
        if any(word in user_msg_lower for word in ['sun', 'light', 'sunlight', 'shade', 'window', 'outdoor', 'indoor']):
            return self.knowledge_base["sunlight"]
        
        # Diseases and problems
        if any(word in user_msg_lower for word in ['disease', 'sick', 'problem', 'yellow', 'brown', 'spots', 'mold', 'fungus']):
            return self.knowledge_base["common_diseases"]
        
        # Pests
        if any(word in user_msg_lower for word in ['pest', 'bug', 'aphid', 'mite', 'fly', 'insect']):
            return self.knowledge_base["pest_control"]
        
        # Fertilizer
        if any(word in user_msg_lower for word in ['fertilizer', 'fertilize', 'nutrient', 'feed', 'compost']):
            return self.knowledge_base["fertilizer"]
        
        # Harvesting
        if any(word in user_msg_lower for word in ['harvest', 'pick', 'cut', 'prune', 'trim']):
            return self.knowledge_base["harvesting"]
        
        # Propagation
        if any(word in user_msg_lower for word in ['propagate', 'grow from', 'seed', 'cutting', 'divide']):
            return self.knowledge_base["propagation"]
        
        # Medicinal
        if any(word in user_msg_lower for word in ['medicine', 'medicinal', 'health', 'tea', 'benefit']):
            return self.knowledge_base["medicinal"]
        
        # Troubleshooting
        if any(word in user_msg_lower for word in ['help', 'trouble', 'issue', 'problem', 'fix', 'solution']):
            return self.knowledge_base["troubleshooting"]
        
        # Default response
        return """I'm here to help with your Tulsi plant care! You can ask me about:
• Basic plant care (watering, soil, sunlight)
• Disease identification and treatment
• Pest control methods
• Fertilization and feeding
• Harvesting and propagation
• Medicinal properties

You can also upload a photo for AI-powered disease diagnosis. What would you like to know?"""

    def clear_memory(self):
        """Clear conversation memory"""
        self.conversation_history = []

# FastAPI app for chatbot
chatbot_app = FastAPI(title="Tulsi AI Chatbot", version="1.0.0")

# Global chatbot instance
chatbot = None

def initialize_chatbot(api_key: str = None):
    """Initialize the chatbot"""
    global chatbot
    chatbot = TulsiChatbot(api_key)
    logger.info("Tulsi AI Chatbot initialized successfully")

@chatbot_app.on_event("startup")
async def startup_event():
    """Initialize chatbot on startup"""
    initialize_chatbot()
    logger.info("Tulsi AI Chatbot ready to assist with plant care questions!")

@chatbot_app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint for Tulsi AI assistant"""
    if chatbot is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    try:
        response = chatbot.get_response(request.message, request.context)
        context_used = bool(request.context and request.context.get('hasAnalysis'))
        
        return ChatResponse(
            response=response,
            context_used=context_used
        )
        
    except Exception as e:
        logger.error(f"Chat endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@chatbot_app.post("/chat/clear")
async def clear_chat_history():
    """Clear chat history"""
    if chatbot is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    chatbot.clear_memory()
    return {"status": "Chat history cleared"}

@chatbot_app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if chatbot is not None else "initializing",
        "service": "tulsi-ai-chatbot"
    }

# Example usage
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(chatbot_app, host="0.0.0.0", port=8001)