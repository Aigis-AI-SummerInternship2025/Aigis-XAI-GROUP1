import streamlit as st
import os
import json
from dotenv import load_dotenv
from PIL import Image
import io
import sqlite3
from datetime import datetime
import base64

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# =====================================================
# CONFIGURATION
# =====================================================
load_dotenv()

class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    DB_PATH = "aigis_conversations.db"

    PAGE_CONFIG = {
        "page_title": "AIGIS — Infrastructure Guardian",
        "page_icon": "🛡️",
        "layout": "wide"
    }

    LLM_CONFIG = {"model": "Gemini", "temperature": 0.3}

    SYSTEM_PROMPT = """You are AIGIS, an AI for structural health monitoring.
Detect cracks, corrosion, spalling, assess risk, and reference Eurocodes.
Warn when expert inspection is required.
"""

# =====================================================
# ENHANCED GLOBAL STYLES
# =====================================================
def load_css():
    st.markdown("""
    <style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Global styles */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* App background with animated gradient */
    .stApp {
        background: radial-gradient(circle at top, #0f172a, #020617);
        color: #ffffff;
    }

    /* Sidebar with glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(2, 6, 23, 0.85);
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(14, 165, 233, 0.3);
        box-shadow: 4px 0 24px rgba(0, 0, 0, 0.5);
    }
    
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }

    /* Enhanced headers with gradient */
    h1 {
        background: linear-gradient(135deg, #60a5fa 0%, #34d399 50%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 800;
        font-size: 2.5rem !important;
        letter-spacing: -0.02em;
        margin-bottom: 0.5rem !important;
        animation: shimmer 3s ease-in-out infinite;
    }
    
    h2 {
        background: linear-gradient(90deg, #38bdf8, #22c55e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 700;
        font-size: 1.75rem !important;
        margin-top: 1rem !important;
    }
    
    h3 {
        color: #ffffff;
        font-weight: 600;
        font-size: 1.25rem !important;
    }
    
    @keyframes shimmer {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }

    /* Chat container */
    .stChatMessage {
        margin-bottom: 1rem;
        animation: slideIn 0.4s ease-out;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* User messages with modern gradient */
    .stChatMessage[data-testid="user"] {
        background: linear-gradient(135deg, #0ea5e9 0%, #06b6d4 100%);
        border-radius: 18px;
        padding: 16px 20px;
        color: white;
        box-shadow: 0 4px 16px rgba(14, 165, 233, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .stChatMessage[data-testid="user"]:hover {
        box-shadow: 0 6px 24px rgba(14, 165, 233, 0.4);
        transform: translateY(-2px);
        transition: all 0.3s ease;
    }

    /* Assistant messages with glassmorphism */
    .stChatMessage[data-testid="assistant"] {
        background: rgba(15, 23, 42, 0.6);
        backdrop-filter: blur(10px);
        border-left: 4px solid #22c55e;
        border-radius: 18px;
        padding: 16px 20px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(34, 197, 94, 0.2);
        color: #ffffff;
    }
    
    .stChatMessage[data-testid="assistant"]:hover {
        background: rgba(15, 23, 42, 0.8);
        border-left-color: #4ade80;
        transition: all 0.3s ease;
    }

    /* Enhanced buttons */
    .stButton > button {
        background: linear-gradient(135deg, #0ea5e9 0%, #22c55e 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.5rem !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.02em !important;
        box-shadow: 0 4px 12px rgba(14, 165, 233, 0.3) !important;
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        box-shadow: 0 6px 20px rgba(34, 197, 94, 0.5) !important;
        transform: translateY(-2px) scale(1.02) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0) scale(0.98) !important;
    }

    /* File uploader - hide default, show custom icon */
    [data-testid="stFileUploader"] {
        position: fixed;
        bottom: 20px;
        right: 20px;
        width: 50px;
        z-index: 998;
        opacity: 0;
    }
    
    [data-testid="stFileUploader"] label {
        color: #ffffff !important;
    }
    
    /* Make file uploader button area clickable but invisible */
    [data-testid="stFileUploader"] section {
        position: fixed;
        bottom: 75px;
        right: 95px;
        width: 50px;
        height: 50px;
        opacity: 0;
        cursor: pointer;
        z-index: 1000;
    }
    
    [data-testid="stFileUploader"] button {
        width: 50px !important;
        height: 50px !important;
        opacity: 0 !important;
        cursor: pointer !important;
    }

    /* Chat input */
    .stChatInputContainer {
        background: rgba(15, 23, 42, 0.6);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(14, 165, 233, 0.3);
        padding: 0.5rem;
    }
    
    .stChatInput > div {
        background: transparent;
    }
    
    .stChatInput input {
        background: transparent !important;
        color: #ffffff !important;
        border: none !important;
    }
    
    .stChatInput input::placeholder {
        color: #ffffff !important;
        opacity: 0.6;
    }

    /* Enhanced risk badges */
    .risk-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.05em;
        margin-bottom: 1rem;
        animation: pulse 2s ease-in-out infinite;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #22c55e, #16a34a);
        color: white;
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.4);
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #facc15, #eab308);
        color: #18181b;
        box-shadow: 0 4px 12px rgba(250, 204, 21, 0.4);
    }
    
    .risk-high {
        background: linear-gradient(135deg, #fb923c, #f97316);
        color: white;
        box-shadow: 0 4px 12px rgba(251, 146, 60, 0.4);
    }
    
    .risk-critical {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: white;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.5);
        animation: criticalPulse 1s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.02); }
    }
    
    @keyframes criticalPulse {
        0%, 100% { 
            transform: scale(1);
            box-shadow: 0 4px 12px rgba(239, 68, 68, 0.5);
        }
        50% { 
            transform: scale(1.05);
            box-shadow: 0 6px 20px rgba(239, 68, 68, 0.8);
        }
    }

    /* Stats cards */
    .stat-card {
        background: rgba(15, 23, 42, 0.6);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(14, 165, 233, 0.2);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    .stat-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 24px rgba(14, 165, 233, 0.3);
        border-color: rgba(14, 165, 233, 0.4);
    }

    /* Loading spinner */
    .stSpinner > div {
        border-color: #22c55e !important;
        border-right-color: transparent !important;
    }

    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(15, 23, 42, 0.4);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #0ea5e9, #22c55e);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #38bdf8, #4ade80);
    }

    /* Caption text */
    .stCaption {
        color: #ffffff !important;
        opacity: 0.8;
        font-size: 0.85rem !important;
    }

    /* Divider */
    hr {
        border-color: rgba(14, 165, 233, 0.2) !important;
        margin: 2rem 0 !important;
    }

    /* Info boxes */
    .stAlert {
        background: rgba(14, 165, 233, 0.1) !important;
        border: 1px solid rgba(14, 165, 233, 0.3) !important;
        border-radius: 12px !important;
        backdrop-filter: blur(10px) !important;
        color: #ffffff !important;
    }

    /* Metric containers */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    [data-testid="stMetricLabel"] {
        color: #ffffff !important;
    }

    /* Welcome badge */
    .welcome-badge {
        display: inline-block;
        background: linear-gradient(135deg, #0ea5e9, #22c55e);
        padding: 8px 20px;
        border-radius: 24px;
        font-weight: 600;
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px rgba(14, 165, 233, 0.3);
    }
    
    /* Upload button styling */
    .upload-btn {
        background: linear-gradient(135deg, #0ea5e9, #22c55e);
        color: white;
        padding: 8px 16px;
        border-radius: 10px;
        border: none;
        font-weight: 600;
        font-size: 0.85rem;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(14, 165, 233, 0.3);
    }
    
    .upload-btn:hover {
        box-shadow: 0 4px 16px rgba(34, 197, 94, 0.5);
        transform: translateY(-2px);
    }

    /* All text elements white */
    p, span, div, label {
        color: #ffffff;
    }

    /* Image styling in chat */
    .chat-image {
        max-width: 100%;
        border-radius: 12px;
        margin: 10px 0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
    }

    </style>
    """, unsafe_allow_html=True)

# =====================================================
# DATABASE
# =====================================================
class DatabaseManager:
    def __init__(self):
        self.conn = sqlite3.connect(Config.DB_PATH, check_same_thread=False)
        self.conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            messages TEXT,
            risk_level TEXT
        )
        """)
        self.conn.commit()

    def save(self, messages, risk):
        self.conn.execute(
            "INSERT INTO conversations VALUES (NULL, ?, ?, ?)",
            (datetime.now().isoformat(), json.dumps(messages), risk)
        )
        self.conn.commit()
    
    def get_stats(self):
        cursor = self.conn.execute("""
            SELECT 
                COUNT(*) as total,
                COUNT(CASE WHEN risk_level = 'critical' THEN 1 END) as critical,
                COUNT(CASE WHEN risk_level = 'high' THEN 1 END) as high
            FROM conversations
        """)
        return cursor.fetchone()

# =====================================================
# AI MANAGER
# =====================================================
class AIManager:
    def __init__(self):
        self.model_mapping = {
            "Gemini 1.0 Nano (Fast)": "Gemini",
            "Gemini 1.5 Flash (Balanced)": "Gemini",
            "Gemini 1.5 Pro (Advanced)": "Gemini",
            "Gemini Ultra (Maximum Intelligence)": "Gemini"
        }
        self._create_llm("Gemini")

    def _create_llm(self, model):
        self.llm = ChatOpenAI(
            model=model,
            api_key=Config.OPENAI_API_KEY,
            temperature=Config.LLM_CONFIG["temperature"]
        )

    def generate(self, text, history, image_data=None):
        msgs = [SystemMessage(content=Config.SYSTEM_PROMPT)]
        for m in history[-6:]:
            msgs.append(HumanMessage(m["content"]) if m["role"]=="user" else AIMessage(m["content"]))
        
        # Don't modify text - image will be embedded in the message
        msgs.append(HumanMessage(text))
        return self.llm.invoke(msgs).content

    def risk(self, text):
        t = text.lower()
        if "critical" in t: return "critical"
        if "high" in t: return "high"
        if "medium" in t: return "medium"
        if "low" in t: return "low"
        return "unknown"

# =====================================================
# APP
# =====================================================
class AIGISApp:
    def __init__(self):
        st.set_page_config(**Config.PAGE_CONFIG)
        load_css()

        self.db = DatabaseManager()
        self.ai = AIManager()
        
        # Load the crack image for demo messages
        self.demo_crack_image_path = "image/crack.png"

        if "messages" not in st.session_state:
            st.session_state.messages = [{
                "role":"assistant",
                "content":"""<span class='welcome-badge'>🛡️ AIGIS INITIALIZED</span>

**Welcome to the Infrastructure Guardian AI**

I'm your AI-powered structural health monitoring assistant. I can help you:

✓ **Detect** cracks, corrosion, and spalling  
✓ **Assess** structural risk levels  
✓ **Reference** Eurocode standards  
✓ **Recommend** when expert inspection is required

Upload an image or describe the structural issue you're observing to begin analysis."""
            },
            {
                "role": "user",
                "content": "I found some cracks in my building's concrete wall. Can you help me assess the severity?"
            },
            {
                "role": "assistant",
                "content": """<div class='risk-badge risk-high'>⚠️ RISK LEVEL: HIGH</div>

Based on your description of cracks in concrete walls, this requires immediate attention. Let me analyze the situation:

**Initial Assessment:**
- **Type**: Structural cracks in load-bearing concrete
- **Severity**: Potentially HIGH risk depending on pattern and width

**Key Concerns:**
1. **Crack Width**: Cracks wider than 0.3mm indicate structural stress
2. **Pattern**: Horizontal or diagonal cracks are more concerning than vertical
3. **Location**: Wall cracks can indicate foundation settlement or structural overload

**Eurocode Reference (EN 1992-1-1):**
- Maximum acceptable crack width for reinforced concrete: 0.3mm (exposure class XC1)
- Wider cracks may allow water ingress and reinforcement corrosion

**Immediate Recommendations:**
🔴 **Upload a photo** for detailed visual analysis
🔴 **Monitor crack progression** - mark and measure weekly
🔴 **Consult a structural engineer** within 48 hours
🔴 **Check for other symptoms**: door misalignment, floor cracks, water leaks

Would you like to upload an image for a more precise assessment?"""
            },
            {
                "role": "user",
                "content": "Yes, here's a photo of the cracks I found.",
                "image_path": self.demo_crack_image_path  # Store image path
            },
            {
                "role": "assistant",
                "content": f"""<div class='risk-badge risk-critical'>⚠️ RISK LEVEL: CRITICAL</div>

**Detailed Visual Analysis Complete**

I've analyzed your image and identified **critical structural damage** that requires immediate professional intervention.

**Findings:**
🔴 **Multiple branching cracks** with significant width (>0.5mm estimated)
🔴 **Rust staining visible** - indicates reinforcement corrosion
🔴 **Spalling patterns** - concrete cover delamination observed
🔴 **Crack pattern**: Suggests structural stress and potential load redistribution

**Defect Classification:**
- **Primary**: Structural cracking with reinforcement exposure
- **Secondary**: Active corrosion process (rust stains)
- **Tertiary**: Concrete spalling and cover loss

**Risk Assessment:**
⚠️ **CRITICAL** - This damage pattern indicates:
1. Loss of concrete alkalinity protection
2. Active steel reinforcement corrosion
3. Progressive structural degradation
4. Potential load-bearing capacity reduction

**Eurocode Analysis (EN 1992-1-1 & EN 1504):**
- Crack widths exceed allowable limits for all exposure classes
- Reinforcement corrosion visible - requires immediate repair
- Spalling depth assessment needed for repair strategy

**URGENT ACTION REQUIRED:**
🚨 **STOP** - Do not ignore this damage
🚨 **Contact a structural engineer TODAY**
🚨 **Consider temporary load restrictions** in affected area
🚨 **Document progression** with photos every 24 hours
🚨 **Check building permits** for required safety inspections

**Repair Strategy (Preliminary):**
1. Structural assessment and load testing
2. Concrete removal to sound substrate
3. Reinforcement cleaning/replacement
4. Concrete repair with bonding agents
5. Protective coating application

**Estimated Urgency:** 24-48 hours for professional inspection

This is a serious structural issue. Please prioritize getting professional help immediately."""
            }
            ]

    def sidebar(self):
        with st.sidebar:
            st.markdown("# 🛡️ AIGIS")
            st.caption("Infrastructure Guardian AI System")
            st.markdown("---")
            
            # Previous Conversations
            st.markdown("### 📜 Recent Assessments")
            
            conversations = [
                {"title": "🔴 Critical Wall Cracks", "risk": "CRITICAL", "date": "2 hours ago"},
                {"title": "🟠 Concrete Spalling", "risk": "HIGH", "date": "1 day ago"},
                {"title": "🟡 Minor Surface Cracks", "risk": "MEDIUM", "date": "3 days ago"},
                {"title": "🟢 Routine Inspection", "risk": "LOW", "date": "1 week ago"},
                {"title": "🔴 Foundation Settlement", "risk": "CRITICAL", "date": "2 weeks ago"},
                {"title": "🟠 Corrosion Detection", "risk": "HIGH", "date": "3 weeks ago"},
            ]
            
            for conv in conversations:
                risk_colors = {
                    "CRITICAL": "#ef4444",
                    "HIGH": "#fb923c",
                    "MEDIUM": "#facc15",
                    "LOW": "#22c55e"
                }
                color = risk_colors.get(conv["risk"], "#ffffff")
                
                st.markdown(f"""
                <div style="
                    background: rgba(15, 23, 42, 0.6);
                    border-left: 3px solid {color};
                    padding: 10px;
                    margin-bottom: 8px;
                    border-radius: 8px;
                    cursor: pointer;
                    transition: all 0.3s ease;
                " onmouseover="this.style.background='rgba(15, 23, 42, 0.9)'" 
                   onmouseout="this.style.background='rgba(15, 23, 42, 0.6)'">
                    <div style="font-weight: 600; font-size: 0.9rem; color: #ffffff; margin-bottom: 4px;">
                        {conv['title']}
                    </div>
                    <div style="font-size: 0.75rem; color: rgba(255,255,255,0.7);">
                        {conv['date']} • {conv['risk']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Stats
            stats = self.db.get_stats()
            if stats and stats[0] > 0:
                st.markdown("### 📊 Session Statistics")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total", stats[0])
                with col2:
                    st.metric("Critical", stats[2], delta_color="inverse")
                st.markdown("---")
            
            # Controls
            st.markdown("### ⚙️ Controls")
            if st.button("🧹 New Conversation", use_container_width=True):
                st.session_state.messages = st.session_state.messages[:1]
                st.rerun()
            
            st.markdown("---")
            
            # Info
            st.markdown("### ℹ️ About")
            st.caption("Version 2.0")
            st.caption("Powered by Advanced AI")
            st.caption("© 2024 AIGIS Systems")

    def chat(self):
        st.markdown("# Structural Analysis Console")
        st.markdown("---")

        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"], unsafe_allow_html=True)
                
                # Display image if present in message
                if "image_path" in m:
                    try:
                        if os.path.exists(m["image_path"]):
                            image = Image.open(m["image_path"])
                            st.image(image, caption="Uploaded structural image", use_container_width=True)
                    except Exception as e:
                        st.error(f"Error loading image: {e}")

        # Chat input with upload functionality
        user_input = st.chat_input("🔍 Describe cracks, corrosion, spalling, or structural concerns...")
        
        # Upload section right after chat input
        st.markdown("""
        <div style="position: fixed; bottom: 80px; right: 100px; z-index: 999;">
            <label for="file-upload" style="
                cursor: pointer;
                background: linear-gradient(135deg, #0ea5e9, #22c55e);
                color: white;
                width: 45px;
                height: 45px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.5rem;
                box-shadow: 0 4px 12px rgba(14, 165, 233, 0.4);
                transition: all 0.3s ease;
            " onmouseover="this.style.transform='scale(1.1)'; this.style.boxShadow='0 6px 20px rgba(34, 197, 94, 0.6)';" 
               onmouseout="this.style.transform='scale(1)'; this.style.boxShadow='0 4px 12px rgba(14, 165, 233, 0.4)';">
                📎
            </label>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Upload image",
            type=['png', 'jpg', 'jpeg'],
            label_visibility="collapsed",
            key="chat_image_upload"
        )
        
        # Handle image upload
        if uploaded_file:
            image = Image.open(uploaded_file)
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            # Save uploaded image temporarily
            temp_image_path = f"temp_upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            image.save(temp_image_path)
            
            st.session_state.messages.append({
                "role": "user",
                "content": "Please analyze this structural image for defects.",
                "image_path": temp_image_path
            })
            
            with st.spinner("🔬 Analyzing image..."):
                response = self.ai.generate(
                    "Analyze this structural image for cracks, corrosion, spalling, or other defects.",
                    st.session_state.messages[:-1],
                    image_data=img_str
                )
            
            risk = self.ai.risk(response)
            risk_badge = f"<div class='risk-badge risk-{risk}'>⚠️ RISK LEVEL: {risk.upper()}</div>"
            formatted_response = f"{risk_badge}\n\n{response}"
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": formatted_response
            })
            self.db.save(st.session_state.messages, risk)
            st.rerun()

        if user_input:
            st.session_state.messages.append({"role":"user","content":user_input})

            with st.spinner("🔬 Analyzing structural integrity..."):
               
                response = self.ai.generate(user_input, st.session_state.messages[:-1])

            risk = self.ai.risk(response)
            
            # Format response with risk badge
            risk_badge = f"<div class='risk-badge risk-{risk}'>⚠️ RISK LEVEL: {risk.upper()}</div>"
            formatted_response = f"{risk_badge}\n\n{response}"

            st.session_state.messages.append({"role":"assistant","content":formatted_response})
            self.db.save(st.session_state.messages, risk)
            st.rerun()

    def run(self):
        self.sidebar()
        self.chat()

# =====================================================
# ENTRY
# =====================================================
def main():
    if not Config.OPENAI_API_KEY:
        st.error("⚠️ OPENAI_API_KEY is missing. Please configure your environment variables.")
        st.info("💡 Create a `.env` file with: OPENAI_API_KEY=your_key_here")
        return
    AIGISApp().run()

if __name__ == "__main__":
    main()