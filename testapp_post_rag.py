import os
import streamlit as st
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf
import cv2
import time
from tensorflow.keras.models import load_model
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import LLMChain
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import re
import shap
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model

load_dotenv()

# Load and build the model globally
model = load_model('agis0001.keras')
dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
_ = model.predict(dummy_input)  # Initial build
print("Model input shape after initial build:", model.input_shape)

# Extract the last convolutional layer output for SHAP
resnet_layer = model.get_layer('resnet50')
shap_model = Model(inputs=model.input, outputs=resnet_layer.output)
print("SHAP model output shape:", shap_model.output_shape)

# Class labels
target_names = ['Corrosion', 'Crack', 'normal structure', 'Spalling Concrete']

# Initialize OpenAI client and embeddings
llm = ChatOpenAI(openai_api_key=os.getenv("OPENAI_API_KEY"), model_name="gpt-4o")
embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))

# Load the vector store
vectorstore = FAISS.load_local("vector_db", embeddings, allow_dangerous_deserialization=True)

# Define a custom prompt template for LangChain with a single input variable
prompt_template = """
{full_prompt}
"""
prompt = PromptTemplate(
    input_variables=["full_prompt"],
    template=prompt_template
)

# Initialize LangChain memory and chain in session state to persist across reruns
if 'memory' not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
if 'conversation' not in st.session_state:
    st.session_state.conversation = LLMChain(
        llm=llm,
        prompt=prompt,
        memory=st.session_state.memory,
        verbose=True  # Enable for debugging
    )
if 'raw_history' not in st.session_state:
    st.session_state.raw_history = []
if 'last_pathology' not in st.session_state:
    st.session_state.last_pathology = None
if 'shap_explainer' not in st.session_state:
    st.session_state.shap_explainer = None

# Streamlit page settings with custom theme
st.set_page_config(
    page_title="Aigis - Pathology Detection AI",
    page_icon="🏗️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling
st.markdown("""
    <style>
        .main { background-color: #000000; padding: 20px; }
        .title { color: #69fc73; font-family: Arial, sans-serif; text-align: center; }
        .caption { font-size: 20px; color: #de7a7a; }
        .highlight { font-weight: bold; }
        .results-box { background-color: #1317fb; border-radius: 10px; padding: 15px; box-shadow: 2px 2px 5px rgba(0, 0, 0, 0.1); margin-top: 20px; }
        .pathology-box { margin-top: 15px; border: 2px solid gold; padding: 10px; border-radius: 5px; }
        .explanation-box { background-color: #1a1aff; border-radius: 10px; padding: 10px; margin-top: 10px; }
        .heatmap-box { margin-top: 15px; border: 2px solid #00ff00; padding: 10px; border-radius: 5px; }
    </style>
""", unsafe_allow_html=True)

# Title and introduction for Aigis AI
st.markdown('<h1 class="title">🏗️ Aigis - AI for Pathology Detection</h1>', unsafe_allow_html=True)
st.write("**Aigis** is a cutting-edge AI solution dedicated to identifying and analyzing structural pathologies in civil engineering.")

# File uploader for image input
uploaded_file = st.sidebar.file_uploader("Upload an image of a structure", type=["jpg", "jpeg", "png"])

# Function to preprocess image for the model
def preprocess_image(image, target_size=(224, 224)):
    img_array = np.array(image)
    img_resized = cv2.resize(img_array, target_size) / 255.0
    img_array = np.expand_dims(img_resized, axis=0)  # Add batch dimension
    return img_array

# Function to annotate image with detected pathologies
def annotate_image(image, predictions, threshold=0.5):
    img = Image.open(image).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    y_offset = 10

    detected = {}
    for i, prob in enumerate(predictions):
        if prob > threshold:
            label = f"{target_names[i]} ({prob:.2f})"
            draw.rectangle([10, y_offset, 200, y_offset + 20], fill="red")
            draw.text((15, y_offset + 2), label, fill="white", font=font)
            y_offset += 30
            detected[target_names[i]] = prob

    return img, detected

# Function to calculate crack dimensions
def calculate_crack_dimensions(image):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        length = max(w, h) / 10  # Convert to mm
        width = min(w, h) / 10   # Convert to mm
        return length, width, largest_contour
    else:
        return 0, 0, None

# Eurocode-based diagnosis function (aligned with Eurocode 2)
def eurocode_diagnosis(crack_width):
    if crack_width < 0.2:
        return "Minor crack - No immediate action required."
    elif 0.2 <= crack_width <= 0.3:  # Aligned with Eurocode 2 for XC1
        return "Moderate crack - Monitor and consider repair based on exposure class."
    else:
        return "Severe crack - Immediate repair required."

# Function to generate pathology summary
def generate_pathology_summary(pathologies):
    if not pathologies:
        return "No pathologies detected."
    summary = "Detected Pathologies:\n"
    for pathology, data in pathologies.items():
        summary += f"- {pathology}: Confidence {data['confidence']:.2f}\n"
        if pathology == "Crack" and "dimensions" in data:
            summary += (
                f"  - Dimensions: Length {data['dimensions']['length']:.2f} mm, "
                f"Width {data['dimensions']['width']:.2f} mm\n"
                f"  - Diagnosis: {data['diagnosis']}\n"
            )
    return summary

# Function to initialize and get SHAP explanation
def get_shap_explanation(image_array):
    if st.session_state.shap_explainer is None:
        # Use normalized sample images to match model input
        sample_images = np.random.random((10, 224, 224, 3))  # [0, 1] range
        try:
            st.session_state.shap_explainer = shap.DeepExplainer((model.input, shap_model.output), sample_images)
            print("SHAP Explainer initialized successfully. Output shape:", shap_model.output_shape)
        except Exception as e:
            print(f"SHAP initialization failed: {type(e).__name__} - {str(e)}")
            return None, None
    try:
        shap_values = st.session_state.shap_explainer.shap_values(image_array)
        print("SHAP Values Shape:", np.array(shap_values).shape if shap_values is not None else "None")
        return shap_values, image_array[0]
    except Exception as e:
        print(f"SHAP computation failed: {type(e).__name__} - {str(e)}")
        return None, None

# Function to create SHAP heatmap with improved visualization and upsampling
def create_shap_heatmap(shap_values, image):
    if shap_values is None:
        return None
    fig, ax = plt.subplots(figsize=(10, 10))  # Larger figure for clarity
    if isinstance(shap_values, list) and len(shap_values) == len(target_names):
        # Upsample SHAP values from (7, 7, 2048) to (224, 224) for visualization
        upsampled_shap = []
        for class_vals in shap_values:
            # Average over the 2048 channels and upsample
            mean_shap = np.mean(class_vals, axis=2)  # Shape: (7, 7)
            upsampled = cv2.resize(mean_shap, (224, 224), interpolation=cv2.INTER_LINEAR)
            upsampled_shap.append(upsampled[np.newaxis, :, :])
        shap.image_plot(upsampled_shap, -image[np.newaxis, :, :, :], ax=ax, cmap='RdBu', show=False)
    else:
        ax.text(0.5, 0.5, "Invalid SHAP values format", ha='center', va='center')
        ax.axis('off')
    plt.tight_layout()
    return fig

# Sync memory with session state history at the start
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'raw_history' not in st.session_state:
    st.session_state.raw_history = []
if 'last_pathology' not in st.session_state:
    st.session_state.last_pathology = None

# Ensure memory is synced with chat_history
for msg in st.session_state.chat_history:
    if msg["role"] == "user" and msg["content"] not in [m.content for m in st.session_state.memory.load_memory_variables({})["chat_history"] if m.type == "human"]:
        st.session_state.memory.save_context({"input": msg["content"]}, {"output": ""})
    elif msg["role"] == "assistant" and msg["content"] not in [m.content for m in st.session_state.memory.load_memory_variables({})["chat_history"] if m.type == "ai"]:
        st.session_state.memory.save_context({"input": ""}, {"output": msg["content"]})

# Debug: Print initial memory state
print("Initial Memory State:", st.session_state.memory.load_memory_variables({})["chat_history"])
print("Initial Session State History:", st.session_state.chat_history)
print("Initial Raw History:", st.session_state.raw_history)
print("Last Pathology:", st.session_state.last_pathology)

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)

    st.markdown("**Processing the image...**")
    with st.spinner('Analyzing the image...'):
        time.sleep(2)

    # Preprocess the image and predict pathologies
    image_array = preprocess_image(image)
    predictions = model.predict(image_array)[0]

    # Annotate image with all detected pathologies
    annotated_image, pathologies_detected_raw = annotate_image(uploaded_file, predictions)

    # Prepare metadata for the chatbox
    pathologies_metadata = {}
    if pathologies_detected_raw:
        for pathology, prob in pathologies_detected_raw.items():
            pathology_data = {"confidence": prob}
            if pathology == "Crack":
                crack_length, crack_width, largest_contour = calculate_crack_dimensions(image)
                pathology_data["dimensions"] = {"length": crack_length, "width": crack_width}
                pathology_data["diagnosis"] = eurocode_diagnosis(crack_width)
            pathologies_metadata[pathology] = pathology_data

    # Update last_pathology with detected pathology only if no user-provided pathology exists
    if st.session_state.last_pathology is None or not re.search(r"\d+\.?\d* mm", st.session_state.last_pathology):
        st.session_state.last_pathology = generate_pathology_summary(pathologies_metadata)
    print("Updated Last Pathology:", st.session_state.last_pathology)

    # Display annotated image
    st.image(annotated_image, caption="Detected Pathologies", use_column_width=True)

    # Display pathology details and SHAP analysis
    if pathologies_metadata:
        st.markdown('<div class="results-box">', unsafe_allow_html=True)
        st.markdown("### Detected Pathologies:")
        for pathology, data in pathologies_metadata.items():
            st.markdown(f'<div class="pathology-box">', unsafe_allow_html=True)
            st.write(f"**{pathology}** (Confidence: {data['confidence']:.2f})")
            if "dimensions" in data:
                st.write(f"Dimensions: Length {data['dimensions']['length']:.2f} mm, "
                         f"Width {data['dimensions']['width']:.2f} mm")
                st.markdown(f"Diagnosis: **{data['diagnosis']}**")
            st.markdown('</div>', unsafe_allow_html=True)

        # SHAP explainability
        shap_values, base_image = get_shap_explanation(image_array)
        if shap_values is not None:
            # Create and display SHAP heatmap
            shap_heatmap = create_shap_heatmap(shap_values, base_image)
            if shap_heatmap:
                st.markdown('<div class="heatmap-box">', unsafe_allow_html=True)
                st.markdown("### SHAP Heatmap (Feature Importance):")
                st.pyplot(shap_heatmap)
                st.markdown('</div>', unsafe_allow_html=True)

                # Prepare data for RAG-based explanation
                top_pathology = max(pathologies_metadata.items(), key=lambda x: x[1]['confidence'])[0]
                shap_contribution = np.mean(np.abs(shap_values[0])) if isinstance(shap_values, list) else np.mean(np.abs(shap_values))
                explanation_prompt = f"""
You are Aigis, an AI expert in structural engineering and Eurocode standards. Provide a natural-language explanation of why the model predicted '{top_pathology}' with a confidence of {pathologies_metadata[top_pathology]['confidence']:.2f}. Use the following context and retrieved Eurocode text to inform your response. Highlight how SHAP analysis (with an average contribution of {shap_contribution:.4f}) indicates the key features influencing this prediction.

**Context**: You are a Eurocode expert assisting with pathology detection.

**Retrieved Eurocode Text**: {vectorstore.similarity_search(f"Explain {top_pathology} prediction", k=3)[0].page_content}

**Response**: Provide a clear, professional explanation linking the SHAP analysis to the prediction, aligned with Eurocode 2 (EN 1992-1-1) standards.
                """
                with st.spinner("Generating explanation..."):
                    explanation_response = st.session_state.conversation.invoke({"full_prompt": explanation_prompt})["text"]
                st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
                st.markdown("### Explanation of Prediction:")
                st.write(explanation_response)
                st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("SHAP analysis failed. Check console for details.")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="results-box">', unsafe_allow_html=True)
        st.write("No pathologies detected.")
        st.markdown('</div>', unsafe_allow_html=True)

    # Chatbox section with LangChain
    st.markdown("---")
    st.subheader("💬 Chat with Aigis (Eurocode Expert)")
    st.write("Ask about the detected pathologies or Eurocode standards.")

    # Clear chat history button
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.session_state.raw_history = []
        st.session_state.memory.clear()
        st.session_state.last_pathology = None
        if 'shap_explainer' in st.session_state:
            st.session_state.shap_explainer = None
        st.rerun()

    # Initialize context
    context = (
        "You are a Eurocode expert and an assistant for a building pathology detection AI named Aigis. "
        "Provide answers specific to Eurocode standards and related repair techniques."
    )
    pathology_summary = generate_pathology_summary(pathologies_metadata)

    # Limit chat history to prevent memory overload
    if len(st.session_state.chat_history) > 10:
        st.session_state.chat_history = st.session_state.chat_history[-10:]
        st.session_state.raw_history = st.session_state.raw_history[-10:]

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    user_question = st.text_input(
        "Your question:",
        placeholder="Type your question here...",
        label_visibility="collapsed")
    if user_question:
        # Add user message to chat history and raw history
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        st.session_state.raw_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # Update last_pathology if user provides a new crack width
        if "mm" in user_question.lower() and "crack" in user_question.lower():
            st.session_state.last_pathology = user_question
            print("Updated Last Pathology from User Question:", st.session_state.last_pathology)

        # Retrieve relevant documents from vector store
        retrieved_docs = vectorstore.similarity_search(user_question, k=3)  # Retrieve top 3 relevant chunks
        retrieved_text = "\n".join([doc.page_content for doc in retrieved_docs])

        # Get response from LangChain
        with st.spinner("Thinking..."):
            try:
                # Debug: Print memory state before processing
                print("Memory Before Processing:", st.session_state.memory.load_memory_variables({})["chat_history"])

                # Format chat history for the prompt, fallback to raw_history if memory is empty
                chat_history_str = ""
                memory_history = st.session_state.memory.load_memory_variables({})["chat_history"]
                if memory_history:
                    for msg in memory_history:
                        role = "User" if msg.type == "human" else "Aigis"
                        if msg.content:  # Only include non-empty messages
                            chat_history_str += f"{role}: {msg.content}\n"
                else:
                    # Fallback to raw_history
                    for msg in st.session_state.raw_history:
                        chat_history_str += f"{msg['role'].capitalize()}: {msg['content']}\n"

                # Extract most recent crack width from history
                recent_crack_width = None
                for msg in reversed(st.session_state.raw_history):
                    match = re.search(r"(\d+\.?\d*)\s*mm", msg["content"])
                    if match and "crack" in msg["content"].lower():
                        recent_crack_width = match.group(0)
                        break
                print("Recent Crack Width from History:", recent_crack_width)

                # Debug: Print chat history and session state
                print("Chat History from Memory:", chat_history_str)
                print("Session State History:", st.session_state.chat_history)
                print("Raw History:", st.session_state.raw_history)
                print("Current Last Pathology:", st.session_state.last_pathology)

                # Manually format the full prompt with retrieved Eurocode text
                full_prompt = f"""
You are Aigis, an AI expert in structural engineering and Eurocode standards. Your role is to provide accurate, concise, and detailed answers about structural pathologies (e.g., corrosion, cracks, spalling) and Eurocode-based repair techniques. Use the following context, retrieved Eurocode text, and pathology detection results to inform your responses. For questions referring to "that crack" or "this crack," prioritize the most recent crack width mentioned in the conversation history (e.g., "0.3 mm") by searching for numerical values followed by "mm" in user messages. If the question uses terms like "this" or "the pathology" and follows a provided pathology, use the last provided pathology ({st.session_state.last_pathology}). Only use the detected pathology ({pathology_summary}) when explicitly requested (e.g., "What about the detected crack?") or if no recent crack width is mentioned and the question clearly refers to the detected pathology (e.g., "Describe the detected crack"). If the conversation history is empty or no specific crack width or pathology is mentioned, and the question is ambiguous, ask for clarification. If the question is unrelated, politely redirect to relevant topics. For repair method questions, provide multiple detailed methods tailored to the crack width:
- For cracks ≤0.3 mm, include:
  - Preparation steps (e.g., cleaning with compressed air or water).
  - Materials (e.g., low-viscosity epoxy like Sikadur-52, polyurethane sealants like SikaSeal, polymer-modified mortar like Sika MonoTop).
  - Application techniques (e.g., injection ports, spatula application).
  - Curing details (e.g., 24–48 hours at 20°C for epoxy).
  - Monitoring protocols (e.g., crack gauges every 6–12 months, visual inspections after seismic activity or freeze-thaw cycles).
  - Considerations for the crack’s cause (e.g., shrinkage, thermal effects, loading, assessed via non-destructive testing like ultrasonic pulse velocity or core sampling) and exposure class (e.g., XC1 allows 0.3 mm, XD/XS require 0.2 mm per Eurocode 2 Annex J).
- For cracks >0.3 mm, include:
  - Preparation steps (e.g., cleaning, routing the crack).
  - Materials (e.g., high-strength epoxy like Sikadur-55 SLV, cementitious grout, polyurethane sealants like Sikaflex, protective coatings like SikaGard).
  - Application techniques (e.g., injection, routing and sealing, stitching with metal staples).
  - Curing details (e.g., 24–48 hours at 20°C for epoxy, 7 days for grout).
  - Monitoring protocols (e.g., crack gauges every 3–6 months, inspections after seismic or heavy loading events).
  - Considerations for the crack’s cause and exposure class (XD/XS require stricter measures due to chloride/moisture exposure):

**Context**: {context}

**Retrieved Eurocode Text**: {retrieved_text}

**Detected Pathologies**: {pathology_summary}

**Last Provided Pathology**: {st.session_state.last_pathology}

**Recent Crack Width from History**: {recent_crack_width}

**Conversation History**:
{chat_history_str}

**User Question**: {user_question}

**Response**: Provide a clear, professional, and detailed answer related to structural engineering or Eurocode standards. If the user refers to "that crack" or "this crack," use the most recent crack width from the history ({recent_crack_width}). If the user refers to "this" or "the pathology" or explicitly asks to describe the detected pathology, use the last provided pathology or detected pathology as appropriate. If the question is ambiguous and no prior crack width or pathology is mentioned, ask for clarification. Ensure answers align with Eurocode 2 (EN 1992-1-1) for crack-related queries, including specific repair techniques, preparation steps, material examples, curing details, monitoring protocols, and recommendations for assessing the crack’s cause and exposure conditions.
                """

                # Debug: Print full prompt
                print("Full Prompt:", full_prompt)

                # Call LLMChain with a single input key
                response = st.session_state.conversation.invoke({"full_prompt": full_prompt})["text"]
                # Save conversation to memory and raw history
                st.session_state.memory.save_context(
                    {"input": user_question},
                    {"output": response}
                )
                st.session_state.raw_history.append({"role": "assistant", "content": response})

                # Debug: Print memory state after saving
                print("Memory After Saving:", st.session_state.memory.load_memory_variables({})["chat_history"])

                # Add assistant response to chat history
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                with st.chat_message("assistant"):
                    st.markdown(f"**Aigis:** {response}")
            except Exception as e:
                st.error(f"Error communicating with Aigis AI: {str(e)}")

# Sidebar and footer branding for Aigis AI
st.sidebar.title("Aigis AI")
st.sidebar.markdown("""
Aigis AI
🌟 Transforming Structural Integrity with Smart Technology! 🌟

Unlock the power of advanced AI to revolutionize your approach to civil engineering. Aigis AI expertly detects cracks, corrosion, and spalling concrete.

✨ What We Offer:

- Comprehensive Analysis: In-depth evaluations of structural health, ensuring every detail is considered.
- Detailed Diagnoses: Receive precise insights into the nature and severity of detected issues.
- Preventive Strategies: Smart recommendations to mitigate future risks and enhance safety.
- Effective Solutions: Tailored action plans to repair and fortify structures, preserving their longevity.

Join the forefront of engineering innovation with Aigis AI—because the strength of your structures is our mission! 🛠️💡
""")

st.sidebar.markdown("---")
st.sidebar.markdown("🔧 Developed by GG.")