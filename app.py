from fastapi import FastAPI, File, Form, UploadFile, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langdetect import detect
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain, LLMChain
import os
import tensorflow as tf
import importlib
import numpy as np
import cv2

# === FastAPI setup ===
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Chargement modèle avec wrapper sûr ===
try:
    # Essai 1: Keras v3 (plus permissif avec safe_mode=False)
    keras_spec = importlib.util.find_spec("keras")
    if keras_spec is not None:
        import keras
        loaded_model = keras.models.load_model(
            "models/agis0001.keras",
            compile=False,
            safe_mode=False
        )
    else:
        # Essai 2: fallback tf.keras
        loaded_model = tf.keras.models.load_model("models/agis0001.keras", compile=False)

    print("Nombre d'inputs du modèle :", len(loaded_model.inputs))

    class SafeModelWrapper:
        def __init__(self, model):
            self.model = model
            try:
                self.num_inputs = len(getattr(model, "inputs", []) or [])
            except Exception:
                self.num_inputs = 1

        def predict(self, x):
            # Garantit un appel compatible même si le modèle attend une liste d'inputs
            if self.num_inputs == 1:
                return self.model(x)
            # Si le modèle attend N inputs, duplique le tenseur d'entrée N fois
            inputs_list = [x for _ in range(self.num_inputs)]
            return self.model(inputs_list)

    model = SafeModelWrapper(loaded_model)
    print("✅ Modèle chargé avec SafeModelWrapper")

except Exception as e:
    print("⚠️ Erreur de chargement du modèle :", e)
    class FakeModel:
        def predict(self, x):
            return [[0.5, 0.5, 0.5, 0.5]]
    model = FakeModel()

target_names = ['Corrosion', 'Crack', 'Normal Structure', 'Spalling Concrete']

# === Prétraitement image ===
def preprocess_image(image_bytes, target_size=(224, 224)):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    img_resized = cv2.resize(img, target_size) / 255.0
    img_array = np.expand_dims(img_resized, axis=0)
    return img_array.astype("float32")

# === Prédiction pathologies ===
def predict_pathologies(image_bytes):
    processed_image = preprocess_image(image_bytes)
    print("Shape entrée du modèle :", processed_image.shape)
    predictions = model.predict(processed_image)[0]
    print("Predictions brutes :", predictions)  # Débogage

    # Trouver la meilleure classe
    best_index = int(np.argmax(predictions))
    best_label = target_names[best_index]
    best_score = float(predictions[best_index])

    return {"label": best_label, "confidence": best_score}


# === Chargement vectorstore et LLM ===
embedding_model = OllamaEmbeddings(model="mxbai-embed-large:latest")
vectorstore = FAISS.load_local(
    os.path.join("vectorstores", "aigis_eurocode_index"),
    embedding_model,
    allow_dangerous_deserialization=True
)
llm = OllamaLLM(model="gemma3:latest")

# === Pydantic model ===
class Query(BaseModel):
    question: str

# === Dans ask_gemma ===
def ask_gemma(question: str, detected_pathologies: dict = None) -> str:
    if detected_pathologies is None:
        detected_pathologies = {}

    question_clean = question.strip()
    question_lower = question_clean.lower()

    salutations_fr = ["salut", "bonjour"]
    salutations_en = ["hi", "hello"]

    if question_lower in salutations_fr:
        return "Bonjour ! Comment puis-je vous aider pour vos questions de génie civil ?"
    elif question_lower in salutations_en:
        return "Hello! How can I assist you with your civil engineering questions?"

    try:
        lang = detect(question_clean)
    except:
        lang = "fr"

    # Ajustement du prompt de classification pour inclure l'analyse d'images avec des modèles
    classification_prompt = PromptTemplate(
        input_variables=["question"],
        template="""Classifie cette question comme 'pertinente' si elle concerne le génie civil, les pathologies structurelles, fissures, corrosion, Eurocodes, béton, ou l'analyse d'images de structures (même avec mention de modèles comme ResNet50). Sinon, classifie comme 'non pertinente'. Réponds seulement par 'pertinente' ou 'non pertinente', sans explication.
        
        Question: {question}
        Classification:"""
    )
    classification_chain = LLMChain(llm=llm, prompt=classification_prompt)
    classification = classification_chain.run(question=question_clean).strip().lower()

    if classification != "pertinente":
        return (
            "Désolé, je ne peux pas répondre à cette question car elle n'est pas liée au génie civil ou à l'analyse d'images de structures. Je suis spécialisé dans les pathologies comme les fissures et la corrosion."
            if lang == "fr"
            else
            "Sorry, I cannot answer this question as it is not related to civil engineering or structural image analysis. I specialize in pathologies like cracks and corrosion."
        )

    # Priorité à l'analyse de l'image si présente
    if detected_pathologies:
        if "Corrosion" in detected_pathologies and detected_pathologies["Corrosion"] > 0.5:
            return (
                "The structure shows corrosion with a probability of {:.2f}. This may be due to exposure to moisture or salts. Solution: Remove rust, apply a protective coating, and monitor regularly."
                .format(detected_pathologies["Corrosion"])
            )
        elif "Crack" in detected_pathologies and detected_pathologies["Crack"] > 0.5:
            return (
                "The structure shows a crack with a probability of {:.2f}. This suggests potential degradation due to excessive stress or manufacturing defects. Solution: Inspect the depth and width, then apply sealing or resin injection repair if needed."
                .format(detected_pathologies["Crack"])
            )
        elif "Spalling Concrete" in detected_pathologies and detected_pathologies["Spalling Concrete"] > 0.5:
            return (
                "The structure shows spalling concrete with a probability of {:.2f}. This may result from rebar corrosion or freezing. Solution: Remove damaged areas and pour fresh concrete."
                .format(detected_pathologies["Spalling Concrete"])
            )
        elif "Normal Structure" in detected_pathologies and detected_pathologies["Normal Structure"] > 0.5:
            return (
                "The structure is normal (Normal Structure) with a probability of {:.2f}. No major pathology is detected. Solution: Maintain regular inspections to prevent potential issues."
                .format(detected_pathologies["Normal Structure"])
            )
        else:
            return (
                "No major pathology was confidently detected by the model."
            )

    instruction = (
        "Tu es un assistant expert en génie civil. "
        "Réponds toujours en français. "
        "Ne parle que des pathologies structurelles, fissures, corrosion, Eurocodes, réparation du béton."
        if lang == "fr"
        else
        "You are a civil engineering assistant. "
        "Always respond in English. "
        "Only answer questions related to structural pathologies, cracks, corrosion, Eurocodes, or concrete repair."
    )

    pathology_summary = ""
    if detected_pathologies:
        pathology_summary = "Pathologies détectées dans l'image :\n" + "\n".join(
            [f"- {path}: Confiance {conf:.2f}" for path, conf in detected_pathologies.items()]
        ) + "\n"

    prompt_template = PromptTemplate(
        input_variables=["question", "context"],
        template=f"""{instruction}

Context:
{{context}}
{pathology_summary}
Question: {{question}}
Answer:"""
    )

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        combine_docs_chain_kwargs={"prompt": prompt_template}
    )

    try:
        response = qa_chain.run({
            "question": question_clean,
            "chat_history": []
        })
        return response.strip()
    except Exception as e:
        return f"❌ Erreur lors de la génération de la réponse : {e}"

# === Endpoints ===
@app.get("/")
async def read_root():
    return JSONResponse(
        content={"message": "Welcome to the Civil Engineering Assistant API! Use POST /ask with a question to get started."},
        media_type="application/json; charset=utf-8"
    )

# === Endpoint /ask modifié ===
@app.post("/ask")
async def ask_endpoint(
    request: Request,
    question: str = Form(None),
    image: UploadFile = File(None)
):
    # Récupérer la question si envoyée en JSON
    if question is None:
        try:
            payload = await request.json()
            question = (payload.get("question") if isinstance(payload, dict) else None)
        except Exception:
            question = None

    # Dictionnaire d'explications et recommandations pour chaque pathologie
    pathology_info = {
        "Corrosion": {
            "explanation": "La corrosion affecte les armatures du béton, souvent à cause de l’humidité ou des sels.",
            "recommendations": [
                "Inspecter la zone affectée",
                "Retirer le béton endommagé et nettoyer les armatures",
                "Appliquer un traitement anticorrosion et reconstituer le béton"
            ]
        },
        "Crack": {
            "explanation": "Les fissures peuvent provenir de retraits, surcharges ou défauts de conception.",
            "recommendations": [
                "Évaluer la profondeur et la propagation des fissures",
                "Sceller les fissures superficielles avec des résines",
                "Pour des fissures structurelles, envisager un renforcement"
            ]
        },
        "Normal Structure": {
            "explanation": "Aucun signe de pathologie détecté. La structure est considérée comme normale.",
            "recommendations": [
                "Continuer l’entretien régulier",
                "Effectuer des inspections périodiques"
            ]
        },
        "Spalling Concrete": {
            "explanation": "Le délaminage ou éclatement du béton peut être causé par la corrosion des armatures ou des cycles gel/dégel.",
            "recommendations": [
                "Retirer les zones éclatées",
                "Traiter les armatures exposées",
                "Réparer avec un mortier adapté"
            ]
        }
    }

    # Cas 1 : image envoyée → classification Keras uniquement
    if image:
        image_content = await image.read()
        processed_image = preprocess_image(image_content)
        print("Shape entrée du modèle :", processed_image.shape)

        predictions = model.predict(processed_image)[0]
        print("Predictions brutes :", predictions)

        # Choisir la meilleure classe avec argmax
        best_index = int(np.argmax(predictions))
        best_label = target_names[best_index]
        best_score = float(predictions[best_index])

        print(f"Detected pathology: {best_label} ({best_score:.2f})")

        info = pathology_info.get(best_label, {"explanation": "Non défini", "recommendations": []})

        # Construire une réponse développée
        answer_text = (
            f"Pathologie détectée : {best_label} (confiance {best_score:.2f})\n"
            f"Explication : {info['explanation']}\n"
            f"Recommandations :\n- " + "\n- ".join(info["recommendations"])
        )

        return JSONResponse(
            content={
                "answer": answer_text,
                "label": best_label,
                "confidence": round(best_score, 2)
            },
            media_type="application/json; charset=utf-8"
        )

    # Cas 2 : question texte → chatbot normal (Gemma3 + RAG)
    if not question:
        return JSONResponse(
            status_code=422,
            content={"detail": "Le champ 'question' ou 'image' est requis."}
        )

    print(f"Received question: {question}")
    answer = ask_gemma(question)

    return JSONResponse(
        content={"answer": answer},
        media_type="application/json; charset=utf-8"
    )




@app.post("/ask-json")
async def ask_json_endpoint(query: Query):
    answer = ask_gemma(query.question)
    return JSONResponse(
        content={"answer": answer, "detected_pathologies": {}},
        media_type="application/json; charset=utf-8"
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)