import gradio as gr
from transformers import pipeline

# On utilise un modèle polyglotte (français, anglais, etc.)
classifier = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")

def analyze_text(text):
    result = classifier(text)[0]
    label = result['label']
    score = round(result['score'] * 100, 2)
    return f"Note : {label} ({score}% de confiance)"

demo = gr.Interface(
    fn=analyze_text, 
    inputs=gr.Textbox(placeholder="Entrez votre texte ici...", label="Analyse de Sentiment"),
    outputs="text",
    title="Mon Analyseur de Sentiment Multilingue",
    description="Tapez une phrase pour savoir si elle est positive ou négative."
)

demo.launch()