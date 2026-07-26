import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch

from src.config import (
    ADVERSARIAL_MODEL_PATH, CLASS_NAMES, EVALUATION_PATH, SETTINGS,
    STANDARD_MODEL_PATH,
)
from src.dataset import get_dataset
from src.evaluate import load_model
from src.fgsm import generate_adversarial

st.set_page_config(page_title="Adversarial ML Lab", layout="wide")


@st.cache_resource
def models():
    return load_model(STANDARD_MODEL_PATH)[0], load_model(ADVERSARIAL_MODEL_PATH)[0]


@st.cache_resource
def test_dataset():
    return get_dataset(train=False)


def predict(model, image):
    with torch.no_grad():
        probabilities = model(image.unsqueeze(0)).softmax(1)[0]
    confidence, prediction = probabilities.max(0)
    return prediction.item(), confidence.item()


def render_image(image, title, cmap="gray", vmin=0, vmax=1):
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(image.squeeze().numpy(), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)


st.title("Laboratório de Adversarial Machine Learning")
st.caption("Fashion-MNIST · CNN · FGSM white-box · ε=0,15 · CPU")

if not STANDARD_MODEL_PATH.exists() or not ADVERSARIAL_MODEL_PATH.exists():
    st.error(
        "Modelos não encontrados. Execute `python -m src.train_standard` e "
        "`python -m src.train_adversarial` antes de iniciar a demonstração."
    )
    st.stop()

standard_model, protected_model = models()
dataset = test_dataset()
index = st.sidebar.number_input(
    "Índice da imagem de teste", min_value=0, max_value=len(dataset) - 1,
    value=0, step=1,
)
image, label = dataset[index]
label_tensor = torch.tensor([label])
adversarial_standard = generate_adversarial(
    standard_model, image.unsqueeze(0), label_tensor, SETTINGS.epsilon
)[0]
perturbation = adversarial_standard - image

std_clean = predict(standard_model, image)
std_adv = predict(standard_model, adversarial_standard)
protected_clean = predict(protected_model, image)
# Ataque white-box próprio contra o modelo protegido.
adversarial_protected = generate_adversarial(
    protected_model, image.unsqueeze(0), label_tensor, SETTINGS.epsilon
)[0]
protected_adv = predict(protected_model, adversarial_protected)

st.write(f"Classe verdadeira: **{CLASS_NAMES[label]}**")
col1, col2, col3 = st.columns(3)
with col1:
    render_image(image, "Imagem original")
with col2:
    render_image(perturbation, "Perturbação FGSM", "seismic", -SETTINGS.epsilon, SETTINGS.epsilon)
with col3:
    render_image(adversarial_standard, "Imagem adversarial")

comparison = pd.DataFrame([
    {
        "Modelo": "Padrão", "Entrada": "Original",
        "Classe prevista": CLASS_NAMES[std_clean[0]], "Confiança": std_clean[1],
        "Correta": std_clean[0] == label,
    },
    {
        "Modelo": "Padrão", "Entrada": "FGSM",
        "Classe prevista": CLASS_NAMES[std_adv[0]], "Confiança": std_adv[1],
        "Correta": std_adv[0] == label,
    },
    {
        "Modelo": "Protegido", "Entrada": "Original",
        "Classe prevista": CLASS_NAMES[protected_clean[0]], "Confiança": protected_clean[1],
        "Correta": protected_clean[0] == label,
    },
    {
        "Modelo": "Protegido", "Entrada": "FGSM próprio",
        "Classe prevista": CLASS_NAMES[protected_adv[0]], "Confiança": protected_adv[1],
        "Correta": protected_adv[0] == label,
    },
])
st.subheader("Comparação da inferência")
st.dataframe(
    comparison.style.format({"Confiança": "{:.2%}"}), use_container_width=True,
    hide_index=True,
)

st.subheader("Métricas globais")
if EVALUATION_PATH.exists():
    metrics = pd.read_csv(EVALUATION_PATH)
    st.dataframe(metrics, use_container_width=True, hide_index=True)
else:
    st.info("Execute `python -m src.evaluate` para gerar as métricas globais.")

st.subheader("Risco residual")
st.warning(
    "O treinamento adversarial reduz o risco apenas no cenário avaliado. Ainda "
    "podem ocorrer erros em imagens legítimas ou sob FGSM. O experimento não "
    "cobre ataques adaptativos, outros valores de epsilon, ataques físicos, "
    "backdoors, envenenamento, extração do modelo ou entradas fora da distribuição."
)
