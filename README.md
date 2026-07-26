# Adversarial ML Lab

Ambiente prático e reproduzível para avaliar um ataque de evasão FGSM
white-box e o treinamento adversarial em uma CNN treinada no Fashion-MNIST.

## Escopo fixo

- Fashion-MNIST, imagens `1 × 28 × 28`
- CNN simples em PyTorch
- FGSM com `epsilon = 0.15`
- Treinamento padrão e treinamento adversarial com lotes 50/50
- Execução em CPU, seed 42
- Evidências em CSV, PNG e logs
- Demonstração em Streamlit

## Instalação no Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Execução completa

```powershell
python -m src.train_standard
python -m src.train_adversarial
python -m src.evaluate
streamlit run app/streamlit_app.py
```

O primeiro acesso baixa o Fashion-MNIST para `data/`. Os treinamentos usam
10 épocas em CPU e salvam checkpoints em `models/`. A avaliação produz:

- `results/metrics/evaluation.csv`
- `results/metrics/per_sample.csv`
- `results/charts/model_comparison.png`
- `results/images/adversarial_examples.png`
- logs em `results/logs/`

Para uma verificação rápida do pipeline, sem substituir o experimento oficial:

```powershell
python -m src.train_standard --epochs 1 --limit-train 1024
python -m src.train_adversarial --epochs 1 --limit-train 1024
python -m src.evaluate --limit-test 512
```

## Testes

```powershell
pytest
```

## Métricas

- acurácia limpa e adversarial;
- taxa de sucesso do ataque (somente exemplos originalmente corretos);
- confiança média da classe prevista;
- queda de acurácia e ganho de robustez;
- tempo de treinamento e inferência;
- risco residual após o controle.

Detalhes estão em [docs/guia_de_execucao.md](docs/guia_de_execucao.md) e
[docs/metodologia.md](docs/metodologia.md).
