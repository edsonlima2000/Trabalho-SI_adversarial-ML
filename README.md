# Adversarial ML Lab

Ambiente prático e reproduzível para avaliar um ataque de evasão FGSM
white-box e o treinamento adversarial em uma CNN treinada no Fashion-MNIST.

## Objetivo

O laboratório compara:

- um modelo padrão, treinado somente com imagens legítimas;
- um modelo protegido, treinado com 50% de imagens legítimas e 50% de
  imagens adversariais geradas por FGSM.

O experimento mede o impacto do ataque sobre a integridade das classificações,
o ganho de robustez obtido pelo controle e o risco residual.

## Escopo fixo

- Fashion-MNIST, com imagens `1 × 28 × 28`;
- CNN simples em PyTorch;
- FGSM com `epsilon = 0,15`;
- treinamento padrão e treinamento adversarial;
- 10 épocas, batch size 128 e seed 42;
- execução em CPU;
- evidências em CSV, PNG e logs;
- demonstração em Streamlit.

## Requisitos

- Windows;
- Python 3.12;
- PowerShell;
- conexão com a internet no primeiro download do Fashion-MNIST.

## Instalação no Windows

Na pasta raiz do projeto, crie o ambiente virtual e instale as dependências:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Os comandos deste guia usam diretamente o Python da `.venv`. Isso evita que o
Windows selecione por engano outro Python sem PyTorch instalado.

Para confirmar a instalação:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"
```

## Execução oficial

Execute os comandos nesta ordem:

```powershell
.\.venv\Scripts\python.exe -m src.train_standard
.\.venv\Scripts\python.exe -m src.train_adversarial
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Não há perguntas ou menus durante os treinamentos. Depois de iniciar cada
comando, basta aguardar sua conclusão.

### 1. Treinamento padrão

```powershell
.\.venv\Scripts\python.exe -m src.train_standard
```

O comando:

1. baixa o Fashion-MNIST, caso ainda não esteja em `data/`;
2. carrega as 60.000 imagens de treinamento;
3. cria a CNN;
4. treina automaticamente por 10 épocas;
5. salva o modelo em `models/cnn_standard.pth`;
6. registra o progresso em `results/logs/train_standard.log`.

Uma época representa uma passagem por todo o conjunto de treinamento.
Dez épocas correspondem a dez passagens pelas 60.000 imagens.

### 2. Treinamento adversarial

```powershell
.\.venv\Scripts\python.exe -m src.train_adversarial
```

O comando cria e treina o modelo protegido. Em cada lote:

- aproximadamente 50% das imagens permanecem originais;
- o FGSM modifica temporariamente as outras 50%;
- imagens originais e adversariais são usadas juntas para atualizar a CNN.

As imagens adversariais do treinamento existem apenas na memória e não são
salvas individualmente. O modelo final é salvo em
`models/cnn_adversarial.pth`.

### 3. Avaliação

```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```

Esse comando não treina nem modifica os modelos. Ele:

1. carrega os modelos padrão e protegido;
2. classifica as 10.000 imagens legítimas do conjunto de teste;
3. calcula um ataque FGSM white-box próprio contra cada modelo;
4. classifica novamente as imagens perturbadas;
5. calcula e exporta as métricas e evidências.

Arquivos produzidos:

- `results/metrics/evaluation.csv`;
- `results/metrics/per_sample.csv`;
- `results/charts/model_comparison.png`;
- `results/images/adversarial_examples.png`;
- `results/logs/evaluation.log`.

As 10.000 imagens adversariais são processadas na memória. Apenas cinco
exemplos do ataque contra o modelo padrão são reunidos em
`adversarial_examples.png`.

### 4. Interface Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

A aplicação não treina os modelos. Ela carrega os checkpoints existentes e
permite:

- selecionar uma imagem de teste;
- visualizar a imagem original, a perturbação e a imagem adversarial;
- comparar previsões e confiança dos dois modelos;
- consultar as métricas globais;
- consultar o risco residual.

Se os checkpoints não existirem, a interface solicitará a execução dos dois
treinamentos.

## O que é FGSM?

FGSM significa *Fast Gradient Sign Method*. Não é uma biblioteca: é um método
matemático de ataque implementado diretamente em PyTorch neste projeto.

De forma simplificada:

```text
imagem adversarial = imagem original + epsilon × sinal do gradiente
```

O gradiente indica como alterar os pixels para aumentar o erro da CNN.
O `epsilon = 0,15` limita a intensidade da perturbação, e os pixels permanecem
no intervalo de 0 a 1.

## Execução rápida para diagnóstico

Para verificar rapidamente se o pipeline funciona:

```powershell
.\.venv\Scripts\python.exe -m src.train_standard --epochs 1 --limit-train 1024
.\.venv\Scripts\python.exe -m src.train_adversarial --epochs 1 --limit-train 1024
.\.venv\Scripts\python.exe -m src.evaluate --limit-test 512
```

> **Atenção:** esses comandos sobrescrevem os modelos e resultados existentes.
> Não os execute depois do treinamento oficial, a menos que queira substituir
> os artefatos de 10 épocas por artefatos rápidos de diagnóstico.

Qualquer novo treinamento substitui o checkpoint anterior correspondente.
Qualquer nova avaliação substitui os CSV e PNG da avaliação anterior.

## Testes automatizados

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Os testes unitários verificam:

- formato de entrada e saída e convoluções da CNN;
- limite do epsilon, intervalo dos pixels e formato do FGSM;
- cálculo de acurácia, queda de acurácia e sucesso do ataque.

Os testes não realizam o treinamento completo nem abrem o Streamlit.

## Resultados oficiais obtidos

Os modelos foram treinados por 10 épocas e avaliados nas 10.000 imagens de
teste com FGSM e `epsilon = 0,15`.

| Métrica | Modelo padrão | Modelo protegido |
|---|---:|---:|
| Acurácia limpa | 91,19% | 87,63% |
| Acurácia sob FGSM | 5,00% | 86,89% |
| Taxa de sucesso do ataque | 94,52% | 6,72% |
| Queda de acurácia | 86,19 p.p. | 0,74 p.p. |
| Tempo de treinamento | 606,82 s | 767,40 s |

O ganho de robustez foi de 81,89 pontos percentuais. O controle reduziu
fortemente o ataque avaliado, mas teve como custos uma redução de 3,56 pontos
percentuais na acurácia limpa e aproximadamente 26,5% de tempo adicional de
treinamento.

O treinamento adversarial não elimina o risco: o resultado está limitado a
FGSM, `epsilon = 0,15`, Fashion-MNIST, esta CNN e o cenário white-box testado.

## Arquivos disponíveis no GitHub

O repositório inclui:

- código-fonte, testes e documentação;
- arquivos do Fashion-MNIST;
- checkpoints treinados dos modelos padrão e protegido;
- CSV de métricas e resultados por amostra;
- gráficos, exemplos adversariais e logs.

O ambiente virtual `.venv`, caches e bytecode Python não são versionados,
porque são arquivos locais reconstruíveis. Depois de clonar o projeto, ainda é
necessário instalar as dependências, mas os modelos e resultados oficiais já
estarão disponíveis.

## Documentação complementar

- [Arquitetura](docs/arquitetura.md)
- [Metodologia](docs/metodologia.md)
- [Análise de riscos](docs/analise_de_riscos.md)
- [Guia de execução](docs/guia_de_execucao.md)
- [Interpretação dos resultados](docs/resultados.md)
- [Roteiro de apresentação](docs/roteiro_apresentacao.md)
