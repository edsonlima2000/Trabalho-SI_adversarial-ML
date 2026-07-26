# Análise de riscos

| Elemento | Definição no laboratório |
|---|---|
| Ativo | Integridade da decisão do classificador e suas evidências |
| Ameaça | Ator que altera uma imagem para induzir erro |
| Vulnerabilidade | Sensibilidade da fronteira de decisão ao gradiente |
| Evento | Entrada correta torna-se incorreta após FGSM |
| Impacto | Comprometimento da integridade da inferência |
| Controle | Treinamento adversarial FGSM 50/50 |
| Evidência | Métricas, imagens, gráficos, CSV e logs |

## Risco residual

O controle é específico para FGSM, epsilon 0,15, Fashion-MNIST e a arquitetura
avaliada. Não garante segurança contra ataques adaptativos, outras ameaças,
perturbações físicas ou fora da distribuição. A taxa de sucesso remanescente,
os erros limpos e uma eventual perda de acurácia limpa materializam o risco.
