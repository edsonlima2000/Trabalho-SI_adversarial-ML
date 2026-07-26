# Arquitetura

O fluxo é `Fashion-MNIST → CNN → avaliação limpa → FGSM → avaliação atacada`.
Esse processo é executado separadamente para o modelo padrão e o protegido.

A CNN recebe `1 × 28 × 28` e possui:

1. convolução 32 filtros 3×3, ReLU e max pooling 2×2;
2. convolução 64 filtros 3×3, ReLU e max pooling 2×2;
3. flatten, camada densa de 128, ReLU e dropout 0,25;
4. saída com dez logits.

Os módulos em `src/` separam dados, modelo, ataque, treinamento, avaliação,
métricas e visualização. A interface apenas consome modelos pré-treinados.
