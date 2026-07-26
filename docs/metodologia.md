# Metodologia

Todos os experimentos usam seed 42, CPU, Adam com taxa 0,001,
CrossEntropyLoss, batch 128 e dez épocas.

## Modelo padrão

É treinado com 100% de imagens legítimas. Na avaliação, o FGSM usa o gradiente
da perda em relação à entrada:

`x_adv = clip(x + 0,15 × sign(∇x J(θ,x,y)), 0, 1)`

## Modelo protegido

Em cada lote, a primeira metade permanece legítima e a segunda é substituída
por exemplos FGSM gerados contra o estado atual do modelo. O ataque da
avaliação é novamente calculado contra cada modelo, preservando o cenário
white-box e evitando avaliar o controle somente com exemplos transferidos.

A taxa de sucesso tem como denominador somente exemplos classificados
corretamente antes do ataque.
