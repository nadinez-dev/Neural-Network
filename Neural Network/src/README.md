Rede neural do zero: reconhecimento de dígitos

Uma rede neural multicamada implementada em NumPy para reconhecer dígitos escritos à mão. O projeto usa o conjunto `digits` do scikit-learn: 1.797 imagens pequenas em tons de cinza, cada uma com 8 × 8 pixels e um rótulo de 0 a 9. Os dados já vêm com a biblioteca, então o treino não precisa baixar arquivos.

## O que este projeto demonstra

- Propagação para frente com uma camada oculta ReLU e uma saída softmax.
- Entropia cruzada e retropropagação calculadas explicitamente com NumPy.
- Treino em mini lotes, embaralhamento reproduzível e parada antecipada pela validação.
- Separação estratificada de treino, validação e teste.
- Salvamento e carregamento dos pesos em um arquivo compacto `.npz`.
- Inferência pela linha de comando, com visualização do dígito em texto.

## Comece

Requer Python 3.10 ou mais recente.

```bash
python -m venv .venv
```

Ative o ambiente virtual e instale o projeto:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install -e .
```

Treine a rede e veja o relatório no conjunto de teste:

```bash
python -m digits_nn.train
```

O modelo será salvo em `models/digits_model.npz`. Para experimentar uma previsão:

```bash
python -m digits_nn.predict --index 42
```

Você também pode ajustar o número de épocas e a semente:

```bash
python -m digits_nn.train --epochs 100 --seed 7
```

## Arquitetura

```text
Imagem 8 × 8 (64 valores) → camada oculta ReLU (64 neurônios) → softmax (10 classes)
```

Os pixels são normalizados para o intervalo `[0, 1]`. A implementação principal está em `src/digits_nn/network.py`; ela não usa frameworks de deep learning. O scikit-learn fornece os dados e as ferramentas de divisão e avaliação.

## Estrutura

```text
src/digits_nn/
├── network.py   # arquitetura, retropropagação, treino e persistência
├── train.py     # fluxo de treino, validação e avaliação
└── predict.py   # inferência de um exemplo
```

## Próximas melhorias

- Comparar diferentes tamanhos de camada oculta e taxas de aprendizado.
- Desenhar uma matriz de confusão para inspecionar os erros por classe.
- Criar uma pequena interface web para desenhar e classificar um dígito.

## Licença

Este projeto é distribuído sob a licença MIT. Consulte `LICENSE`.
