# Projeto 1 — Classificação MNIST

## 💻 O Desafio Técnico

Desenvolva um **modelo de Visão Computacional** capaz de **classificar dígitos manuscritos (0-9)**, e posteriormente **otimize-o para execução em dispositivos Edge**.

O foco não é apenas obter alta acurácia, mas **compreender o fluxo completo**:

**treinamento → validação → salvamento → conversão → otimização**

## 🎯 Conjunto de Dados

Dataset **MNIST**, disponível diretamente via `tf.keras.datasets.mnist` (não é necessário download manual).

## ✅ Requisitos Obrigatórios

### Etapa 1 — Treinamento do Modelo (`train_model.py`)

Implemente:

- Carregamento do dataset MNIST via TensorFlow
- **Split explícito treino/validação** (ex: `validation_split` ou um split manual)
- Construção de uma CNN com:
  - **3 a 4 blocos convolucionais** (`Conv2D` + `BatchNormalization` + `MaxPooling2D`)
  - Camada de `Dropout` antes da saída, para regularização
- Treinamento com **early stopping** baseado na perda de validação (`EarlyStopping`)
- Exibição da **acurácia de validação final** no terminal
- Salvamento do modelo treinado em formato Keras (`model.h5`)

### Etapa 2 — Otimização do Modelo (`optimize_model.py`)

Implemente:

- Carregamento do `model.h5` treinado
- Conversão para **TensorFlow Lite** (`model.tflite`)
- Aplicação de uma técnica de otimização (ex: **Dynamic Range Quantization**)

### Etapa 3 — Inferência com o Modelo Otimizado (`run_inference.py`)

Implemente:

- Carregamento especificamente do **`model.tflite`** (o artefato de edge — não
  o `model.h5`) usando `tf.lite.Interpreter`
- Execução de inferência em pelo menos **5 amostras** do conjunto de teste
- Exibição no terminal, para cada amostra, da classe **predita** vs. a classe **real**

> 💡 Essa etapa existe porque uma métrica agregada (accuracy) pode esconder
> problemas que só aparecem olhando exemplos individuais. Também é o teste mais
> próximo do uso real em produção: carregar o artefato de edge e classificar
> uma entrada por vez.

**Objetivo:** reduzir o tamanho do modelo, mantendo desempenho adequado para aplicações de Edge AI.

## 📂 Estrutura da Pasta

⚠️ Não altere os nomes dos arquivos.

```
projetos/1-classificacao-mnist/
├── train_model.py         # ✏️ Treinamento do modelo
├── optimize_model.py      # ✏️ Conversão e otimização
├── run_inference.py       # ✏️ Inferência de exemplo com o modelo otimizado
├── requirements.txt       # 📄 Dependências do projeto
├── model.h5               # 🤖 Gerado por você — deve ser commitado
├── model.tflite           # ⚡ Gerado por você — deve ser commitado
└── README.md               # 📝 Este arquivo (também usado como relatório)
```

## ⚠️ Restrições e Considerações de Engenharia

- Entrada do modelo: imagens 28x28, 1 canal (grayscale), normalizadas em [0, 1]
- CNN simples — evite arquiteturas muito profundas
- Não utilize modelos pré-treinados
- Número de épocas limitado (ex: até 15, com early stopping)
- Treinamento apenas em CPU

## ⚖️ Critérios de Avaliação

- **Funcionalidade** — execução correta dos scripts e geração dos arquivos `.h5` e `.tflite`
- **Qualidade do modelo** — acurácia de validação consistente com o esperado para o dataset
- **Edge AI** — conversão correta para `.tflite` com técnica de otimização aplicada
- **Documentação** — preenchimento adequado do relatório abaixo

---

## 📝 Relatório do Candidato

👤 **Nome Completo:** Weliton Rodrigues

### 1️⃣ Resumo da Arquitetura do Modelo

A arquitetura implementada é uma Rede Neural Convolucional (CNN) composta por **3 blocos convolucionais**:
- Cada bloco convolucional é estruturado com uma camada convolucional `Conv2D` com função de ativação ReLU e preenchimento `same` (filtros: 32 no bloco 1, 64 no bloco 2 e 128 no bloco 3), uma camada de normalização `BatchNormalization` para regularizar as ativações de forma a acelerar e estabilizar o aprendizado, e uma camada de subamostragem `MaxPooling2D` com janela `(2, 2)` para redução de dimensionalidade espacial.
- Após os blocos, a saída bidimensional é achatada via `Flatten` para alimentar um classificador densamente conectado (`Dense` de 128 neurônios com ativação ReLU).
- Logo antes da camada densa de saída (10 classes com ativação `softmax`), foi inserida uma camada de `Dropout(0.3)` para mitigar o overfitting.
- **Estratégia de Validação:** Foi realizado um split manual de 20% do dataset de treinamento para validação (12.000 imagens para validação e 48.000 imagens para treino).
- **Early Stopping:** Utilizou-se o callback `EarlyStopping` monitorando a perda de validação (`val_loss`) com paciência de 3 épocas. Isso garante a interrupção segura do treinamento quando a rede para de aprender e restaura os pesos correspondentes à melhor época (menor `val_loss`) via `restore_best_weights=True`.
- **Justificativa dos Hiperparâmetros:**
  - **Batch size = 256**: Escolhido para otimizar o paralelismo na CPU (através das otimizações do oneDNN do TensorFlow), reduzindo o overhead do loop de treino por época e acelerando a execução.
  - **Epochs = 15**: Um teto de 15 épocas foi estabelecido como suficiente para convergência rápida do modelo em CPU sem desperdício de processamento.
  - **Dropout rate = 0.3**: Selecionado para introduzir regularização adequada no classificador sem reduzir excessivamente a capacidade do modelo.

### 2️⃣ Bibliotecas Utilizadas

- **TensorFlow**: `2.17.0` (com Keras integrado)
- **NumPy**: `1.26.4`

### 3️⃣ Técnica de Otimização do Modelo

A técnica utilizada para otimizar o modelo em `optimize_model.py` foi a **Dynamic Range Quantization** (Quantização de Faixa Dinâmica) através do framework TensorFlow Lite (`converter.optimizations = [tf.lite.Optimize.DEFAULT]`).
Esta técnica converte pós-treinamento os pesos de ponto flutuante de 32 bits (float32) para inteiros de 8 bits (int8). Durante a inferência, os pesos são desquantizados de volta para ponto flutuante de forma dinâmica baseada no intervalo das ativações, reduzindo muito o tamanho físico do arquivo do modelo e melhorando a velocidade de execução na CPU com impacto mínimo na acurácia.

### 4️⃣ Resultados Obtidos

- **Acurácia de Validação Final (h5):** 99,23% (0.9923) obtida na época 10.
- **Acurácia de Teste Final (h5):** 99,25% (0.9925).
- **Tamanho do arquivo `model.h5`:** 2,84 MB (2.979.048 bytes).
- **Tamanho do arquivo `model.tflite`:** 248,96 KB (254.936 bytes).
- **Fator de redução:** Redução de aproximadamente **91,44%** em relação ao modelo original.

### 5️⃣ Comentários Adicionais (Opcional)

- **Dificuldade e Decisão Técnica:** Ao rodar o script de treinamento com a verbosidade padrão `verbose=1` no console do Windows, ocorreu um erro de codificação (`UnicodeEncodeError`) porque o terminal por padrão não suporta os caracteres unicode de desenho de caixa (como `━` e `╸`) que o Keras usa na sua barra de progresso. A solução adotada foi mudar a verbosidade para `verbose=2` (uma linha por época) e simplificar as strings impressas para caracteres puramente ASCII (removendo acentos como em "Validação" para "Validacao"), garantindo que o código rode com robustez de ponta a ponta sem intervenção e sem falhar em nenhuma máquina Windows.
- **Limitações do TFLite:** A quantização de faixa dinâmica não quantiza por completo as ativações (que permanecem float32 em tempo de execução). Se o dispositivo embarcado de destino suportasse apenas operações puramente inteiras, seria necessário utilizar quantização inteira completa (Full Integer Quantization).

### 6️⃣ Exemplo de Inferência

A saída obtida no terminal ao executar `run_inference.py` foi:
```
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
Rodando inferencia em 5 amostras usando model.tflite:

Amostra 1: predito=7 | real=7
Amostra 2: predito=2 | real=2
Amostra 3: predito=1 | real=1
Amostra 4: predito=0 | real=0
Amostra 5: predito=4 | real=4
```
**Comentário sobre as amostras:** O modelo otimizado obteve 100% de acerto nas 5 primeiras amostras testadas. A quantização não afetou a habilidade de classificar corretamente esses dígitos manuscritos e confirma que a precisão foi preservada enquanto o modelo ficou ~11 vezes mais leve.

