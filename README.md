# Rede Neural Artificial - Implementação Didática

Este projeto contém uma implementação educacional de uma Rede Neural Artificial (RNA) em Python puro, sem uso de bibliotecas de machine learning, desenvolvida para estudos na disciplina acadêmica de Inteligência Artificial.

## 📚 Objetivo

Fornecer uma implementação clara e comentada de uma rede neural feedforward com backpropagation, permitindo que estudantes compreendam os conceitos fundamentais por trás das redes neurais artificiais.

## 🎓 Conceitos Implementados

### 1. **Arquitetura da Rede Neural**
- **Rede Feedforward (Multicamadas)**: Informação flui em uma única direção, da entrada para a saída
- **Camadas totalmente conectadas**: Cada neurônio de uma camada conecta-se a todos os neurônios da próxima camada
- **Arquitetura flexível**: Permite definir qualquer número de camadas e neurônios

### 2. **Forward Propagation (Propagação para Frente)**
Processo de calcular a saída da rede:
```
z = X · W + b    (combinação linear)
a = f(z)         (aplicar função de ativação)
```

### 3. **Backward Propagation (Retropropagação)**
Algoritmo para calcular gradientes e atualizar pesos:
- Calcula o erro na saída
- Propaga o erro para trás através da rede
- Usa a regra da cadeia para calcular gradientes
- Atualiza pesos usando gradiente descendente

### 4. **Funções de Ativação**

| Função | Equação | Uso |
|--------|---------|-----|
| **Sigmoid** | σ(x) = 1/(1 + e^(-x)) | Classificação binária, saídas entre 0 e 1 |
| **Tanh** | tanh(x) = (e^x - e^(-x))/(e^x + e^(-x)) | Valores entre -1 e 1, geralmente melhor que sigmoid |
| **ReLU** | f(x) = max(0, x) | Redes profundas, evita vanishing gradient |

### 5. **Gradiente Descendente**
Algoritmo de otimização que ajusta os pesos para minimizar o erro:
```
W = W - α · ∂E/∂W
```
onde α é a taxa de aprendizado (learning rate)

## 📁 Estrutura do Projeto

```
redes-neurais/
│
├── rede_neural.py           # Implementação principal da rede neural
├── exemplo_xor.py            # Exemplo 1: Problema XOR
├── exemplo_classificacao.py  # Exemplo 2: Classificação binária
├── exemplo_regressao.py      # Exemplo 3: Regressão
├── requirements.txt          # Dependências do projeto
└── README.md                 # Este arquivo
```

## 🚀 Como Usar

### Instalação

1. Clone o repositório ou baixe os arquivos
2. Instale as dependências:

```bash
pip install -r requirements.txt
```

### Executando os Exemplos

#### Exemplo 1: Problema XOR
Problema clássico que demonstra a necessidade de camadas ocultas:

```bash
python exemplo_xor.py
```

Este exemplo resolve o problema XOR (OU Exclusivo), que não é linearmente separável e requer pelo menos uma camada oculta.

#### Exemplo 2: Classificação Binária
Classificação de dados em duas classes (círculos concêntricos):

```bash
python exemplo_classificacao.py
```

Demonstra como a rede pode aprender fronteiras de decisão não-lineares complexas.

#### Exemplo 3: Regressão
Aproximação de função não-linear:

```bash
python exemplo_regressao.py
```

Mostra como usar redes neurais para problemas de regressão (prever valores contínuos).

## 💻 Uso da Classe RedeNeural

### Exemplo Básico

```python
import numpy as np
from rede_neural import RedeNeural

# Dados de exemplo (XOR)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# Criar rede: 2 entradas, 4 neurônios ocultos, 1 saída
rede = RedeNeural(
    arquitetura=[2, 4, 1],
    taxa_aprendizado=0.5,
    funcao_ativacao='sigmoid'
)

# Treinar
rede.treinar(X, y, epocas=5000, verbose=True)

# Fazer predições
predicoes = rede.prever(X)
print("Predições:", predicoes)

# Calcular acurácia
acuracia = rede.acuracia(X, y)
print(f"Acurácia: {acuracia:.2f}%")

# Salvar modelo
rede.salvar_modelo('meu_modelo.npz')
```

### Parâmetros Principais

#### `RedeNeural.__init__()`
- **`arquitetura`** (list): Lista com número de neurônios em cada camada
  - Exemplo: `[2, 4, 3, 1]` = 2 entradas, 2 camadas ocultas (4 e 3 neurônios), 1 saída
- **`taxa_aprendizado`** (float): Taxa de aprendizado (learning rate)
  - Valores típicos: 0.001 a 0.5
  - Valores menores: convergência mais lenta mas estável
  - Valores maiores: convergência mais rápida mas pode divergir
- **`funcao_ativacao`** (str): Função de ativação
  - `'sigmoid'`: Para classificação binária
  - `'tanh'`: Para dados normalizados
  - `'relu'`: Para redes mais profundas

#### `RedeNeural.treinar()`
- **`X`** (array): Dados de entrada (shape: `[n_amostras, n_features]`)
- **`y`** (array): Valores alvo (shape: `[n_amostras, n_outputs]`)
- **`epocas`** (int): Número de iterações de treinamento
- **`verbose`** (bool): Se True, imprime progresso
- **`validacao`** (tuple): Opcional, `(X_val, y_val)` para monitorar overfitting

## 📊 Visualizações

Cada exemplo gera visualizações que ajudam a entender o comportamento da rede:

1. **Região de Decisão**: Mostra como a rede classifica diferentes pontos do espaço
2. **Curva de Aprendizado**: Evolução do erro durante o treinamento
3. **Comparação Real vs Predito**: Qualidade das predições
4. **Dados de Treino e Teste**: Distribuição dos dados

## 🎯 Conceitos Matemáticos

### Forward Propagation

Para cada camada `l`:

```
z^[l] = W^[l] · a^[l-1] + b^[l]
a^[l] = g(z^[l])
```

onde:
- `z^[l]`: pré-ativação da camada l
- `W^[l]`: matriz de pesos
- `b^[l]`: vetor de bias
- `g()`: função de ativação
- `a^[l]`: ativação (saída) da camada l

### Backward Propagation

Gradientes calculados usando a regra da cadeia:

```
δ^[L] = (a^[L] - y) ⊙ g'(z^[L])           (erro na saída)
δ^[l] = (W^[l+1])^T · δ^[l+1] ⊙ g'(z^[l]) (propagar erro para trás)

dW^[l] = (1/m) · a^[l-1]^T · δ^[l]        (gradiente dos pesos)
db^[l] = (1/m) · Σ δ^[l]                  (gradiente do bias)
```

onde:
- `⊙`: multiplicação elemento a elemento (Hadamard)
- `m`: número de exemplos de treinamento
- `δ^[l]`: erro na camada l

### Atualização de Parâmetros

```
W^[l] := W^[l] - α · dW^[l]
b^[l] := b^[l] - α · db^[l]
```

onde `α` é a taxa de aprendizado.

## 🔬 Dicas para Experimentação

### Ajustando Hiperparâmetros

1. **Taxa de Aprendizado**
   - Muito alta: Divergência, erro oscilante
   - Muito baixa: Convergência lenta
   - Solução: Começar com 0.1 e ajustar

2. **Número de Neurônios/Camadas**
   - Poucos: Underfitting (não aprende)
   - Muitos: Overfitting (decora os dados)
   - Solução: Começar simples e aumentar gradualmente

3. **Função de Ativação**
   - Sigmoid: Classificação binária, pode sofrer de vanishing gradient
   - Tanh: Similar ao sigmoid mas com média zero
   - ReLU: Redes profundas, mais eficiente

4. **Número de Épocas**
   - Poucos: Underfitting
   - Muitos: Overfitting
   - Solução: Monitorar erro de validação, parar quando começar a subir

### Inicialização de Pesos

A implementação usa **Inicialização de Xavier/Glorot**:
```python
limite = sqrt(6 / (n_entrada + n_saida))
W ~ Uniforme(-limite, limite)
```

Isso ajuda a:
- Evitar gradientes muito grandes ou pequenos
- Melhorar convergência
- Prevenir saturação das funções de ativação

### Normalização de Dados

Sempre normalize seus dados antes de treinar:
```python
X_norm = (X - X.mean()) / X.std()
```

Benefícios:
- Convergência mais rápida
- Evita dominância de features com valores grandes
- Estabiliza o treinamento

## 📖 Recursos Adicionais para Estudo

### Livros
- "Neural Networks and Deep Learning" - Michael Nielsen (online grátis)
- "Deep Learning" - Ian Goodfellow, Yoshua Bengio, Aaron Courville

### Cursos Online
- Coursera: "Neural Networks and Deep Learning" - Andrew Ng
- Fast.ai: "Practical Deep Learning for Coders"

### Conceitos para Aprofundar
- Regularização (L1, L2, Dropout)
- Batch Normalization
- Diferentes otimizadores (Adam, RMSprop, Momentum)
- Redes Convolucionais (CNNs)
- Redes Recorrentes (RNNs, LSTMs)

## 🐛 Problemas Comuns e Soluções

### 1. Erro não diminui
- **Causa**: Taxa de aprendizado muito alta
- **Solução**: Reduzir learning rate (ex: de 0.5 para 0.1)

### 2. Convergência muito lenta
- **Causa**: Taxa de aprendizado muito baixa
- **Solução**: Aumentar learning rate ou número de épocas

### 3. Overfitting (erro treino baixo, teste alto)
- **Solução**: 
  - Mais dados de treinamento
  - Rede menor (menos neurônios/camadas)
  - Regularização (implementar L2)

### 4. Underfitting (erro alto em treino e teste)
- **Solução**:
  - Rede maior (mais neurônios/camadas)
  - Treinar por mais épocas
  - Função de ativação diferente

### 5. Gradientes explodindo (NaN/Inf)
- **Causa**: Learning rate muito alto ou função instável
- **Solução**: 
  - Reduzir learning rate
  - Usar gradient clipping
  - Verificar normalização dos dados

## 📝 Exercícios Propostos

1. **Básico**: Modifique a arquitetura da rede no exemplo XOR e observe o impacto na convergência

2. **Intermediário**: Implemente uma função de custo diferente (cross-entropy para classificação)

3. **Avançado**: Adicione regularização L2 para prevenir overfitting

4. **Desafio**: Implemente mini-batch gradient descent ao invés de batch completo

5. **Projeto**: Use a rede para resolver um problema real (ex: classificar Iris dataset)

## 🤝 Contribuições

Este é um projeto educacional. Sinta-se livre para:
- Adicionar novos exemplos
- Melhorar comentários e documentação
- Implementar novas funcionalidades (dropout, batch normalization, etc.)
- Corrigir bugs

## 📄 Licença

Este projeto é de código aberto e está disponível para fins educacionais.

## 👨‍🏫 Sobre

Implementação desenvolvida para a disciplina de Inteligência Artificial.

**Nota**: Esta é uma implementação didática focada em clareza e compreensão. Para aplicações em produção, use bibliotecas otimizadas como TensorFlow, PyTorch ou Scikit-learn.

---

**Bons estudos! 🚀**

