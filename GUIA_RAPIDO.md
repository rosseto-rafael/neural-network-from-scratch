# 🚀 Guia Rápido de Uso

## Instalação e Configuração

### 1. Instalar Dependências
```bash
pip install -r requirements.txt
```

## Exemplos Prontos para Executar

### Exemplo 1: Problema XOR (5 minutos)
```bash
python exemplo_xor.py
```
**O que faz**: Resolve o problema XOR, demonstrando que a rede pode aprender relações não-lineares.

**Saída esperada**:
- Acurácia: 100%
- Gráfico mostrando a região de decisão
- Arquivo `xor_resultados.png`

---

### Exemplo 2: Classificação Binária (10 minutos)
```bash
python exemplo_classificacao.py
```
**O que faz**: Classifica pontos em dois círculos concêntricos.

**Saída esperada**:
- Acurácia de treino: ~98-100%
- Acurácia de teste: ~95-98%
- Arquivo `classificacao_resultados.png`

---

### Exemplo 3: Regressão (10 minutos)
```bash
python exemplo_regressao.py
```
**O que faz**: Aproxima uma função não-linear (combinação de senos).

**Saída esperada**:
- R² > 0.95
- RMSE < 0.2
- Arquivo `regressao_resultados.png`

---

### Exemplo 4: Testes e Comparações (15 minutos)
```bash
python teste_comparacao.py
```
**O que faz**: Compara diferentes configurações (funções de ativação, taxas de aprendizado, arquiteturas).

**Saída esperada**:
- 4 gráficos comparativos
- Análise detalhada no terminal

## Criar Seu Próprio Modelo

### Template Básico

```python
import numpy as np
from rede_neural import RedeNeural

# 1. PREPARAR DADOS
X_treino = np.array([[...], [...]])  # Seus dados de entrada
y_treino = np.array([[...], [...]])  # Seus dados de saída

# 2. CRIAR REDE
rede = RedeNeural(
    arquitetura=[n_entrada, n_oculta, n_saida],
    taxa_aprendizado=0.1,
    funcao_ativacao='sigmoid'
)

# 3. TREINAR
rede.treinar(X_treino, y_treino, epocas=1000)

# 4. PREVER
predicoes = rede.prever(X_teste)

# 5. AVALIAR
acuracia = rede.acuracia(X_teste, y_teste)
print(f"Acurácia: {acuracia:.2f}%")
```

## Escolha de Hiperparâmetros

### Arquitetura
```python
# Classificação simples
arquitetura = [n_features, 4, 1]

# Classificação complexa
arquitetura = [n_features, 8, 6, 1]

# Regressão
arquitetura = [n_features, 16, 16, 1]
```

### Taxa de Aprendizado
```python
# Problema simples
taxa_aprendizado = 0.5

# Problema médio
taxa_aprendizado = 0.1

# Problema complexo
taxa_aprendizado = 0.01
```

### Função de Ativação
```python
# Classificação binária
funcao_ativacao = 'sigmoid'

# Dados normalizados (-1 a 1)
funcao_ativacao = 'tanh'

# Redes profundas
funcao_ativacao = 'relu'
```

### Número de Épocas
```python
# Problema simples (XOR)
epocas = 3000-5000

# Problema médio
epocas = 2000-3000

# Problema complexo
epocas = 5000-10000
```

## Checklist de Debugging

Se a rede não está aprendendo:

- [ ] Dados normalizados? `X = (X - X.mean()) / X.std()`
- [ ] Taxa de aprendizado adequada? Tente 0.1
- [ ] Rede grande o suficiente? Adicione mais neurônios
- [ ] Função de ativação apropriada? Tente 'sigmoid'
- [ ] Treinando por épocas suficientes? Tente 3000+
- [ ] Dados balanceados? Verifique distribuição de classes
- [ ] Inicialização correta? (já está implementada)

## Fluxo de Trabalho Recomendado

### 1️⃣ Exploração Inicial
- Execute os exemplos prontos
- Entenda a saída e visualizações
- Modifique parâmetros e observe mudanças

### 2️⃣ Experimentação
- Use `teste_comparacao.py` como base
- Teste diferentes configurações
- Compare resultados

### 3️⃣ Seu Problema
- Prepare seus dados (normalização!)
- Comece com arquitetura simples
- Aumente complexidade gradualmente
- Use conjunto de validação

### 4️⃣ Otimização
- Ajuste taxa de aprendizado
- Ajuste número de épocas
- Experimente funções de ativação
- Salve melhores modelos

## Comandos Úteis

### Verificar versões instaladas
```bash
pip list | grep -E "numpy|matplotlib"
```

### Executar todos os exemplos
```bash
python exemplo_xor.py && python exemplo_classificacao.py && python exemplo_regressao.py
```

### Ver estrutura da rede
```python
rede = RedeNeural([2, 4, 1])
print("Número de camadas:", rede.num_camadas)
print("Arquitetura:", rede.arquitetura)
for i, (w, b) in enumerate(zip(rede.pesos, rede.bias)):
    print(f"Camada {i}: Pesos {w.shape}, Bias {b.shape}")
```

## Métricas de Avaliação

### Classificação
```python
# Acurácia
acuracia = rede.acuracia(X_teste, y_teste)

# Erro
erro = rede.calcular_erro(y_teste, predicoes)
```

### Regressão
```python
# MSE
mse = np.mean((y_real - y_pred) ** 2)

# RMSE
rmse = np.sqrt(mse)

# MAE
mae = np.mean(np.abs(y_real - y_pred))

# R²
ss_res = np.sum((y_real - y_pred) ** 2)
ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
r2 = 1 - (ss_res / ss_tot)
```

## Salvando e Carregando Modelos

### Salvar
```python
rede.salvar_modelo('meu_modelo.npz')
```

### Carregar
```python
rede = RedeNeural([2, 4, 1])  # Criar com mesma arquitetura
rede.carregar_modelo('meu_modelo.npz')
```

## Dicas de Performance

1. **Normalize seus dados**: SEMPRE!
   ```python
   X = (X - X.mean()) / X.std()
   ```

2. **Comece simples**: Rede pequena primeiro
   ```python
   [n_entrada, 4, 1]  # Começar aqui
   ```

3. **Monitore o aprendizado**: Use verbose=True
   ```python
   rede.treinar(X, y, epocas=1000, verbose=True)
   ```

4. **Use validação**: Detecte overfitting
   ```python
   rede.treinar(X_treino, y_treino, validacao=(X_val, y_val))
   ```

5. **Visualize**: Gráficos revelam problemas
   ```python
   plt.plot(rede.historico_erro)
   ```

## Problemas Comuns

| Problema | Causa Provável | Solução |
|----------|----------------|---------|
| Erro constante | Learning rate muito baixo | Aumentar α |
| Erro oscilando | Learning rate muito alto | Reduzir α |
| NaN/Inf | Explosão de gradientes | Reduzir α, verificar dados |
| Underfitting | Rede muito simples | Mais neurônios/camadas |
| Overfitting | Rede muito complexa | Simplificar ou mais dados |

## Recursos Rápidos

- **Documentação completa**: Veja `README.md`
- **Código fonte**: `rede_neural.py` (bem comentado!)
- **Exemplos**: `exemplo_*.py`
- **Testes**: `teste_comparacao.py`

---

**Dúvidas?** Leia os comentários no código fonte - cada função está bem documentada!

**Quer experimentar?** Comece com `exemplo_xor.py` e modifique os parâmetros!

