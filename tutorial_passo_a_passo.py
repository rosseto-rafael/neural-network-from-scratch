"""
Tutorial Passo a Passo - Entendendo Redes Neurais

Este script é um tutorial interativo que explica cada conceito
e permite que você execute e visualize cada etapa separadamente.
"""

import numpy as np
import matplotlib.pyplot as plt
from rede_neural import RedeNeural


def pausa():
    """Pausa para o usuário ler e pressionar Enter"""
    input("\nPressione Enter para continuar...")


def separador(titulo):
    """Imprime um separador visual"""
    print("\n" + "=" * 80)
    print(f" {titulo}")
    print("=" * 80)


def passo_1_introducao():
    """Passo 1: Introdução aos conceitos"""
    separador("PASSO 1: O que é uma Rede Neural?")
    
    print("""
Uma Rede Neural Artificial é um modelo computacional inspirado no cérebro humano.

CONCEITOS BÁSICOS:

1. NEURÔNIO: Unidade básica que:
   - Recebe várias entradas (x₁, x₂, ..., xₙ)
   - Multiplica cada entrada por um peso (w₁, w₂, ..., wₙ)
   - Soma tudo e adiciona um bias (b)
   - Aplica uma função de ativação
   
   Matematicamente:
   z = w₁·x₁ + w₂·x₂ + ... + wₙ·xₙ + b
   saída = f(z)  onde f é a função de ativação

2. CAMADAS:
   - Camada de ENTRADA: Recebe os dados
   - Camadas OCULTAS: Processam informações
   - Camada de SAÍDA: Produz resultado final

3. APRENDIZADO:
   - A rede ajusta os PESOS e BIAS
   - Objetivo: Minimizar o ERRO entre saída real e desejada
   - Usa BACKPROPAGATION para calcular ajustes
    """)
    
    pausa()
    
    # Visualizar estrutura
    print("\nVISUALIZAÇÃO: Exemplo de Arquitetura [2, 3, 1]")
    print("""
    Entrada      Camada Oculta    Saída
    
     (x₁) ●───────●             
             \\   /│\\            
              \\ / │ \\           
               X  │  ●──────● (ŷ)
              / \\ │ /            
             /   \\│/             
     (x₂) ●───────●              
     
    2 entradas → 3 neurônios ocultos → 1 saída
    """)
    
    rede_exemplo = RedeNeural([2, 3, 1])
    print(f"\nEsta rede tem:")
    print(f"  - {len(rede_exemplo.pesos)} conjuntos de pesos")
    print(f"  - Pesos entrada→oculta: {rede_exemplo.pesos[0].shape}")
    print(f"  - Pesos oculta→saída: {rede_exemplo.pesos[1].shape}")
    
    total_params = sum(w.size for w in rede_exemplo.pesos) + sum(b.size for b in rede_exemplo.bias)
    print(f"  - Total de parâmetros treináveis: {total_params}")
    
    pausa()


def passo_2_funcoes_ativacao():
    """Passo 2: Funções de Ativação"""
    separador("PASSO 2: Funções de Ativação")
    
    print("""
Por que precisamos de funções de ativação?

Sem função de ativação, a rede neural seria apenas uma série de operações lineares,
e não conseguiria aprender relações complexas (não-lineares).

PRINCIPAIS FUNÇÕES:

1. SIGMOID: σ(x) = 1 / (1 + e^(-x))
   - Saída entre 0 e 1
   - Útil para probabilidades
   - Problema: Vanishing gradient (gradientes muito pequenos)

2. TANH: tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
   - Saída entre -1 e 1
   - Centralizada em zero (melhor que sigmoid)
   - Também sofre de vanishing gradient

3. ReLU: f(x) = max(0, x)
   - Saída entre 0 e +∞
   - Mais eficiente computacionalmente
   - Resolve vanishing gradient
   - Pode "morrer" (neurônios sempre zero)
    """)
    
    pausa()
    
    # Visualizar funções
    print("\nGerando gráficos das funções de ativação...")
    
    x = np.linspace(-5, 5, 1000).reshape(-1, 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    funcoes = {
        'sigmoid': ('Sigmoid', 'blue'),
        'tanh': ('Tanh', 'green'),
        'relu': ('ReLU', 'red')
    }
    
    for idx, (nome, (titulo, cor)) in enumerate(funcoes.items()):
        rede = RedeNeural([1, 1], funcao_ativacao=nome)
        y = rede.funcao_ativacao(x)
        
        axes[idx].plot(x, y, linewidth=3, color=cor, label=titulo)
        axes[idx].set_xlabel('x', fontsize=12)
        axes[idx].set_ylabel('f(x)', fontsize=12)
        axes[idx].set_title(titulo, fontsize=14, fontweight='bold')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].axhline(0, color='black', linewidth=0.8)
        axes[idx].axvline(0, color='black', linewidth=0.8)
        
        # Adicionar informações
        if nome == 'sigmoid':
            axes[idx].text(0, -1.5, 'Intervalo: (0, 1)', ha='center', fontsize=10,
                          bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        elif nome == 'tanh':
            axes[idx].text(0, -1.5, 'Intervalo: (-1, 1)', ha='center', fontsize=10,
                          bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        else:
            axes[idx].text(0, -1.5, 'Intervalo: [0, +∞)', ha='center', fontsize=10,
                          bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('tutorial_funcoes_ativacao.png', dpi=150, bbox_inches='tight')
    print("Gráfico salvo como 'tutorial_funcoes_ativacao.png'")
    plt.show()
    
    pausa()


def passo_3_forward_propagation():
    """Passo 3: Forward Propagation"""
    separador("PASSO 3: Forward Propagation (Propagação para Frente)")
    
    print("""
Forward Propagation é o processo de calcular a saída da rede.

ALGORITMO:
1. Começar com os dados de entrada (X)
2. Para cada camada:
   a) Calcular z = X · W + b  (combinação linear)
   b) Calcular a = f(z)        (aplicar função de ativação)
   c) A saída 'a' vira entrada da próxima camada
3. A última ativação é a predição da rede

EXEMPLO NUMÉRICO:
    """)
    
    # Criar exemplo simples
    print("Vamos criar uma rede pequena [2, 2, 1] e fazer um forward pass:")
    
    rede = RedeNeural([2, 2, 1], taxa_aprendizado=0.1, funcao_ativacao='sigmoid')
    
    # Definir pesos manualmente para exemplo didático
    rede.pesos[0] = np.array([[0.5, -0.3], [0.2, 0.8]])
    rede.bias[0] = np.array([[0.1, -0.2]])
    rede.pesos[1] = np.array([[0.6], [-0.4]])
    rede.bias[1] = np.array([[0.3]])
    
    # Entrada de exemplo
    X = np.array([[1.0, 0.5]])
    
    print(f"\n1. Entrada: X = {X[0]}")
    
    print(f"\n2. Pesos entrada→oculta:")
    print(f"   W1 = \n{rede.pesos[0]}")
    print(f"   b1 = {rede.bias[0][0]}")
    
    # Camada oculta
    z1 = np.dot(X, rede.pesos[0]) + rede.bias[0]
    a1 = rede.funcao_ativacao(z1)
    
    print(f"\n3. Camada Oculta:")
    print(f"   z1 = X·W1 + b1 = {z1[0]}")
    print(f"   a1 = sigmoid(z1) = {a1[0]}")
    
    print(f"\n4. Pesos oculta→saída:")
    print(f"   W2 = {rede.pesos[1].flatten()}")
    print(f"   b2 = {rede.bias[1][0]}")
    
    # Camada de saída
    z2 = np.dot(a1, rede.pesos[1]) + rede.bias[1]
    a2 = rede.funcao_ativacao(z2)
    
    print(f"\n5. Camada de Saída:")
    print(f"   z2 = a1·W2 + b2 = {z2[0]}")
    print(f"   a2 = sigmoid(z2) = {a2[0]}")
    
    print(f"\n6. RESULTADO FINAL: ŷ = {a2[0][0]:.6f}")
    
    # Verificar com método da rede
    resultado_rede = rede.prever(X)
    print(f"\n   Verificação (usando método da rede): {resultado_rede[0][0]:.6f}")
    print(f"   ✓ Valores coincidem!" if np.allclose(a2, resultado_rede) else "   ✗ Erro!")
    
    pausa()


def passo_4_funcao_custo():
    """Passo 4: Função de Custo"""
    separador("PASSO 4: Função de Custo (Loss Function)")
    
    print("""
A função de custo mede o quão "errada" está a rede.

Nesta implementação, usamos o ERRO QUADRÁTICO MÉDIO (MSE):

    MSE = (1/m) Σ (ŷᵢ - yᵢ)²
    
onde:
    - m = número de exemplos
    - ŷᵢ = predição da rede
    - yᵢ = valor real/esperado

OBJETIVO DO TREINAMENTO: Minimizar o MSE

EXEMPLO:
    """)
    
    y_real = np.array([0, 1, 1, 0])
    
    # Diferentes cenários de predição
    predicoes = {
        'Péssima': np.array([1, 0, 0, 1]),
        'Ruim': np.array([0.7, 0.3, 0.3, 0.7]),
        'Boa': np.array([0.2, 0.8, 0.9, 0.1]),
        'Ótima': np.array([0.01, 0.99, 0.98, 0.02])
    }
    
    print("Valores reais: [0, 1, 1, 0]")
    print()
    
    for nome, pred in predicoes.items():
        mse = np.mean((y_real - pred) ** 2)
        print(f"Predição {nome:8s}: {pred}")
        print(f"  → MSE = {mse:.6f}")
        print()
    
    print("Conclusão: Quanto menor o MSE, melhor a predição!")
    
    pausa()


def passo_5_backpropagation():
    """Passo 5: Backpropagation"""
    separador("PASSO 5: Backpropagation (Retropropagação)")
    
    print("""
Backpropagation é o algoritmo que permite à rede APRENDER.

IDEIA PRINCIPAL:
1. Calcular o erro na saída
2. Propagar esse erro de volta através da rede
3. Calcular quanto cada peso contribuiu para o erro
4. Ajustar os pesos na direção que reduz o erro

MATEMÁTICA:
Para cada camada (de trás para frente):

1. Calcular erro (delta):
   δ^[L] = (a^[L] - y) ⊙ f'(z^[L])  (camada de saída)
   δ^[l] = (W^[l+1])ᵀ·δ^[l+1] ⊙ f'(z^[l])  (camadas ocultas)

2. Calcular gradientes:
   dW^[l] = (1/m) · a^[l-1]ᵀ · δ^[l]
   db^[l] = (1/m) · Σ δ^[l]

3. Atualizar parâmetros:
   W^[l] = W^[l] - α · dW^[l]
   b^[l] = b^[l] - α · db^[l]

onde:
   - α = taxa de aprendizado (learning rate)
   - ⊙ = multiplicação elemento a elemento
   - f' = derivada da função de ativação

Este processo é chamado de GRADIENTE DESCENDENTE.
    """)
    
    pausa()
    
    print("\nVISUALIZAÇÃO: Como o erro diminui durante o treinamento")
    
    # Treinar rede simples e mostrar evolução
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    rede = RedeNeural([2, 4, 1], taxa_aprendizado=0.5, funcao_ativacao='sigmoid')
    
    print("\nTreinando rede para resolver XOR (acompanhe a redução do erro)...")
    rede.treinar(X, y, epocas=2000, verbose=False)
    
    # Plotar evolução do erro
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Escala normal
    ax1.plot(rede.historico_erro, linewidth=2, color='blue')
    ax1.set_xlabel('Época', fontsize=12)
    ax1.set_ylabel('Erro Quadrático Médio', fontsize=12)
    ax1.set_title('Evolução do Erro (Escala Linear)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Escala logarítmica
    ax2.plot(rede.historico_erro, linewidth=2, color='red')
    ax2.set_xlabel('Época', fontsize=12)
    ax2.set_ylabel('Erro Quadrático Médio', fontsize=12)
    ax2.set_title('Evolução do Erro (Escala Log)', fontsize=14, fontweight='bold')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tutorial_backpropagation.png', dpi=150, bbox_inches='tight')
    print("Gráfico salvo como 'tutorial_backpropagation.png'")
    plt.show()
    
    print(f"\nErro inicial: {rede.historico_erro[0]:.6f}")
    print(f"Erro final:   {rede.historico_erro[-1]:.6f}")
    print(f"Redução:      {(1 - rede.historico_erro[-1]/rede.historico_erro[0]) * 100:.2f}%")
    
    pausa()


def passo_6_treinamento_completo():
    """Passo 6: Exemplo Completo de Treinamento"""
    separador("PASSO 6: Treinamento Completo - Problema XOR")
    
    print("""
Agora vamos treinar uma rede do zero para resolver o problema XOR.

PROBLEMA XOR (OU Exclusivo):
    Input 1 | Input 2 | Output
    --------|---------|--------
       0    |    0    |   0
       0    |    1    |   1
       1    |    0    |   1
       1    |    1    |   0

Este é um problema CLÁSSICO que:
- Não pode ser resolvido por um único neurônio (não é linearmente separável)
- REQUER camada(s) oculta(s)
- Demonstra a necessidade de funções não-lineares
    """)
    
    pausa()
    
    # Dados
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    print("\nCONFIGURAÇÃO:")
    print("  Arquitetura: [2, 4, 1]")
    print("  Função de Ativação: Sigmoid")
    print("  Taxa de Aprendizado: 0.5")
    print("  Épocas: 5000")
    
    pausa()
    
    print("\nIniciando treinamento...")
    
    rede = RedeNeural([2, 4, 1], taxa_aprendizado=0.5, funcao_ativacao='sigmoid')
    rede.treinar(X, y, epocas=5000, verbose=True)
    
    print("\n" + "-" * 80)
    print("RESULTADOS:")
    print("-" * 80)
    
    predicoes = rede.prever(X)
    
    print("\nInput  | Target | Predição | Erro")
    print("-" * 45)
    for i in range(len(X)):
        entrada = X[i]
        alvo = y[i][0]
        pred = predicoes[i][0]
        erro = abs(alvo - pred)
        
        emoji = "✓" if erro < 0.1 else "✗"
        print(f"{entrada} |   {alvo}    |  {pred:.4f}  | {erro:.4f} {emoji}")
    
    acuracia = rede.acuracia(X, y)
    print(f"\nAcurácia: {acuracia:.2f}%")
    
    if acuracia == 100:
        print("\n🎉 SUCESSO! A rede aprendeu perfeitamente o padrão XOR!")
    elif acuracia >= 75:
        print("\n👍 Bom! A rede aprendeu razoavelmente. Tente treinar mais épocas.")
    else:
        print("\n⚠️  A rede não aprendeu bem. Tente:")
        print("   - Mais épocas")
        print("   - Taxa de aprendizado diferente")
        print("   - Mais neurônios na camada oculta")
    
    pausa()


def passo_7_visualizacao():
    """Passo 7: Visualização da Decisão"""
    separador("PASSO 7: Visualizando a Fronteira de Decisão")
    
    print("""
Uma forma poderosa de entender o que a rede aprendeu é
visualizar sua "fronteira de decisão" - a região do espaço
onde a rede muda de uma classe para outra.

Vamos treinar uma rede XOR e visualizar como ela divide o espaço.
    """)
    
    pausa()
    
    print("Treinando rede...")
    
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    rede = RedeNeural([2, 4, 1], taxa_aprendizado=0.5, funcao_ativacao='sigmoid')
    rede.treinar(X, y, epocas=5000, verbose=False)
    
    print("Gerando visualização...")
    
    # Criar grid
    x_min, x_max = -0.5, 1.5
    y_min, y_max = -0.5, 1.5
    h = 0.01
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Fazer predições para cada ponto
    Z = rede.prever(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plotar
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Gráfico 1: Heatmap de probabilidades
    ax = axes[0]
    contour = ax.contourf(xx, yy, Z, levels=20, cmap='RdYlBu', alpha=0.8)
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y.ravel(), s=300, 
                        edgecolors='black', linewidth=3, cmap='RdYlBu', 
                        marker='o', zorder=10)
    
    # Adicionar labels aos pontos
    for i, (x, y_val) in enumerate(X):
        ax.annotate(f'({x},{y_val})', xy=(x, y_val), xytext=(10, 10),
                   textcoords='offset points', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Input 1', fontsize=12)
    ax.set_ylabel('Input 2', fontsize=12)
    ax.set_title('Probabilidades da Rede Neural', fontsize=14, fontweight='bold')
    plt.colorbar(contour, ax=ax, label='P(Output = 1)')
    ax.grid(True, alpha=0.3)
    
    # Gráfico 2: Classificação binária
    ax = axes[1]
    Z_binary = (Z > 0.5).astype(int)
    contour = ax.contourf(xx, yy, Z_binary, levels=1, cmap='RdYlBu', alpha=0.6)
    ax.scatter(X[:, 0], X[:, 1], c=y.ravel(), s=300, 
              edgecolors='black', linewidth=3, cmap='RdYlBu',
              marker='s', zorder=10)
    
    ax.set_xlabel('Input 1', fontsize=12)
    ax.set_ylabel('Input 2', fontsize=12)
    ax.set_title('Regiões de Decisão (limiar=0.5)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Adicionar legenda
    ax.text(0.5, -0.3, 'Azul = Classe 0 | Vermelho = Classe 1', 
            ha='center', fontsize=11, bbox=dict(boxstyle='round', 
            facecolor='yellow', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('tutorial_visualizacao.png', dpi=150, bbox_inches='tight')
    print("Gráfico salvo como 'tutorial_visualizacao.png'")
    plt.show()
    
    print("""
INTERPRETAÇÃO:

- Lado ESQUERDO: Mostra a "confiança" da rede (probabilidade)
  * Azul escuro → Confiante que é classe 0
  * Vermelho escuro → Confiante que é classe 1
  * Amarelo → Incerto (perto do limiar 0.5)

- Lado DIREITO: Decisão binária final (classificação)
  * Azul = Classe 0
  * Vermelho = Classe 1

Observe como a rede criou regiões NÃO-LINEARES para separar as classes!
Isso só é possível graças às camadas ocultas e funções de ativação.
    """)
    
    pausa()


def passo_8_conclusao():
    """Passo 8: Conclusão e Próximos Passos"""
    separador("PASSO 8: Conclusão e Próximos Passos")
    
    print("""
PARABÉNS! 🎉 Você completou o tutorial de Redes Neurais!

RESUMO DO QUE APRENDEMOS:

1. ✅ Estrutura básica de uma rede neural
2. ✅ Funções de ativação e sua importância
3. ✅ Forward Propagation (como calcular a saída)
4. ✅ Função de custo (como medir o erro)
5. ✅ Backpropagation (como aprender)
6. ✅ Treinamento completo de uma rede
7. ✅ Visualização e interpretação de resultados

CONCEITOS-CHAVE:

🧠 Neurônio: Unidade que faz combinação linear + ativação
🔄 Forward Pass: Calcular saída
↩️  Backward Pass: Calcular gradientes e atualizar pesos
📉 Gradiente Descendente: Algoritmo de otimização
🎯 Função de Custo: Mede o erro da rede
⚡ Função de Ativação: Adiciona não-linearidade

PRÓXIMOS PASSOS:

1. 📚 Experimente os outros exemplos:
   - exemplo_classificacao.py: Dataset mais complexo
   - exemplo_regressao.py: Problemas de regressão
   - teste_comparacao.py: Compare configurações

2. 🔬 Experimente modificar:
   - Número de neurônios
   - Número de camadas
   - Taxa de aprendizado
   - Função de ativação
   - Número de épocas

3. 💡 Projetos sugeridos:
   - Classificar dataset Iris
   - Reconhecer dígitos manuscritos (MNIST)
   - Prever preços de casas
   - Classificar emails (spam/não-spam)

4. 📖 Conceitos avançados para estudar:
   - Regularização (L1, L2, Dropout)
   - Batch Normalization
   - Otimizadores avançados (Adam, RMSprop)
   - Redes Convolucionais (CNNs)
   - Redes Recorrentes (RNNs, LSTMs)
   - Transfer Learning
   - Attention Mechanisms

RECURSOS RECOMENDADOS:

📚 Livros:
   - "Neural Networks and Deep Learning" - Michael Nielsen
   - "Deep Learning" - Goodfellow, Bengio, Courville

🎓 Cursos:
   - Coursera: Deep Learning Specialization (Andrew Ng)
   - Fast.ai: Practical Deep Learning

🌐 Sites:
   - distill.pub: Artigos interativos sobre ML
   - papers with code: Papers + implementações

DICAS FINAIS:

💪 PRATIQUE! A melhor forma de aprender é implementando
🔍 EXPERIMENTE! Teste diferentes configurações
📊 VISUALIZE! Gráficos ajudam muito a entender
📖 LEIA O CÓDIGO! Os arquivos estão bem comentados
❓ QUESTIONE! Sempre pergunte "por quê?"

Lembre-se: Esta é uma implementação DIDÁTICA.
Para projetos reais, use TensorFlow, PyTorch ou Scikit-learn.

Mas entender esses fundamentos tornará você um melhor
cientista de dados / engenheiro de ML!

Boa sorte em sua jornada no mundo da Inteligência Artificial! 🚀
    """)


def main():
    """Função principal do tutorial"""
    print("\n" + "#" * 80)
    print("#" + " " * 78 + "#")
    print("#" + " " * 20 + "TUTORIAL PASSO A PASSO" + " " * 37 + "#")
    print("#" + " " * 15 + "Entendendo Redes Neurais Artificiais" + " " * 27 + "#")
    print("#" + " " * 78 + "#")
    print("#" * 80)
    
    print("""
Este tutorial irá guiá-lo através dos conceitos fundamentais de redes neurais,
com exemplos práticos e visualizações.

ESTRUTURA DO TUTORIAL:
  1. O que é uma Rede Neural?
  2. Funções de Ativação
  3. Forward Propagation
  4. Função de Custo
  5. Backpropagation
  6. Treinamento Completo
  7. Visualização de Resultados
  8. Conclusão e Próximos Passos

INSTRUÇÕES:
  - Leia cada seção com atenção
  - Observe os gráficos gerados
  - Pressione Enter para avançar entre seções
  - Todos os gráficos serão salvos automaticamente

Pronto para começar?
    """)
    
    pausa()
    
    # Executar cada passo
    passo_1_introducao()
    passo_2_funcoes_ativacao()
    passo_3_forward_propagation()
    passo_4_funcao_custo()
    passo_5_backpropagation()
    passo_6_treinamento_completo()
    passo_7_visualizacao()
    passo_8_conclusao()
    
    separador("FIM DO TUTORIAL")
    print("\nObrigado por completar este tutorial!")
    print("Todos os gráficos foram salvos na pasta atual.")
    print("\nArquivos gerados:")
    print("  - tutorial_funcoes_ativacao.png")
    print("  - tutorial_backpropagation.png")
    print("  - tutorial_visualizacao.png")
    print("\n" + "#" * 80 + "\n")


if __name__ == "__main__":
    main()

