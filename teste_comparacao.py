"""
Script de Teste e Comparação de Funções de Ativação

Este script compara o desempenho de diferentes funções de ativação
no problema XOR para demonstrar como a escolha da função afeta o aprendizado.
"""

import numpy as np
import matplotlib.pyplot as plt
from rede_neural import RedeNeural


def testar_funcao_ativacao(funcao, X, y, epocas=3000):
    """
    Testa uma função de ativação específica no problema XOR
    """
    print(f"\nTestando função: {funcao.upper()}")
    print("-" * 50)
    
    rede = RedeNeural(
        arquitetura=[2, 4, 1],
        taxa_aprendizado=0.5,
        funcao_ativacao=funcao
    )
    
    rede.treinar(X, y, epocas=epocas, verbose=False)
    
    # Avaliar
    predicoes = rede.prever(X)
    acuracia = rede.acuracia(X, y)
    erro_final = rede.historico_erro[-1]
    
    print(f"Erro final: {erro_final:.6f}")
    print(f"Acurácia: {acuracia:.2f}%")
    print("\nPredições:")
    for i in range(len(X)):
        print(f"  {X[i]} -> Real: {y[i][0]}, Predito: {predicoes[i][0]:.4f}")
    
    return rede


def comparar_taxas_aprendizado(X, y):
    """
    Compara diferentes taxas de aprendizado
    """
    print("\n" + "=" * 70)
    print("COMPARAÇÃO: Diferentes Taxas de Aprendizado")
    print("=" * 70)
    
    taxas = [0.01, 0.1, 0.5, 1.0]
    redes = []
    
    plt.figure(figsize=(12, 4))
    
    for taxa in taxas:
        print(f"\nTaxa de aprendizado: {taxa}")
        rede = RedeNeural(
            arquitetura=[2, 4, 1],
            taxa_aprendizado=taxa,
            funcao_ativacao='sigmoid'
        )
        rede.treinar(X, y, epocas=2000, verbose=False)
        redes.append(rede)
        
        acuracia = rede.acuracia(X, y)
        print(f"  Acurácia: {acuracia:.2f}%")
        print(f"  Erro final: {rede.historico_erro[-1]:.6f}")
    
    # Plotar comparação
    plt.subplot(1, 2, 1)
    for i, taxa in enumerate(taxas):
        plt.plot(redes[i].historico_erro, label=f'α = {taxa}', linewidth=2)
    plt.xlabel('Época')
    plt.ylabel('Erro')
    plt.title('Comparação de Taxas de Aprendizado')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Plotar últimas 500 épocas para ver convergência
    plt.subplot(1, 2, 2)
    for i, taxa in enumerate(taxas):
        plt.plot(redes[i].historico_erro[-500:], label=f'α = {taxa}', linewidth=2)
    plt.xlabel('Época (últimas 500)')
    plt.ylabel('Erro')
    plt.title('Convergência Final')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comparacao_learning_rate.png', dpi=150, bbox_inches='tight')
    print("\nGráfico salvo como 'comparacao_learning_rate.png'")
    plt.show()


def comparar_arquiteturas(X, y):
    """
    Compara diferentes arquiteturas de rede
    """
    print("\n" + "=" * 70)
    print("COMPARAÇÃO: Diferentes Arquiteturas")
    print("=" * 70)
    
    arquiteturas = [
        [2, 2, 1],
        [2, 4, 1],
        [2, 8, 1],
        [2, 4, 4, 1],
    ]
    
    nomes = [
        "Pequena (2-2-1)",
        "Média (2-4-1)",
        "Grande (2-8-1)",
        "Profunda (2-4-4-1)"
    ]
    
    redes = []
    
    plt.figure(figsize=(12, 4))
    
    for arq, nome in zip(arquiteturas, nomes):
        print(f"\nArquitetura: {nome}")
        print(f"  Camadas: {arq}")
        
        rede = RedeNeural(
            arquitetura=arq,
            taxa_aprendizado=0.5,
            funcao_ativacao='sigmoid'
        )
        
        rede.treinar(X, y, epocas=3000, verbose=False)
        redes.append(rede)
        
        acuracia = rede.acuracia(X, y)
        erro_final = rede.historico_erro[-1]
        
        # Contar parâmetros
        num_pesos = sum(w.size for w in rede.pesos)
        num_bias = sum(b.size for b in rede.bias)
        total_params = num_pesos + num_bias
        
        print(f"  Parâmetros totais: {total_params}")
        print(f"  Acurácia: {acuracia:.2f}%")
        print(f"  Erro final: {erro_final:.6f}")
    
    # Plotar comparação
    plt.subplot(1, 2, 1)
    for i, nome in enumerate(nomes):
        plt.plot(redes[i].historico_erro, label=nome, linewidth=2)
    plt.xlabel('Época')
    plt.ylabel('Erro')
    plt.title('Comparação de Arquiteturas')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Gráfico de barras - acurácia
    plt.subplot(1, 2, 2)
    acuracias = [rede.acuracia(X, y) for rede in redes]
    plt.bar(range(len(nomes)), acuracias, color=['skyblue', 'lightgreen', 'salmon', 'gold'])
    plt.xticks(range(len(nomes)), nomes, rotation=15, ha='right')
    plt.ylabel('Acurácia (%)')
    plt.title('Acurácia por Arquitetura')
    plt.ylim([0, 105])
    plt.grid(True, alpha=0.3, axis='y')
    
    for i, acc in enumerate(acuracias):
        plt.text(i, acc + 1, f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('comparacao_arquiteturas.png', dpi=150, bbox_inches='tight')
    print("\nGráfico salvo como 'comparacao_arquiteturas.png'")
    plt.show()


def visualizar_funcoes_ativacao():
    """
    Visualiza as diferentes funções de ativação e suas derivadas
    """
    print("\n" + "=" * 70)
    print("VISUALIZAÇÃO: Funções de Ativação")
    print("=" * 70)
    
    x = np.linspace(-5, 5, 1000).reshape(-1, 1)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    funcoes = ['sigmoid', 'tanh', 'relu']
    
    for idx, funcao in enumerate(funcoes):
        rede = RedeNeural([1, 1], funcao_ativacao=funcao)
        
        # Função de ativação
        y = rede.funcao_ativacao(x)
        ax = axes[0, idx]
        ax.plot(x, y, linewidth=2, color='blue')
        ax.set_xlabel('x')
        ax.set_ylabel('f(x)')
        ax.set_title(f'{funcao.upper()}')
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.axvline(0, color='black', linewidth=0.5)
        
        # Derivada
        dy = rede.derivada_ativacao(y)
        ax = axes[1, idx]
        ax.plot(x, dy, linewidth=2, color='red')
        ax.set_xlabel('x')
        ax.set_ylabel("f'(x)")
        ax.set_title(f'Derivada de {funcao.upper()}')
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.axvline(0, color='black', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('funcoes_ativacao.png', dpi=150, bbox_inches='tight')
    print("Gráfico salvo como 'funcoes_ativacao.png'")
    plt.show()


def main():
    print("=" * 70)
    print("TESTES E COMPARAÇÕES - Rede Neural Didática")
    print("=" * 70)
    
    # Dados XOR
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    # 1. Visualizar funções de ativação
    visualizar_funcoes_ativacao()
    
    # 2. Testar diferentes funções de ativação
    print("\n" + "=" * 70)
    print("COMPARAÇÃO: Diferentes Funções de Ativação")
    print("=" * 70)
    
    funcoes = ['sigmoid', 'tanh', 'relu']
    redes = {}
    
    for funcao in funcoes:
        redes[funcao] = testar_funcao_ativacao(funcao, X, y, epocas=3000)
    
    # Plotar comparação de funções de ativação
    plt.figure(figsize=(10, 5))
    for funcao in funcoes:
        plt.plot(redes[funcao].historico_erro, label=funcao.upper(), linewidth=2)
    plt.xlabel('Época')
    plt.ylabel('Erro')
    plt.title('Comparação de Funções de Ativação (XOR)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('comparacao_funcoes_ativacao.png', dpi=150, bbox_inches='tight')
    print("\nGráfico salvo como 'comparacao_funcoes_ativacao.png'")
    plt.show()
    
    # 3. Comparar taxas de aprendizado
    comparar_taxas_aprendizado(X, y)
    
    # 4. Comparar arquiteturas
    comparar_arquiteturas(X, y)
    
    print("\n" + "=" * 70)
    print("RESUMO DAS OBSERVAÇÕES")
    print("=" * 70)
    print("""
1. FUNÇÕES DE ATIVAÇÃO:
   - Sigmoid: Boa para classificação binária, mas pode sofrer de vanishing gradient
   - Tanh: Similar ao sigmoid mas centralizado em zero (média 0)
   - ReLU: Mais eficiente para redes profundas, mas pode 'morrer' em valores negativos

2. TAXA DE APRENDIZADO:
   - Muito baixa: Convergência lenta
   - Adequada: Convergência suave e estável
   - Muito alta: Instabilidade, pode divergir

3. ARQUITETURA:
   - Redes muito pequenas: Podem não ter capacidade suficiente (underfitting)
   - Redes adequadas: Aprendem bem sem overfitting
   - Redes muito grandes: Risco de overfitting, mais parâmetros para otimizar

4. DICAS:
   - Comece simples e aumente a complexidade gradualmente
   - Use validação cruzada para escolher hiperparâmetros
   - Normalize os dados antes do treinamento
   - Monitore tanto erro de treino quanto de teste
    """)
    
    print("=" * 70)
    print("Testes Concluídos!")
    print("=" * 70)


if __name__ == "__main__":
    main()

