"""
Exemplo 1: Problema XOR (OU Exclusivo)

O XOR é um problema clássico que não pode ser resolvido por um único perceptron
(não é linearmente separável), mas pode ser resolvido por uma rede neural com
camadas ocultas.

Tabela Verdade XOR:
Input 1 | Input 2 | Output
   0    |    0    |   0
   0    |    1    |   1
   1    |    0    |   1
   1    |    1    |   0
"""

import numpy as np
import matplotlib.pyplot as plt
from rede_neural import RedeNeural


def visualizar_decisao_boundary(rede, X, y):
    """
    Visualiza a região de decisão da rede neural
    """
    # Criar grid de pontos
    x_min, x_max = -0.5, 1.5
    y_min, y_max = -0.5, 1.5
    h = 0.01
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Fazer predições para todos os pontos do grid
    Z = rede.prever(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plotar
    plt.figure(figsize=(10, 4))
    
    # Subplot 1: Boundary de decisão
    plt.subplot(1, 2, 1)
    plt.contourf(xx, yy, Z, alpha=0.8, cmap='RdYlBu')
    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), s=200, 
                edgecolors='black', linewidth=2, cmap='RdYlBu')
    plt.xlabel('Input 1')
    plt.ylabel('Input 2')
    plt.title('Região de Decisão XOR')
    plt.colorbar(label='Saída da Rede')
    
    # Subplot 2: Curva de erro
    plt.subplot(1, 2, 2)
    plt.plot(rede.historico_erro, linewidth=2)
    plt.xlabel('Época')
    plt.ylabel('Erro Quadrático Médio')
    plt.title('Evolução do Erro durante o Treinamento')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('xor_resultados.png', dpi=150, bbox_inches='tight')
    print("Gráfico salvo como 'xor_resultados.png'")
    plt.show()


def main():
    print("=" * 60)
    print("EXEMPLO: Problema XOR")
    print("=" * 60)
    
    # Preparar dados do XOR
    # Entradas: todas as combinações possíveis de 0 e 1
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    
    # Saídas esperadas para XOR
    y = np.array([[0],
                  [1],
                  [1],
                  [0]])
    
    print("\nDados de Treinamento:")
    print("Entradas:")
    print(X)
    print("\nSaídas Esperadas:")
    print(y.T)
    
    # Criar rede neural
    # Arquitetura: 2 neurônios de entrada, 4 na camada oculta, 1 de saída
    print("\n" + "-" * 60)
    print("Configuração da Rede Neural:")
    print("-" * 60)
    print("Arquitetura: [2, 4, 1]")
    print("  - Camada de entrada: 2 neurônios")
    print("  - Camada oculta: 4 neurônios")
    print("  - Camada de saída: 1 neurônio")
    print("Taxa de Aprendizado: 0.5")
    print("Função de Ativação: sigmoid")
    
    rede = RedeNeural(
        arquitetura=[2, 4, 1],
        taxa_aprendizado=0.5,
        funcao_ativacao='sigmoid'
    )
    
    # Treinar a rede
    print("\n" + "-" * 60)
    print("Iniciando Treinamento...")
    print("-" * 60)
    rede.treinar(X, y, epocas=5000, verbose=True)
    
    # Fazer predições
    print("\n" + "-" * 60)
    print("Resultados das Predições:")
    print("-" * 60)
    predicoes = rede.prever(X)
    
    print("\nEntradas | Saída Esperada | Saída da Rede | Erro")
    print("-" * 60)
    for i in range(len(X)):
        entrada = X[i]
        esperado = y[i][0]
        predito = predicoes[i][0]
        erro = abs(esperado - predito)
        print(f"  {entrada}  |      {esperado:.0f}        |    {predito:.4f}     | {erro:.4f}")
    
    # Calcular acurácia
    acuracia = rede.acuracia(X, y, limiar=0.5)
    print(f"\nAcurácia: {acuracia:.2f}%")
    
    # Visualizar resultados
    print("\n" + "-" * 60)
    print("Gerando visualizações...")
    print("-" * 60)
    visualizar_decisao_boundary(rede, X, y)
    
    # Salvar modelo
    rede.salvar_modelo('modelo_xor.npz')
    
    print("\n" + "=" * 60)
    print("Treinamento Concluído!")
    print("=" * 60)


if __name__ == "__main__":
    main()

