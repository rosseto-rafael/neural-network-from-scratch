"""
Exemplo 2: Classificação Binária com Dataset Sintético

Este exemplo demonstra como usar a rede neural para classificar dados
que formam dois círculos concêntricos (problema não-linear).
"""

import numpy as np
import matplotlib.pyplot as plt
from rede_neural import RedeNeural


def criar_dataset_circulos(n_amostras=200, ruido=0.1, random_seed=42):
    """
    Cria um dataset sintético com dois círculos concêntricos
    
    Parâmetros:
    -----------
    n_amostras : int
        Número de amostras por classe
    ruido : float
        Quantidade de ruído nos dados
    random_seed : int
        Seed para reprodutibilidade
    
    Retorna:
    --------
    X : array de shape (n_amostras*2, 2)
        Features (coordenadas x, y)
    y : array de shape (n_amostras*2, 1)
        Labels (0 ou 1)
    """
    np.random.seed(random_seed)
    
    # Círculo interno (classe 0)
    r_interno = np.random.uniform(0, 1, n_amostras)
    theta_interno = np.random.uniform(0, 2*np.pi, n_amostras)
    X_interno = np.column_stack([
        r_interno * np.cos(theta_interno) + np.random.normal(0, ruido, n_amostras),
        r_interno * np.sin(theta_interno) + np.random.normal(0, ruido, n_amostras)
    ])
    y_interno = np.zeros((n_amostras, 1))
    
    # Círculo externo (classe 1)
    r_externo = np.random.uniform(1.5, 2.5, n_amostras)
    theta_externo = np.random.uniform(0, 2*np.pi, n_amostras)
    X_externo = np.column_stack([
        r_externo * np.cos(theta_externo) + np.random.normal(0, ruido, n_amostras),
        r_externo * np.sin(theta_externo) + np.random.normal(0, ruido, n_amostras)
    ])
    y_externo = np.ones((n_amostras, 1))
    
    # Combinar
    X = np.vstack([X_interno, X_externo])
    y = np.vstack([y_interno, y_externo])
    
    # Embaralhar
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    return X, y


def dividir_treino_teste(X, y, proporcao_teste=0.2):
    """
    Divide dados em conjunto de treino e teste
    """
    n = len(X)
    n_teste = int(n * proporcao_teste)
    n_treino = n - n_teste
    
    X_treino = X[:n_treino]
    y_treino = y[:n_treino]
    X_teste = X[n_treino:]
    y_teste = y[n_treino:]
    
    return X_treino, y_treino, X_teste, y_teste


def normalizar_dados(X_treino, X_teste):
    """
    Normaliza os dados para média 0 e desvio padrão 1
    """
    media = np.mean(X_treino, axis=0)
    desvio = np.std(X_treino, axis=0)
    
    X_treino_norm = (X_treino - media) / (desvio + 1e-8)
    X_teste_norm = (X_teste - media) / (desvio + 1e-8)
    
    return X_treino_norm, X_teste_norm


def visualizar_resultados(rede, X_treino, y_treino, X_teste, y_teste):
    """
    Visualiza os resultados do treinamento
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Dados de Treinamento
    ax = axes[0, 0]
    scatter = ax.scatter(X_treino[:, 0], X_treino[:, 1], c=y_treino.ravel(), 
                        cmap='RdYlBu', s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_title('Dados de Treinamento')
    plt.colorbar(scatter, ax=ax, label='Classe')
    
    # 2. Dados de Teste
    ax = axes[0, 1]
    scatter = ax.scatter(X_teste[:, 0], X_teste[:, 1], c=y_teste.ravel(), 
                        cmap='RdYlBu', s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_title('Dados de Teste')
    plt.colorbar(scatter, ax=ax, label='Classe')
    
    # 3. Região de Decisão
    ax = axes[1, 0]
    x_min, x_max = X_treino[:, 0].min() - 0.5, X_treino[:, 0].max() + 0.5
    y_min, y_max = X_treino[:, 1].min() - 0.5, X_treino[:, 1].max() + 0.5
    h = 0.02
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = rede.prever(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    contour = ax.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu', levels=20)
    ax.scatter(X_teste[:, 0], X_teste[:, 1], c=y_teste.ravel(), 
              cmap='RdYlBu', s=50, alpha=0.8, edgecolors='black', linewidth=1)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_title('Região de Decisão (Dados de Teste)')
    plt.colorbar(contour, ax=ax, label='Predição')
    
    # 4. Curvas de Aprendizado
    ax = axes[1, 1]
    ax.plot(rede.historico_erro, label='Erro Treino', linewidth=2)
    if len(rede.historico_erro_validacao) > 0:
        ax.plot(rede.historico_erro_validacao, label='Erro Validação', linewidth=2)
    ax.set_xlabel('Época')
    ax.set_ylabel('Erro Quadrático Médio')
    ax.set_title('Curvas de Aprendizado')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('classificacao_resultados.png', dpi=150, bbox_inches='tight')
    print("Gráfico salvo como 'classificacao_resultados.png'")
    plt.show()


def main():
    print("=" * 80)
    print("EXEMPLO: Classificação Binária - Círculos Concêntricos")
    print("=" * 80)
    
    # Criar dataset
    print("\nGerando dataset sintético...")
    X, y = criar_dataset_circulos(n_amostras=300, ruido=0.15)
    print(f"Dataset criado: {len(X)} amostras, {X.shape[1]} features")
    
    # Dividir em treino e teste
    X_treino, y_treino, X_teste, y_teste = dividir_treino_teste(X, y, proporcao_teste=0.2)
    print(f"Treino: {len(X_treino)} amostras")
    print(f"Teste: {len(X_teste)} amostras")
    
    # Normalizar dados
    X_treino, X_teste = normalizar_dados(X_treino, X_teste)
    print("Dados normalizados (média=0, desvio=1)")
    
    # Criar e configurar rede neural
    print("\n" + "-" * 80)
    print("Configuração da Rede Neural:")
    print("-" * 80)
    print("Arquitetura: [2, 8, 6, 1]")
    print("  - Camada de entrada: 2 neurônios (features x, y)")
    print("  - 1ª Camada oculta: 8 neurônios")
    print("  - 2ª Camada oculta: 6 neurônios")
    print("  - Camada de saída: 1 neurônio (probabilidade da classe)")
    print("Taxa de Aprendizado: 0.1")
    print("Função de Ativação: sigmoid")
    
    rede = RedeNeural(
        arquitetura=[2, 8, 6, 1],
        taxa_aprendizado=0.1,
        funcao_ativacao='sigmoid'
    )
    
    # Treinar
    print("\n" + "-" * 80)
    print("Iniciando Treinamento...")
    print("-" * 80)
    rede.treinar(
        X_treino, y_treino, 
        epocas=2000, 
        verbose=True,
        validacao=(X_teste, y_teste)
    )
    
    # Avaliar
    print("\n" + "-" * 80)
    print("Avaliação dos Resultados:")
    print("-" * 80)
    
    acuracia_treino = rede.acuracia(X_treino, y_treino)
    acuracia_teste = rede.acuracia(X_teste, y_teste)
    
    print(f"Acurácia no conjunto de TREINO: {acuracia_treino:.2f}%")
    print(f"Acurácia no conjunto de TESTE:  {acuracia_teste:.2f}%")
    
    # Erro final
    y_pred_teste = rede.prever(X_teste)
    erro_final = rede.calcular_erro(y_teste, y_pred_teste)
    print(f"Erro Quadrático Médio (Teste): {erro_final:.6f}")
    
    # Visualizar
    print("\n" + "-" * 80)
    print("Gerando visualizações...")
    print("-" * 80)
    visualizar_resultados(rede, X_treino, y_treino, X_teste, y_teste)
    
    # Exemplos de predição
    print("\n" + "-" * 80)
    print("Exemplos de Predições:")
    print("-" * 80)
    print("Feature 1 | Feature 2 | Classe Real | Predição | Probabilidade")
    print("-" * 80)
    for i in range(min(10, len(X_teste))):
        f1, f2 = X_teste[i]
        classe_real = int(y_teste[i][0])
        prob = rede.prever(X_teste[i:i+1])[0][0]
        predicao = int(prob > 0.5)
        print(f"  {f1:6.3f}  |  {f2:6.3f}  |      {classe_real}      |    {predicao}     |    {prob:.4f}")
    
    # Salvar modelo
    rede.salvar_modelo('modelo_classificacao.npz')
    
    print("\n" + "=" * 80)
    print("Treinamento e Avaliação Concluídos!")
    print("=" * 80)


if __name__ == "__main__":
    main()

