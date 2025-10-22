"""
Exemplo 3: Regressão - Aproximação de Função

Este exemplo demonstra como usar a rede neural para aproximar uma função
não-linear (regressão). Vamos tentar aproximar a função: f(x) = sin(x) + 0.5*sin(2x)
"""

import numpy as np
import matplotlib.pyplot as plt
from rede_neural import RedeNeural


def funcao_alvo(x):
    """
    Função que queremos aproximar
    Uma combinação de senos que cria um padrão interessante
    """
    return np.sin(x) + 0.5 * np.sin(2 * x)


def criar_dataset_regressao(n_amostras=200, ruido=0.1, x_min=0, x_max=4*np.pi):
    """
    Cria dataset para problema de regressão
    
    Parâmetros:
    -----------
    n_amostras : int
        Número de pontos
    ruido : float
        Desvio padrão do ruído gaussiano
    x_min, x_max : float
        Intervalo de x
    
    Retorna:
    --------
    X : array de shape (n_amostras, 1)
        Valores de entrada
    y : array de shape (n_amostras, 1)
        Valores de saída
    """
    # Gerar pontos de x uniformemente distribuídos
    X = np.linspace(x_min, x_max, n_amostras).reshape(-1, 1)
    
    # Calcular y = f(x) + ruído
    y = funcao_alvo(X) + np.random.normal(0, ruido, (n_amostras, 1))
    
    return X, y


def visualizar_regressao(rede, X_treino, y_treino, X_teste, y_teste):
    """
    Visualiza os resultados da regressão
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Gerar pontos para linha suave de predição
    X_plot = np.linspace(X_treino.min(), X_treino.max(), 500).reshape(-1, 1)
    y_plot_real = funcao_alvo(X_plot)
    y_plot_pred = rede.prever(X_plot)
    
    # 1. Dados de Treinamento
    ax = axes[0, 0]
    ax.scatter(X_treino, y_treino, alpha=0.5, s=30, label='Dados de Treino', color='blue')
    ax.plot(X_plot, y_plot_pred, 'r-', linewidth=2, label='Predição da Rede')
    ax.plot(X_plot, y_plot_real, 'g--', linewidth=2, alpha=0.7, label='Função Real')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Conjunto de Treinamento')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Dados de Teste
    ax = axes[0, 1]
    ax.scatter(X_teste, y_teste, alpha=0.5, s=30, label='Dados de Teste', color='orange')
    ax.plot(X_plot, y_plot_pred, 'r-', linewidth=2, label='Predição da Rede')
    ax.plot(X_plot, y_plot_real, 'g--', linewidth=2, alpha=0.7, label='Função Real')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Conjunto de Teste')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Comparação Predição vs Real (Teste)
    ax = axes[1, 0]
    y_pred_teste = rede.prever(X_teste)
    ax.scatter(y_teste, y_pred_teste, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Linha de predição perfeita
    y_min, y_max = y_teste.min(), y_teste.max()
    ax.plot([y_min, y_max], [y_min, y_max], 'r--', linewidth=2, label='Predição Perfeita')
    
    ax.set_xlabel('Valor Real')
    ax.set_ylabel('Valor Predito')
    ax.set_title('Predição vs Real (Teste)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Calcular R²
    ss_res = np.sum((y_teste - y_pred_teste) ** 2)
    ss_tot = np.sum((y_teste - np.mean(y_teste)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    ax.text(0.05, 0.95, f'R² = {r2:.4f}', 
            transform=ax.transAxes, fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 4. Curva de Aprendizado
    ax = axes[1, 1]
    ax.plot(rede.historico_erro, label='Erro Treino', linewidth=2)
    if len(rede.historico_erro_validacao) > 0:
        ax.plot(rede.historico_erro_validacao, label='Erro Teste', linewidth=2)
    ax.set_xlabel('Época')
    ax.set_ylabel('Erro Quadrático Médio')
    ax.set_title('Curva de Aprendizado')
    ax.set_yscale('log')  # Escala logarítmica para melhor visualização
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig('regressao_resultados.png', dpi=150, bbox_inches='tight')
    print("Gráfico salvo como 'regressao_resultados.png'")
    plt.show()


def calcular_metricas(y_real, y_pred):
    """
    Calcula métricas de avaliação para regressão
    """
    # MSE - Erro Quadrático Médio
    mse = np.mean((y_real - y_pred) ** 2)
    
    # RMSE - Raiz do Erro Quadrático Médio
    rmse = np.sqrt(mse)
    
    # MAE - Erro Absoluto Médio
    mae = np.mean(np.abs(y_real - y_pred))
    
    # R² - Coeficiente de Determinação
    ss_res = np.sum((y_real - y_pred) ** 2)
    ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2}


def main():
    print("=" * 80)
    print("EXEMPLO: Regressão - Aproximação de Função")
    print("=" * 80)
    print(f"\nFunção Alvo: f(x) = sin(x) + 0.5 * sin(2x)")
    
    # Criar datasets
    print("\nGerando datasets...")
    X_treino, y_treino = criar_dataset_regressao(n_amostras=150, ruido=0.15, 
                                                  x_min=0, x_max=4*np.pi)
    X_teste, y_teste = criar_dataset_regressao(n_amostras=50, ruido=0.15, 
                                                x_min=0, x_max=4*np.pi)
    
    print(f"Treino: {len(X_treino)} amostras")
    print(f"Teste: {len(X_teste)} amostras")
    
    # Normalizar dados
    X_mean = np.mean(X_treino)
    X_std = np.std(X_treino)
    y_mean = np.mean(y_treino)
    y_std = np.std(y_treino)
    
    X_treino_norm = (X_treino - X_mean) / X_std
    X_teste_norm = (X_teste - X_mean) / X_std
    y_treino_norm = (y_treino - y_mean) / y_std
    y_teste_norm = (y_teste - y_mean) / y_std
    
    print("Dados normalizados")
    
    # Criar rede neural
    print("\n" + "-" * 80)
    print("Configuração da Rede Neural:")
    print("-" * 80)
    print("Arquitetura: [1, 16, 16, 1]")
    print("  - Camada de entrada: 1 neurônio (x)")
    print("  - 1ª Camada oculta: 16 neurônios")
    print("  - 2ª Camada oculta: 16 neurônios")
    print("  - Camada de saída: 1 neurônio (y predito)")
    print("Taxa de Aprendizado: 0.05")
    print("Função de Ativação: tanh")
    
    rede = RedeNeural(
        arquitetura=[1, 16, 16, 1],
        taxa_aprendizado=0.05,
        funcao_ativacao='tanh'
    )
    
    # Treinar
    print("\n" + "-" * 80)
    print("Iniciando Treinamento...")
    print("-" * 80)
    rede.treinar(
        X_treino_norm, y_treino_norm,
        epocas=3000,
        verbose=True,
        validacao=(X_teste_norm, y_teste_norm)
    )
    
    # Fazer predições (desnormalizar)
    y_pred_treino_norm = rede.prever(X_treino_norm)
    y_pred_teste_norm = rede.prever(X_teste_norm)
    
    y_pred_treino = y_pred_treino_norm * y_std + y_mean
    y_pred_teste = y_pred_teste_norm * y_std + y_mean
    
    # Avaliar
    print("\n" + "-" * 80)
    print("Métricas de Avaliação:")
    print("-" * 80)
    
    metricas_treino = calcular_metricas(y_treino, y_pred_treino)
    metricas_teste = calcular_metricas(y_teste, y_pred_teste)
    
    print("\nConjunto de TREINO:")
    print(f"  MSE  (Erro Quadrático Médio):     {metricas_treino['MSE']:.6f}")
    print(f"  RMSE (Raiz do MSE):               {metricas_treino['RMSE']:.6f}")
    print(f"  MAE  (Erro Absoluto Médio):       {metricas_treino['MAE']:.6f}")
    print(f"  R²   (Coeficiente Determinação):  {metricas_treino['R2']:.6f}")
    
    print("\nConjunto de TESTE:")
    print(f"  MSE  (Erro Quadrático Médio):     {metricas_teste['MSE']:.6f}")
    print(f"  RMSE (Raiz do MSE):               {metricas_teste['RMSE']:.6f}")
    print(f"  MAE  (Erro Absoluto Médio):       {metricas_teste['MAE']:.6f}")
    print(f"  R²   (Coeficiente Determinação):  {metricas_teste['R2']:.6f}")
    
    # Exemplos de predições
    print("\n" + "-" * 80)
    print("Exemplos de Predições (Teste):")
    print("-" * 80)
    print("    x    | Valor Real | Predição |   Erro")
    print("-" * 80)
    for i in range(min(15, len(X_teste))):
        x_val = X_teste[i][0]
        real = y_teste[i][0]
        pred = y_pred_teste[i][0]
        erro = abs(real - pred)
        print(f"  {x_val:6.3f} |   {real:6.3f}   |  {pred:6.3f}  | {erro:6.4f}")
    
    # Visualizar (precisa criar uma versão desnormalizada da rede para plotar)
    print("\n" + "-" * 80)
    print("Gerando visualizações...")
    print("-" * 80)
    
    # Criar wrapper para predição desnormalizada
    class RedeWrapper:
        def __init__(self, rede, X_mean, X_std, y_mean, y_std):
            self.rede = rede
            self.X_mean = X_mean
            self.X_std = X_std
            self.y_mean = y_mean
            self.y_std = y_std
            self.historico_erro = rede.historico_erro
            self.historico_erro_validacao = rede.historico_erro_validacao
        
        def prever(self, X):
            X_norm = (X - self.X_mean) / self.X_std
            y_norm = self.rede.prever(X_norm)
            return y_norm * self.y_std + self.y_mean
    
    rede_wrapper = RedeWrapper(rede, X_mean, X_std, y_mean, y_std)
    visualizar_regressao(rede_wrapper, X_treino, y_treino, X_teste, y_teste)
    
    # Salvar modelo
    rede.salvar_modelo('modelo_regressao.npz')
    
    print("\n" + "=" * 80)
    print("Treinamento e Avaliação Concluídos!")
    print("=" * 80)


if __name__ == "__main__":
    main()

