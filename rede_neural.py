"""
Implementação Didática de uma Rede Neural Artificial
Disciplina: Inteligência Artificial

Esta implementação demonstra os conceitos fundamentais de redes neurais:
- Forward Propagation (Propagação para Frente)
- Backward Propagation (Retropropagação)
- Funções de Ativação
- Treinamento com Gradiente Descendente
"""

import numpy as np


class RedeNeural:
    """
    Classe que implementa uma Rede Neural Feedforward (Multicamadas)
    
    Parâmetros:
    -----------
    arquitetura : list
        Lista com o número de neurônios em cada camada
        Exemplo: [2, 4, 3, 1] = 2 entradas, 2 camadas ocultas (4 e 3 neurônios), 1 saída
    taxa_aprendizado : float
        Taxa de aprendizado para o gradiente descendente (learning rate)
    funcao_ativacao : str
        Função de ativação a ser usada ('sigmoid', 'tanh', 'relu')
    """
    
    def __init__(self, arquitetura, taxa_aprendizado=0.01, funcao_ativacao='sigmoid'):
        self.arquitetura = arquitetura
        self.taxa_aprendizado = taxa_aprendizado
        self.num_camadas = len(arquitetura)
        self.funcao_ativacao_nome = funcao_ativacao
        
        # Inicializar pesos e bias aleatoriamente
        self.pesos = []
        self.bias = []
        
        # Para cada par de camadas consecutivas
        for i in range(self.num_camadas - 1):
            # Inicialização de Xavier/Glorot (melhor convergência)
            limite = np.sqrt(6 / (arquitetura[i] + arquitetura[i+1]))
            
            # Pesos entre camada i e camada i+1
            w = np.random.uniform(-limite, limite, (arquitetura[i], arquitetura[i+1]))
            self.pesos.append(w)
            
            # Bias para camada i+1
            b = np.zeros((1, arquitetura[i+1]))
            self.bias.append(b)
        
        # Histórico de erros para acompanhamento do treinamento
        self.historico_erro = []
    
    def funcao_ativacao(self, z):
        """
        Aplica a função de ativação escolhida
        
        Parâmetros:
        -----------
        z : array
            Valores de entrada (pré-ativação)
        
        Retorna:
        --------
        array : valores após aplicar função de ativação
        """
        if self.funcao_ativacao_nome == 'sigmoid':
            # Sigmoid: f(x) = 1 / (1 + e^(-x))
            # Mapeia valores para o intervalo (0, 1)
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        
        elif self.funcao_ativacao_nome == 'tanh':
            # Tangente Hiperbólica: f(x) = (e^x - e^(-x)) / (e^x + e^(-x))
            # Mapeia valores para o intervalo (-1, 1)
            return np.tanh(z)
        
        elif self.funcao_ativacao_nome == 'relu':
            # ReLU (Rectified Linear Unit): f(x) = max(0, x)
            # Mantém valores positivos, zera negativos
            return np.maximum(0, z)
        
        else:
            raise ValueError(f"Função de ativação '{self.funcao_ativacao_nome}' não reconhecida")
    
    def derivada_ativacao(self, z):
        """
        Calcula a derivada da função de ativação
        Necessária para o backpropagation
        
        Parâmetros:
        -----------
        z : array
            Valores após aplicar a função de ativação
        
        Retorna:
        --------
        array : derivada da função de ativação
        """
        if self.funcao_ativacao_nome == 'sigmoid':
            # Derivada sigmoid: f'(x) = f(x) * (1 - f(x))
            return z * (1 - z)
        
        elif self.funcao_ativacao_nome == 'tanh':
            # Derivada tanh: f'(x) = 1 - f(x)^2
            return 1 - z**2
        
        elif self.funcao_ativacao_nome == 'relu':
            # Derivada ReLU: f'(x) = 1 se x > 0, senão 0
            return (z > 0).astype(float)
        
        else:
            raise ValueError(f"Função de ativação '{self.funcao_ativacao_nome}' não reconhecida")
    
    def forward_propagation(self, X):
        """
        Forward Propagation - Propagação para Frente
        
        Calcula a saída da rede neural dado um conjunto de entradas.
        Armazena os valores de ativação de cada camada para uso no backpropagation.
        
        Parâmetros:
        -----------
        X : array de shape (n_amostras, n_features)
            Dados de entrada
        
        Retorna:
        --------
        array : saída da rede neural
        """
        # Armazenar ativações de cada camada
        self.ativacoes = [X]
        
        # Propagar para frente camada por camada
        ativacao_atual = X
        
        for i in range(self.num_camadas - 1):
            # z = X * W + b (combinação linear)
            z = np.dot(ativacao_atual, self.pesos[i]) + self.bias[i]
            
            # a = f(z) (aplicar função de ativação)
            ativacao_atual = self.funcao_ativacao(z)
            
            # Armazenar para usar no backpropagation
            self.ativacoes.append(ativacao_atual)
        
        return ativacao_atual
    
    def backward_propagation(self, X, y):
        """
        Backward Propagation - Retropropagação do Erro
        
        Calcula os gradientes do erro em relação aos pesos e bias,
        e atualiza os parâmetros da rede usando gradiente descendente.
        
        Parâmetros:
        -----------
        X : array de shape (n_amostras, n_features)
            Dados de entrada
        y : array de shape (n_amostras, n_outputs)
            Valores alvo (esperados)
        """
        m = X.shape[0]  # número de amostras
        
        # Calcular o erro na camada de saída
        # delta = (y_predito - y_real) * f'(z)
        saida = self.ativacoes[-1]
        delta = (saida - y) * self.derivada_ativacao(saida)
        
        # Propagar o erro para trás
        deltas = [delta]
        
        # Para cada camada (da penúltima até a primeira)
        for i in range(self.num_camadas - 2, 0, -1):
            # Propagar erro para camada anterior
            # delta_i = delta_(i+1) * W_(i+1)^T * f'(a_i)
            delta = np.dot(delta, self.pesos[i].T) * self.derivada_ativacao(self.ativacoes[i])
            deltas.append(delta)
        
        # Inverter ordem dos deltas
        deltas.reverse()
        
        # Atualizar pesos e bias usando gradiente descendente
        for i in range(self.num_camadas - 1):
            # Gradiente dos pesos: dW = (1/m) * a_(i-1)^T * delta_i
            gradiente_pesos = np.dot(self.ativacoes[i].T, deltas[i]) / m
            
            # Gradiente do bias: db = (1/m) * sum(delta_i)
            gradiente_bias = np.sum(deltas[i], axis=0, keepdims=True) / m
            
            # Atualizar parâmetros: W = W - learning_rate * dW
            self.pesos[i] -= self.taxa_aprendizado * gradiente_pesos
            self.bias[i] -= self.taxa_aprendizado * gradiente_bias
    
    def calcular_erro(self, y_real, y_predito):
        """
        Calcula o Erro Quadrático Médio (Mean Squared Error - MSE)
        
        Parâmetros:
        -----------
        y_real : array
            Valores reais/esperados
        y_predito : array
            Valores preditos pela rede
        
        Retorna:
        --------
        float : erro quadrático médio
        """
        return np.mean((y_real - y_predito) ** 2)
    
    def treinar(self, X, y, epocas=1000, verbose=True, validacao=None):
        """
        Treina a rede neural usando os dados fornecidos
        
        Parâmetros:
        -----------
        X : array de shape (n_amostras, n_features)
            Dados de treinamento
        y : array de shape (n_amostras, n_outputs)
            Labels/alvos de treinamento
        epocas : int
            Número de épocas de treinamento
        verbose : bool
            Se True, imprime progresso do treinamento
        validacao : tuple (X_val, y_val) ou None
            Dados de validação opcionais
        """
        self.historico_erro = []
        self.historico_erro_validacao = []
        
        for epoca in range(epocas):
            # Forward propagation
            saida = self.forward_propagation(X)
            
            # Calcular erro
            erro = self.calcular_erro(y, saida)
            self.historico_erro.append(erro)
            
            # Backward propagation
            self.backward_propagation(X, y)
            
            # Calcular erro de validação se fornecido
            if validacao is not None:
                X_val, y_val = validacao
                saida_val = self.prever(X_val)
                erro_val = self.calcular_erro(y_val, saida_val)
                self.historico_erro_validacao.append(erro_val)
            
            # Imprimir progresso
            if verbose and (epoca % (epocas // 10) == 0 or epoca == epocas - 1):
                if validacao is not None:
                    print(f"Época {epoca}/{epocas} - Erro Treino: {erro:.6f} - Erro Validação: {erro_val:.6f}")
                else:
                    print(f"Época {epoca}/{epocas} - Erro: {erro:.6f}")
    
    def prever(self, X):
        """
        Faz predições para novos dados
        
        Parâmetros:
        -----------
        X : array de shape (n_amostras, n_features)
            Dados de entrada
        
        Retorna:
        --------
        array : predições da rede neural
        """
        return self.forward_propagation(X)
    
    def acuracia(self, X, y, limiar=0.5):
        """
        Calcula a acurácia para problemas de classificação binária
        
        Parâmetros:
        -----------
        X : array
            Dados de entrada
        y : array
            Labels verdadeiros
        limiar : float
            Limiar para classificação (default: 0.5)
        
        Retorna:
        --------
        float : acurácia (porcentagem de acertos)
        """
        predicoes = self.prever(X)
        predicoes_binarias = (predicoes > limiar).astype(int)
        y_binario = (y > limiar).astype(int)
        return np.mean(predicoes_binarias == y_binario) * 100
    
    def salvar_modelo(self, caminho):
        """
        Salva os parâmetros do modelo treinado
        
        Parâmetros:
        -----------
        caminho : str
            Caminho do arquivo para salvar
        """
        np.savez(caminho, 
                 pesos=self.pesos, 
                 bias=self.bias,
                 arquitetura=self.arquitetura,
                 funcao_ativacao=self.funcao_ativacao_nome)
        print(f"Modelo salvo em: {caminho}")
    
    def carregar_modelo(self, caminho):
        """
        Carrega os parâmetros de um modelo salvo
        
        Parâmetros:
        -----------
        caminho : str
            Caminho do arquivo do modelo
        """
        dados = np.load(caminho, allow_pickle=True)
        self.pesos = list(dados['pesos'])
        self.bias = list(dados['bias'])
        self.arquitetura = list(dados['arquitetura'])
        self.funcao_ativacao_nome = str(dados['funcao_ativacao'])
        print(f"Modelo carregado de: {caminho}")

