"""
Script de Teste de Instalação

Execute este script para verificar se tudo está configurado corretamente.
"""

import sys

def testar_importacoes():
    """Testa se todas as bibliotecas necessárias estão instaladas"""
    print("=" * 60)
    print("TESTE DE INSTALACAO - Rede Neural Didatica")
    print("=" * 60)
    
    print("\n1. Testando importacoes...")
    
    erros = []
    
    # Testar numpy
    try:
        import numpy as np
        print(f"   [OK] NumPy {np.__version__} instalado")
    except ImportError as e:
        print(f"   [ERRO] Erro ao importar NumPy: {e}")
        erros.append("numpy")
    
    # Testar matplotlib
    try:
        import matplotlib
        print(f"   [OK] Matplotlib {matplotlib.__version__} instalado")
    except ImportError as e:
        print(f"   [ERRO] Erro ao importar Matplotlib: {e}")
        erros.append("matplotlib")
    
    # Testar importação do módulo principal
    try:
        from rede_neural import RedeNeural
        print(f"   [OK] Modulo 'rede_neural' importado com sucesso")
    except ImportError as e:
        print(f"   [ERRO] Erro ao importar rede_neural: {e}")
        erros.append("rede_neural")
    
    if erros:
        print("\n[ATENCAO] Alguns modulos nao puderam ser importados:")
        for modulo in erros:
            print(f"   - {modulo}")
        print("\nPara instalar as dependencias, execute:")
        print("   pip install -r requirements.txt")
        return False
    
    print("\n[OK] Todas as importacoes funcionaram!")
    return True


def testar_funcionalidade():
    """Testa funcionalidade básica da rede neural"""
    print("\n2. Testando funcionalidade basica...")
    
    try:
        import numpy as np
        from rede_neural import RedeNeural
        
        # Criar dados de teste simples
        X = np.array([[0, 0], [1, 1]])
        y = np.array([[0], [1]])
        
        # Criar rede
        print("   - Criando rede neural [2, 3, 1]...")
        rede = RedeNeural([2, 3, 1], taxa_aprendizado=0.1, funcao_ativacao='sigmoid')
        
        # Testar forward propagation
        print("   - Testando forward propagation...")
        saida = rede.prever(X)
        assert saida.shape == (2, 1), "Erro: Shape de saida incorreto"
        
        # Testar treinamento
        print("   - Testando treinamento (10 epocas)...")
        rede.treinar(X, y, epocas=10, verbose=False)
        assert len(rede.historico_erro) == 10, "Erro: Historico de erro incorreto"
        
        # Testar acurácia
        print("   - Testando calculo de acuracia...")
        acuracia = rede.acuracia(X, y)
        assert 0 <= acuracia <= 100, "Erro: Acuracia fora do intervalo valido"
        
        print("\n[OK] Todos os testes funcionais passaram!")
        return True
        
    except Exception as e:
        print(f"\n[ERRO] Erro durante teste funcional: {e}")
        import traceback
        traceback.print_exc()
        return False


def testar_exemplos():
    """Verifica se os arquivos de exemplo existem"""
    print("\n3. Verificando arquivos do projeto...")
    
    import os
    
    arquivos_esperados = [
        'rede_neural.py',
        'exemplo_xor.py',
        'exemplo_classificacao.py',
        'exemplo_regressao.py',
        'teste_comparacao.py',
        'tutorial_passo_a_passo.py',
        'requirements.txt',
        'README.md',
        'GUIA_RAPIDO.md'
    ]
    
    arquivos_faltando = []
    
    for arquivo in arquivos_esperados:
        if os.path.exists(arquivo):
            print(f"   [OK] {arquivo}")
        else:
            print(f"   [FALTA] {arquivo} (nao encontrado)")
            arquivos_faltando.append(arquivo)
    
    if arquivos_faltando:
        print(f"\n[ATENCAO] {len(arquivos_faltando)} arquivo(s) faltando")
        return False
    
    print("\n[OK] Todos os arquivos estao presentes!")
    return True


def mostrar_proximos_passos():
    """Mostra informações sobre como prosseguir"""
    print("\n" + "=" * 60)
    print("PROXIMOS PASSOS")
    print("=" * 60)
    
    print("""
Agora voce pode:

1. Ler a documentacao:
   - README.md (documentacao completa)
   - GUIA_RAPIDO.md (guia pratico)

2. Executar o tutorial interativo:
   python tutorial_passo_a_passo.py

3. Executar os exemplos:
   python exemplo_xor.py
   python exemplo_classificacao.py
   python exemplo_regressao.py

4. Comparar configuracoes:
   python teste_comparacao.py

5. Criar seu proprio modelo:
   - Use 'rede_neural.py' como base
   - Consulte os exemplos para referencia

Boa sorte em seus estudos!
    """)


def main():
    """Função principal"""
    print()
    
    # Executar testes
    teste1 = testar_importacoes()
    
    if teste1:
        teste2 = testar_funcionalidade()
        teste3 = testar_exemplos()
        
        print("\n" + "=" * 60)
        print("RESULTADO DOS TESTES")
        print("=" * 60)
        
        if teste1 and teste2 and teste3:
            print("\n[SUCESSO] Tudo esta configurado corretamente!")
            mostrar_proximos_passos()
        else:
            print("\n[ATENCAO] Alguns testes falharam. Verifique os erros acima.")
    else:
        print("\n" + "=" * 60)
        print("[FALHA] Instale as dependencias primeiro")
        print("=" * 60)
        print("\nExecute: pip install -r requirements.txt")
    
    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()

