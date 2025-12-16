import pandas as pd
import pickle
from sklearn.preprocessing import MinMaxScaler

def carregar_modelo():
    """Carrega o modelo e o scaler salvos."""
    with open('modelo_randomforest.pkl', 'rb') as f:
        modelo = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return modelo, scaler

def preditor(dados):
    """
    Faz predição de classe de desconto para novos dados.
    
    Variáveis utilizadas (após exclusão):
    - id_regiao
    - dolar
    - faixa_faturamento_anual
    - faixa_idade_empresa
    - faixa_n_lojas
    - faixa_n_funcionarios
    - faixa_capital_social
    - faixa_total_produtos
    
    Variáveis excluídas:
    - tempo_desde_ultima_compra
    - id_cnae
    - selic
    - ipca
    - nivel_atividade
    - faixa_percentual_faturamento
    - porte
    - mes
    - faixa_quantidade
    """
    modelo, scaler = carregar_modelo()

    # Ordem correta das features (após exclusão)
    colunas = [
        'id_regiao',
        'dolar',
        'faixa_faturamento_anual',
        'faixa_idade_empresa',
        'faixa_n_lojas',
        'faixa_n_funcionarios',
        'faixa_capital_social',
        'faixa_total_produtos'
    ]

    # Criar DataFrame com os dados
    df = pd.DataFrame([dados], columns=colunas)

    # Normalizar os dados
    dados_scaled = scaler.transform(df)

    # Fazer a predição
    classe = modelo.predict(dados_scaled)[0]
    probabilidades = modelo.predict_proba(dados_scaled)[0]

    return classe, probabilidades


if __name__ == "__main__":
    # Exemplo de uso com dados de teste
    dados_teste = {
        'id_regiao': 3, #0-4
        'dolar': 5.1,
        'faixa_faturamento_anual': 11, #0-17
        'faixa_idade_empresa': 2, #0-5
        'faixa_n_lojas': 7, #0-11
        'faixa_n_funcionarios': 6, #0-13
        'faixa_capital_social': 8, #0-13
        'faixa_total_produtos': 12 #0-12
    }

    print("\n" + "="*50)
    print("PREDITOR BASELINE - RANDOM FOREST")
    print("="*50)
    
    print("\nDados de entrada:")
    for chave, valor in dados_teste.items():
        print(f"  {chave:30s}: {valor}")

    classe, probs = preditor(dados_teste)

    print("\n" + "="*50)
    print("RESULTADO DA PREDIÇÃO")
    print("="*50)
    print(f"\nClasse predita: {classe}")
    
    print("\nProbabilidades por classe:")
    faixas = ['Classe 1 (0-8%)', 'Classe 2 (8-16%)', 'Classe 3 (16-24%)']
    for i, (faixa, prob) in enumerate(zip(faixas, probs)):
        print(f"  {faixa:20s}: {prob:.2%}")
    
    print("\n" + "="*50)
