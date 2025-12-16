# Modelo Baseline - Random Forest

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Configurações
ARQUIVO_DADOS = "datasetfinal.xlsx"
COLUNAS_EXCLUIR = ["tempo_desde_ultima_compra", "id_cnae", "selic", "ipca", "nivel_atividade", "faixa_percentual_faturamento", "porte", "mes", "faixa_quantidade"]
BINS_DESCONTO = [0, 0.08, 0.16, 0.24]
RANDOM_STATE = 12

# X1   = mes
# X2   = id_regiao
# X3   = faixa_quantidade
# X4   = tempo_desde_ultima_compra
# X5   = dolar
# X6   = selic
# X7   = ipca
# X8   = id_cnae
# X9   = faixa_faturamento_anual
# X10  = faixa_idade_empresa
# X11  = faixa_n_lojas
# X12  = faixa_n_funcionarios
# X13  = faixa_capital_social
# X14  = porte
# X15  = nivel_atividade
# X16  = faixa_total_produtos
# X17  = faixa_percentual_faturamento

# Carregar e preparar dados
df = pd.read_excel(ARQUIVO_DADOS)

# Criar classes de desconto
labels = list(range(1, len(BINS_DESCONTO)))
df["desconto_class"] = pd.cut(df["desconto"], bins=BINS_DESCONTO, labels=labels, include_lowest=True)

# Separar features e target
y = df["desconto_class"]
X = df.drop(["desconto", "desconto_class"] + COLUNAS_EXCLUIR, axis=1, errors='ignore')

# Normalização
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Treinar modelo
model = RandomForestClassifier(random_state=RANDOM_STATE)
model.fit(X_train, y_train)

# Predições
y_pred = model.predict(X_test)

# Métricas de avaliação
print("\nMétricas gerais:")
print(f"Acurácia:        {accuracy_score(y_test, y_pred):.4f}")
print(f"Precisão (macro): {precision_score(y_test, y_pred, average='macro'):.4f}")
print(f"Recall (macro):   {recall_score(y_test, y_pred, average='macro'):.4f}")
print(f"F1-Score (macro): {f1_score(y_test, y_pred, average='macro'):.4f}")

# Validação cruzada (10-fold)
print("\nValidação cruzada (10-fold):")
cv_accuracy = cross_val_score(model, X_scaled, y, cv=10, scoring='accuracy')
cv_f1 = cross_val_score(model, X_scaled, y, cv=10, scoring='f1_macro')

print(f"Acurácia média:  {cv_accuracy.mean():.4f} (±{cv_accuracy.std():.4f})")
print(f"F1-Score médio:  {cv_f1.mean():.4f} (±{cv_f1.std():.4f})")

# Matriz de confusão
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            linewidths=1.5, linecolor='white',
            annot_kws={'size': 14, 'weight': 'bold'},
            square=True)

plt.title('Matriz de Confusão', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Classe Predita', fontsize=12, fontweight='bold')
plt.ylabel('Classe Real', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('matriz_confusao.png', dpi=300, bbox_inches='tight')
plt.show()

# Importância das variáveis
importances = pd.DataFrame({
    'Variável': X.columns,
    'Importância': model.feature_importances_
}).sort_values('Importância', ascending=False)

print("\nImportância das variáveis:")
for _, row in importances.iterrows():
    print(f"{row['Variável']:30s}: {row['Importância']:.4f}")

# Plote de importâncias
plt.figure(figsize=(10, 8))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importances)))

plt.barh(importances['Variável'], importances['Importância'], 
         color=colors, edgecolor='black', linewidth=1)

for i, (_, row) in enumerate(importances.iterrows()):
    plt.text(row['Importância'], i, f" {row['Importância']:.4f}", 
             va='center', fontsize=9, fontweight='bold')

plt.xlabel('Importância', fontsize=12, fontweight='bold')
plt.ylabel('Variáveis', fontsize=12, fontweight='bold')
plt.title('Importância das Variáveis', fontsize=14, fontweight='bold', pad=15)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('importancia_variaveis.png', dpi=300, bbox_inches='tight')
print("✅ Importância das Variáveis salva em 'importancia_variaveis.png'")
plt.show()

# Salvar modelo
with open('modelo_randomforest.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\nModelo salvo com sucesso!")
print("Arquivos gerados:")
print(" - modelo_randomforest.pkl")
print(" - scaler.pkl")
print(" - matriz_confusao.png")
print(" - importancia_variaveis.png")


