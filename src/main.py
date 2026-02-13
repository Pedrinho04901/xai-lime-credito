# ==========================================================
# DECIFRANDO A CAIXA PRETA - LIME + CRÉDITO BANCÁRIO
# ==========================================================

# 1. IMPORTAÇÃO DAS BIBLIOTECAS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from lime.lime_tabular import LimeTabularExplainer


# 2. CARREGAMENTO DO DATASET
columns = [
    'status_account', 'duration', 'credit_history', 'purpose',
    'credit_amount', 'savings', 'employment_duration',
    'installment_rate', 'personal_status_sex', 'other_debtors',
    'present_residence', 'property', 'age',
    'other_installment_plans', 'housing',
    'existing_credits', 'job',
    'num_dependents', 'telephone', 'foreign_worker', 'target'
]

data = pd.read_csv(
    'data/german_credit.csv',
    sep=r'\s+',
    header=None,
    names=columns,
    engine='python'
)

# Target: 1 = bom crédito | 2 = mau crédito
data['target'] = data['target'].map({1: 1, 2: 0})


# 3. SEPARAÇÃO DE FEATURES E TARGET
X = data.drop('target', axis=1)
y = data['target']


# 4. DIVISÃO EM TREINO E TESTE
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# 5. NORMALIZAÇÃO DOS DADOS
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 6. TREINAMENTO DO MODELO
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# Avaliação do modelo
y_pred = model.predict(X_test_scaled)
print("Acurácia do modelo:", accuracy_score(y_test, y_pred))


# 7. CONFIGURAÇÃO DO LIME
explainer = LimeTabularExplainer(
    training_data=X_train_scaled,
    feature_names=X.columns,
    class_names=['Mau Crédito', 'Bom Crédito'],
    mode='classification'
)


# 8. EXPLICAÇÃO DE UMA PREVISÃO INDIVIDUAL
# Escolha de um cliente específico do conjunto de teste
indice_cliente = 5

explicacao = explainer.explain_instance(
    X_test_scaled[indice_cliente],
    model.predict_proba,
    num_features=10
)


# 9. VISUALIZAÇÃO E SALVAMENTO DO RESULTADO
fig = explicacao.as_pyplot_figure()
plt.tight_layout()
plt.savefig('images/lime_explanation.png')
plt.show()