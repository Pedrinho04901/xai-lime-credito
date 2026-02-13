# XAI com LIME – Análise de Crédito

## 📌 Objetivo do Projeto
Este projeto tem como objetivo aplicar **Explainable Artificial Intelligence (XAI)** utilizando a biblioteca **LIME (Local Interpretable Model-agnostic Explanations)** para explicar decisões de um modelo de Machine Learning aplicado à **concessão de crédito**.

O modelo prevê se um cliente possui **bom crédito** ou **mau crédito**, e o LIME é utilizado para interpretar **uma previsão individual**, mostrando quais atributos mais influenciaram a decisão.

---

## 📂 Estrutura do Projeto

xai-lime-credito/  
├── data/  
│   └── german_credit.csv  
│  
├── images/  
│   └── lime_explanation.png  
│  
├── src/  
│   └── main.py  
│  
├── venv/  
└── README.md  

---

## 📊 Dataset

- **Nome:** German Credit Dataset  
- **Formato:** CSV  
- **Amostras:** 1000 registros  
- **Atributos:** Características financeiras e pessoais  

### Target
- `1` → Bom crédito  
- `2` → Mau crédito (convertido para 0 no código)

Este dataset é amplamente utilizado em estudos acadêmicos de **análise de risco de crédito**.

---

## 🤖 Modelo de Machine Learning

Foi utilizado um **Random Forest Classifier**, escolhido por:

- Bom desempenho em dados tabulares  
- Capacidade de capturar relações não lineares  
- Compatibilidade com técnicas de XAI  

### Etapas do Modelo
1. Leitura do dataset  
2. Separação entre features (X) e target (y)  
3. Divisão em dados de treino e teste  
4. Treinamento do modelo  
5. Avaliação da acurácia  

---

## 📈 Avaliação do Modelo

Resultado obtido na execução:

Acurácia do modelo: **0.685**

Esse valor é consistente com resultados esperados para o German Credit Dataset.

---

## 🔍 Explainable AI com LIME

O **LIME (Local Interpretable Model-agnostic Explanations)** foi utilizado para explicar **uma decisão individual** do modelo.

### Funcionamento
- Gera variações próximas da instância analisada  
- Treina um modelo linear local  
- Mede a influência de cada atributo na previsão  

### Resultado
O gráfico apresenta:
- 🟢 **Barras verdes** → contribuem para *bom crédito*  
- 🔴 **Barras vermelhas** → contribuem para *mau crédito*  

O gráfico é salvo automaticamente em:

images/lime_explanation.png

---

## 🖼️ Interpretação do Gráfico

Exemplos de atributos explicados:

- `duration` → duração do crédito  
- `age` → idade do cliente  
- `savings` → poupança  
- `credit_history` → histórico de crédito  
- `property` → propriedade  

Cada barra representa o impacto daquele atributo **na decisão do modelo para um único cliente**.

---

## ▶️ Como Executar o Projeto

### 1️⃣ Criar e ativar o ambiente virtual

python -m venv venv  
venv\Scripts\activate  

### 2️⃣ Instalar dependências

pip install pandas scikit-learn matplotlib lime  

### 3️⃣ Executar o projeto

python src/main.py  

Após a execução:
- a acurácia será exibida no terminal  
- o gráfico do LIME será salvo na pasta `images/`  

---

## 🧠 Conclusão

Este projeto demonstra como técnicas de **Explainable AI** podem tornar modelos de Machine Learning mais **transparentes e interpretáveis**, especialmente em contextos sensíveis como **análise de crédito**.

O uso do LIME permite:
- compreender decisões individuais  
- aumentar a confiança no modelo  
- apoiar auditorias e decisões humanas  

---

## 📚 Tecnologias Utilizadas

- Python  
- Pandas  
- Scikit-learn  
- Matplotlib  
- LIME  

---

## ✍️ Autor

Pedro Fortunato

Projeto desenvolvido para fins acadêmicos e educacionais.