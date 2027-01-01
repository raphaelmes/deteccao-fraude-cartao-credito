# Detecção de Fraude em Cartão de Crédito

Projeto de classificação binária em Python voltado para detecção de transações fraudulentas em um cenário de desbalanceamento extremo, percorrendo todo o pipeline: exploração, preparação dos dados, comparação de modelos, otimização com ajuste de limiar e explicabilidade com SHAP.

## 1. O Problema e o Impacto do Desbalanceamento

O dataset utilizado (`creditcard.csv`, carregado diretamente via URL oficial do TensorFlow) reúne 284.807 transações reais, das quais apenas **0,17%** são fraudes e **99,83%** são transações normais.

Nesse cenário, a **acurácia engana**: um modelo ingênuo que classificasse todas as transações como legítimas atingiria ~99,83% de acurácia sem detectar nenhuma fraude. Por isso, a avaliação foi focada na classe positiva (fraude):

- **Recall:** mede a proporção de fraudes reais que o modelo conseguiu capturar (métrica prioritária, pois falsos negativos geram prejuízo financeiro direto).
- **Precisão:** mede quantas das transações sinalizadas como fraude eram realmente fraudulentas (controla o atrito de bloquear compras legítimas).
- **F1-Score e Curva Precisão-Recall (PR-AUC):** sintetizam o equilíbrio entre precisão e recall de forma muito mais realista que a curva ROC em bases altamente desbalanceadas.

## 2. Preparação dos Dados

- **Transformação logarítmica:** criação da coluna `Amount_log` com `np.log1p` para reduzir a forte assimetria dos valores das transações, removendo o `Amount` bruto.
- **Divisão estratificada (80/20):** separação com `stratify=y` preservando a mesma proporção de fraudes nos dois conjuntos — **227.845 registros de treino** (394 fraudes — 0,173%) e **56.962 registros de teste** (98 fraudes — 0,172%).
- **Padronização sem vazamento de dados:** aplicação do `StandardScaler` ajustado exclusivamente no treino e encapsulado dentro de um `Pipeline` na etapa de validação cruzada.

## 3. Comparação entre os Modelos (Classe Fraude)

| Modelo | Precisão | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (Baseline) | 0.8312 | 0.6531 | 0.7314 | 0.9595 | 0.7386 |
| Random Forest (`class_weight='balanced'`) | **0.8404** | 0.8061 | **0.8229** | 0.9732 | 0.8314 |
| XGBoost (`scale_pos_weight`) | 0.7387 | 0.8367 | 0.7847 | **0.9771** | **0.8553** |
| Pipeline Random Forest (`GridSearchCV` \| Limiar 0.5) | 0.5658 | 0.8776 | 0.6880 | - | - |
| Pipeline Random Forest (`GridSearchCV` \| Limiar 0.3) | 0.1849 | **0.8980** | 0.3066 | - | - |

Os modelos baseados em árvores entregaram um salto expressivo em relação à Regressão Logística (`Recall = 0.6531`, `PR-AUC = 0.7386`):
- O **Random Forest balanceado** alcançou o melhor equilíbrio entre precisão e recall (`F1 = 0.8229` e `Precisão = 0.8404`).
- O **XGBoost ponderado** obteve o melhor desempenho global de ranqueamento (`PR-AUC = 0.8553`, `ROC-AUC = 0.9771`) e maior captura entre os modelos base (`Recall = 0.8367`).

## 4. Limiar de Decisão e Explicabilidade (SHAP)

- **Otimização e escolha do limiar (0.5 vs. 0.3):** o `GridSearchCV` (3 *folds*, 24 combinações) otimizado por `recall` selecionou `max_depth=6`, `min_samples_leaf=5` e `n_estimators=50` (melhor recall em validação cruzada: `0.8224`). Ao reduzir o limiar de `0.5` para `0.3`, o **Recall subiu de 0.8776 para 0.8980**, mas a **Precisão caiu drasticamente de 0.5658 para 0.1849** (`F1-Score` de `0.6880` para `0.3066`). Na prática, o **limiar 0.5** é a escolha mais sustentável para operação, pois já captura quase 88% das fraudes sem gerar uma enxurrada de falsos bloqueios; o limiar `0.3` só faz sentido como fila de revisão automática secundária.
- **Importância das variáveis e SHAP (Global e Individual):**
  - No ranking do XGBoost, **V14** disparou como a variável mais determinante (~0,48 de importância), seguida por **V4**, **V12**, **V8** e pela variável criada **`Amount_log`** (já figurando no Top 5).
  - No gráfico *Beeswarm* (visão global), valores baixos de **V14**, **V12** e **V10** e valores altos de **V4** empurram consistentemente a previsão para fraude.
  - No gráfico *Waterfall* (visão individual de uma fraude real), partindo do valor base `E[f(X)] = -0.044`, o modelo elevou a pontuação até `f(x) = 9.185`, impulsionado principalmente por **V14** (`+5.37`), **V10** (`+1.98`), **V17** (`+0.91`), **V12** (`+0.64`), **V16** (`+0.62`) e **V4** (`+0.56`), superando os contrapesos de **V8** (`-0.50`) e **V2** (`-0.48`).

## 5. O Que Foi Evoluído em Relação ao Fluxo Base

- **Random Forest no `Pipeline` com ajuste de limiar:** em vez de restringir o `Pipeline` e o `GridSearchCV` a modelos mais simples, o Random Forest com `class_weight='balanced'` foi encapsulado junto ao `StandardScaler`, otimizado diretamente para `recall` e avaliado sob dois pontos de corte (`0.5` e `0.3`).
- **Compensação de desbalanceamento no XGBoost:** configuração dinâmica de `scale_pos_weight` proporcional à razão entre transações normais e fraudulentas no treino, com uso de `tree_method='hist'` para ganho de eficiência.
- **Explicabilidade em dois níveis:** combinação da importância nativa do XGBoost com gráficos SHAP global (*Beeswarm*) e individual (*Waterfall*).

## Como Executar

1. Abra o arquivo `deteccao_fraude_cartao.ipynb` no Google Colab ou Jupyter Notebook.
2. Execute as células em ordem — a base de dados é lida diretamente pela URL oficial, sem necessidade de baixar ou versionar o arquivo `.csv`.
