import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. Carregando o Dataset
df = pd.read_csv('features_carrinho.csv')

# 2. Separando as Características (X) e o Rótulo/Comando (y)
X = df.drop('rotulo', axis=1)
y = df['rotulo']

# 3. Dividindo em Treino (80%) e Teste (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Criando e Treinando o Modelo com a Arquitetura Vencedora
# O Pipeline:
#   1. StandardScaler: Padroniza as escalas.
#   2. PCA(n_components=50): Reduz centenas de colunas para as 50 mais representativas.
#   3. SVC: Classifica linearmente.
print("A construir e treinar o modelo (StandardScaler -> PCA -> SVM)...")
modelo = make_pipeline(
    StandardScaler(),
    PCA(n_components=60),
    SVC(kernel='rbf', C=10, gamma='scale', probability=True)
)

modelo.fit(X_train, y_train)

# 5. Avaliando o Modelo
y_pred = modelo.predict(X_test)

print("\n" + "="*40)
print("RELATÓRIO DE DESEMPENHO (ARQUITETURA PCA)")
print("="*40)
print(f"Acurácia Geral: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print(classification_report(y_test, y_pred))

# 6. Guardar o Modelo
joblib.dump(modelo, 'modelo_carrinho_svm.pkl')
print("\nModelo exportado com sucesso como 'modelo_carrinho_svm.pkl'.")