from flask import Flask, request, jsonify
from flask_cors import CORS
import librosa
import numpy as np
import joblib
import os

app = Flask(__name__)
# O CORS permite que página HTML comunique com o servidor
CORS(app)

# 1. CARREGAMENTO DO MODELO
print("A carregar o modelo de Machine Learning...")
try:
    modelo_svm = joblib.load('modelo_carrinho_svm.pkl')
    print("Modelo carregado e pronto para previsões!")
except Exception as e:
    print(f"Erro ao carregar o modelo: {e}")


# 2. ROTA DE PREVISÃO (A API)
@app.route('/prever_comando', methods=['POST'])
def prever_comando():
    # Verifica se o ficheiro de áudio veio na requisição
    if 'audio' not in request.files:
        return jsonify({'erro': 'Nenhum áudio enviado.'}), 400

    arquivo_audio = request.files['audio']
    caminho_temporario = "temp_audio.wav"

    try:
        # Guarda o ficheiro temporariamente
        arquivo_audio.save(caminho_temporario)

        # 3. CARREGA O ÁUDIO
        audio, sample_rate = librosa.load(caminho_temporario, sr=22050)

        # FILTRO ANTI-RUÍDO
        volume_maximo = np.max(np.abs(audio))

        if volume_maximo < 0.035:
            comando_reconhecido = "Pare"
            print(f"[Ignorado] Apenas ruído de fundo detetado. Volume: {volume_maximo:.3f}")

        else:
            # Só aciona a Inteligência Artificial se o volume for alto (alguém falou)

            # ---------------------------------------------------------
            # ESPELHO DO TREINAMENTO (Sincronizado com features.py)
            # ---------------------------------------------------------
            # 1. Corta o silêncio (mesma sensibilidade top_db=40)
            audio_sem_silencio, _ = librosa.effects.trim(audio, top_db=40)

            # 2. Padroniza para 1 segundo exato
            tamanho_desejado = int(sample_rate * 1.0)
            audio_fixo = librosa.util.fix_length(data=audio_sem_silencio, size=tamanho_desejado)

            # 3. Extrai as características normais e as derivadas (Deltas)
            mfccs = librosa.feature.mfcc(y=audio_fixo, sr=sample_rate, n_mfcc=13)
            delta_mfccs = librosa.feature.delta(mfccs)
            delta2_mfccs = librosa.feature.delta(mfccs, order=2)

            # 4. Empilha tudo e faz o achatamento (Flatten)
            caracteristicas_completas = np.vstack([mfccs, delta_mfccs, delta2_mfccs])
            vetor_features = caracteristicas_completas.flatten()
            # ---------------------------------------------------------

            # Passa pelo pipeline (StandardScaler -> PCA -> SVM)
            predicao = modelo_svm.predict([vetor_features])
            comando_reconhecido = predicao[0]
            print(f"[IA Acionada] Comando reconhecido: {comando_reconhecido} | Volume: {volume_maximo:.3f}")

        # Apaga o ficheiro temporário
        if os.path.exists(caminho_temporario):
            os.remove(caminho_temporario)

        # Responde ao HTML com um formato JSON
        return jsonify({
            'sucesso': True,
            'comando': comando_reconhecido
        })

    except Exception as e:
        if os.path.exists(caminho_temporario):
            os.remove(caminho_temporario)
        return jsonify({'erro': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)