import os
import librosa
import numpy as np
import pandas as pd

CAMINHO_DATASET = "Vozes"


def extrair_mfcc(caminho_arquivo, n_mfcc=13, duracao_segundos=1.0):
    try:
        # Carrega o áudio
        audio, sample_rate = librosa.load(caminho_arquivo, sr=22050)

        # NOVO: Corta o silêncio do início e do fim (Top_db=40 é a sensibilidade do corte)
        audio_sem_silencio, _ = librosa.effects.trim(audio, top_db=40)

        # Agora padronizamos o áudio já cortado para 1 segundo
        tamanho_desejado = int(sample_rate * 1.0)
        audio_fixo = librosa.util.fix_length(data=audio_sem_silencio, size=tamanho_desejado)

        # Extrai os MFCCs normais
        mfccs = librosa.feature.mfcc(y=audio_fixo, sr=sample_rate, n_mfcc=13)

        # Calcula a velocidade de mudança (Delta) e a aceleração (Delta-Delta)
        delta_mfccs = librosa.feature.delta(mfccs)
        delta2_mfccs = librosa.feature.delta(mfccs, order=2)

        caracteristicas_completas = np.vstack([mfccs, delta_mfccs, delta2_mfccs])
        vetor_final = caracteristicas_completas.flatten()

        return vetor_final

    except Exception as e:
        print(f"Erro ao processar {caminho_arquivo}: {e}")
        return None


def criar_dataframe_audios(caminho_base):
    dados_extraidos = []

    classes = [nome for nome in os.listdir(caminho_base) if os.path.isdir(os.path.join(caminho_base, nome))]

    print(f"Classes encontradas: {classes}")

    for rotulo in classes:
        caminho_classe = os.path.join(caminho_base, rotulo)

        for nome_arquivo in os.listdir(caminho_classe):
            if nome_arquivo.lower().endswith(('.wav', '.ogg', '.flac', '.mp3')):
                caminho_arquivo = os.path.join(caminho_classe, nome_arquivo)

                # Extrai o vetor longo (terá centenas de posições)
                features = extrair_mfcc(caminho_arquivo)

                if features is not None:
                    # CORREÇÃO CRÍTICA: Iterar sobre o tamanho real do vetor (len(features))
                    # e não apenas os primeiros 13, para não descartar a linha do tempo.
                    linha = {f"feature_{i + 1}": features[i] for i in range(len(features))}
                    linha["rotulo"] = rotulo

                    dados_extraidos.append(linha)

        print(f"-> Extração concluída para a classe: '{rotulo}'")

    df = pd.DataFrame(dados_extraidos)
    return df


if __name__ == "__main__":
    if not os.path.exists(CAMINHO_DATASET):
        print(f"ATENÇÃO: Crie uma pasta chamada '{CAMINHO_DATASET}' e coloque as pastas das classes dentro dela.")
    else:
        df_audios = criar_dataframe_audios(CAMINHO_DATASET)

        print("\nPrévia do DataFrame gerado:")
        print(df_audios.head())

        # O número de colunas agora deverá ser superior a 500
        print(f"\nFormato final (Linhas, Colunas): {df_audios.shape}")
        print(df_audios['rotulo'].value_counts())

        df_audios.to_csv("features_carrinho.csv", index=False)