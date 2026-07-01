import pandas as pd
from tqdm import tqdm
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from collections import Counter, defaultdict
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.metrics.pairwise import cosine_similarity
import langdetect
from langdetect import detect
import logging

warnings.filterwarnings('ignore')
logging.getLogger("transformers").setLevel(logging.WARNING)

# Download necessário apenas uma vez
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class SistemaRecomendacaoEventos:
    def __init__(self, n_topics_bertopic=30, random_state=42, n_clusters=30):  # Substituído min_cluster_size por n_clusters
        """
        Inicializa o sistema de recomendação com BERTopic multilíngue usando K-means

        Args:
            n_topics_bertopic (int): Número aproximado de tópicos para BERTopic
            random_state (int): Seed para reprodutibilidade
            n_clusters (int): Número de clusters para o K-means
        """
        self.n_topics_bertopic = n_topics_bertopic
        self.random_state = random_state
        self.n_clusters = n_clusters  # Novo parâmetro para K-means

        # Modelos para embeddings multilíngues
        self.sentence_model = None
        self.bertopic_model = None

        # Stopwords multilíngues
        self.stop_words_pt = set(stopwords.words('portuguese'))
        self.stop_words_en = set(stopwords.words('english'))

        # Dados e resultados
        self.df_treino = None
        self.df_teste = None
        self.topic_to_events_mapping = {}
        self.event_to_topics_mapping = defaultdict(list)

        # Métricas de avaliação para recomendação
        self.metricas = {
            'precision_at_k': {},
            'recall_at_k': {},
            'f1_at_k': {},
            'map_score': 0,
            'ndcg_score': 0
        }

    def detect_language(self, text):
        """Detecta o idioma do texto"""
        try:
            if pd.isna(text) or text.strip() == '':
                return 'unknown'
            lang = detect(text)
            return lang if lang in ['pt', 'en'] else 'unknown'
        except:
            return 'unknown'

    def preprocess_text_multilingual(self, text, language='unknown'):
        """
        Pré-processamento multilíngue melhorado

        Args:
            text (str): Texto para processar
            language (str): Idioma detectado ('pt', 'en', ou 'unknown')
        """
        if not isinstance(text, str) or pd.isna(text):
            return ""

        # Converter para minúsculas
        text = text.lower()

        # Remover caracteres especiais, mas manter acentos
        text = re.sub(r'[^\w\s\u00C0-\u017F]', ' ', text)

        # Remover números isolados
        text = re.sub(r'\b\d+\b', '', text)

        # Remover espaços múltiplos
        text = re.sub(r'\s+', ' ', text)

        # Remover stopwords baseado no idioma
        words = text.split()
        if language == 'pt':
            words = [word for word in words if word not in self.stop_words_pt and len(word) > 2]
        elif language == 'en':
            words = [word for word in words if word not in self.stop_words_en and len(word) > 2]
        else:
            # Para idioma desconhecido, remove stopwords de ambos
            words = [word for word in words if
                    word not in self.stop_words_pt and
                    word not in self.stop_words_en and
                    len(word) > 2]

        return ' '.join(words).strip()

    def carregar_dados(self, caminho_csv, min_artigos_por_evento=8):
        """
        Carrega, detecta idiomas, filtra e divide os dados

        Args:
            caminho_csv (str): Caminho para o arquivo CSV
            min_artigos_por_evento (int): Número mínimo de artigos por evento
        """
        print("Carregando dados...")
        df_completo = pd.read_csv(caminho_csv, encoding='utf-8')

        print(f"Dataset original: {len(df_completo)} artigos")
        print(f"Eventos únicos no dataset original: {df_completo['evento_nome'].nunique()}")

        # Detectar idiomas
        print("Detectando idiomas dos textos...")
        tqdm.pandas(desc="Detectando idiomas")
        df_completo['idioma_titulo'] = df_completo['titulo_artigo'].progress_apply(self.detect_language)
        df_completo['idioma_resumo'] = df_completo['resumo'].progress_apply(self.detect_language)

        # Estatísticas de idiomas antes da filtragem
        print("\nDistribuição de idiomas antes da filtragem:")
        print("Títulos:", df_completo['idioma_titulo'].value_counts())
        print("Resumos:", df_completo['idioma_resumo'].value_counts())
        
        # NOVO: Filtrar artigos com idioma desconhecido
        total_antes = len(df_completo)
        
        # Manter apenas artigos onde tanto o título quanto o resumo têm idioma conhecido (pt ou en)
        df_completo = df_completo[
            (df_completo['idioma_titulo'].isin(['pt', 'en'])) & 
            (df_completo['idioma_resumo'].isin(['pt', 'en']))
        ]
        
        artigos_removidos = total_antes - len(df_completo)
        
        print(f"\nArtigos com idioma desconhecido removidos: {artigos_removidos} ({artigos_removidos/total_antes:.1%} do total)")
        print(f"Dataset após remoção de artigos com idioma desconhecido: {len(df_completo)} artigos")

        # Estatísticas de idiomas após filtragem
        print("\nDistribuição de idiomas após filtragem:")
        print("Títulos:", df_completo['idioma_titulo'].value_counts())
        print("Resumos:", df_completo['idioma_resumo'].value_counts())

        # Filtrar eventos com menos artigos
        print(f"\nFiltrando eventos com menos de {min_artigos_por_evento} artigos...")
        contagem_eventos = df_completo['evento_nome'].value_counts()
        eventos_validos = contagem_eventos[contagem_eventos >= min_artigos_por_evento].index.tolist()

        print(f"Eventos removidos ({len(contagem_eventos) - len(eventos_validos)}):")
        eventos_removidos = contagem_eventos[contagem_eventos < min_artigos_por_evento]
        for evento, count in list(eventos_removidos.items())[:10]:  # Mostrar apenas os primeiros 10
            print(f"  - {evento}: {count} artigos")
        if len(eventos_removidos) > 10:
            print(f"  ... e mais {len(eventos_removidos) - 10} eventos")

        # Filtrar o dataframe
        df_filtrado = df_completo[df_completo['evento_nome'].isin(eventos_validos)].copy()

        print(f"\nDataset após filtragem: {len(df_filtrado)} artigos")
        print(f"Eventos válidos: {len(eventos_validos)}")

        # Aplicar pré-processamento multilíngue
        print("Aplicando pré-processamento multilíngue...")
        tqdm.pandas(desc="Processando títulos")
        df_filtrado['titulo_processed'] = df_filtrado.progress_apply(
            lambda row: self.preprocess_text_multilingual(row['titulo_artigo'], row['idioma_titulo']),
            axis=1
        )

        tqdm.pandas(desc="Processando resumos")
        df_filtrado['resumo_processed'] = df_filtrado.progress_apply(
            lambda row: self.preprocess_text_multilingual(row['resumo'], row['idioma_resumo']),
            axis=1
        )

        # Criar texto combinado
        df_filtrado['texto_completo'] = (
            df_filtrado['titulo_processed'] + " " + df_filtrado['resumo_processed']
        ).str.strip()

        # Remover textos muito curtos (menos de 10 caracteres)
        mask_texto_valido = df_filtrado['texto_completo'].str.len() >= 10
        df_filtrado = df_filtrado[mask_texto_valido].copy()

        print(f"Dataset após remoção de textos muito curtos: {len(df_filtrado)} artigos")

        # Dividir estratificadamente
        self.df_treino, self.df_teste = train_test_split(
            df_filtrado, test_size=0.2, random_state=self.random_state,
            stratify=df_filtrado['evento_nome']
        )

        print(f"\nDivisão estratificada:")
        print(f"  Treino: {len(self.df_treino)} artigos ({len(self.df_treino['evento_nome'].unique())} eventos)")
        print(f"  Teste: {len(self.df_teste)} artigos ({len(self.df_teste['evento_nome'].unique())} eventos)")

        return self.df_treino, self.df_teste

    def inicializar_modelos(self):
        """Inicializa modelos de embeddings multilíngues"""
        print("Carregando modelo multilíngue...")

        # Usar modelo multilíngue otimizado
        self.sentence_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

        print("Modelo multilíngue carregado com sucesso!")

    def _criar_mapeamentos(self):
        """Cria mapeamentos entre tópicos e eventos"""
        print("Criando mapeamentos tópico-evento...")

        # Mapear tópicos para eventos (com pesos)
        for topic in self.df_treino['topic_bertopic'].unique():
            if topic == -1:  # Pular outliers
                continue

            artigos_topic = self.df_treino[self.df_treino['topic_bertopic'] == topic]
            eventos_contagem = artigos_topic['evento_nome'].value_counts()

            # Criar distribuição de probabilidade normalizada
            eventos_prob = (eventos_contagem / eventos_contagem.sum()).to_dict()
            self.topic_to_events_mapping[topic] = eventos_prob

            # Mapear eventos para tópicos
            for evento in eventos_contagem.index:
                self.event_to_topics_mapping[evento].append(topic)

    def _analisar_topics_bertopic(self):
        """Análise detalhada dos tópicos descobertos"""
        print("\n=== ANÁLISE DETALHADA DOS TÓPICOS ===")

        topics_unicos = sorted([t for t in self.df_treino['topic_bertopic'].unique() if t != -1])

        print(f"Total de tópicos válidos: {len(topics_unicos)}")

        # Analisar outliers
        outliers = len(self.df_treino[self.df_treino['topic_bertopic'] == -1])
        if outliers > 0:
            print(f"Artigos não classificados (outliers): {outliers}")

        # Analisar cada tópico
        for topic in topics_unicos[:10]:  # Mostrar apenas os primeiros 10
            artigos_topic = self.df_treino[self.df_treino['topic_bertopic'] == topic]
            eventos_contagem = artigos_topic['evento_nome'].value_counts()

            # Palavras-chave do tópico
            try:
                topic_info = self.bertopic_model.get_topic(topic)
                palavras_chave = [palavra for palavra, _ in topic_info[:8]] if topic_info else []
            except:
                palavras_chave = []

            print(f"\n--- Tópico {topic} ({len(artigos_topic)} artigos) ---")
            print(f"Palavras-chave: {', '.join(palavras_chave)}")
            print(f"Top 3 eventos:")

            for evento, contagem in list(eventos_contagem.items())[:3]:
                porcentagem = (contagem / len(artigos_topic)) * 100
                print(f"  • {evento}: {contagem} artigos ({porcentagem:.1f}%)")

    def treinar_bertopic(self):
        """Treina o modelo BERTopic com K-means em vez de HDBSCAN"""
        print("Treinando modelo BERTopic com K-means...")

        textos_treino = self.df_treino['texto_completo'].tolist()

        # Configurações otimizadas para dados multilíngues
        umap_model = UMAP(
            n_neighbors=15,
            n_components=10,
            min_dist=0.1,
            metric='cosine',
            random_state=self.random_state
        )

        # Substituído HDBSCAN por KMeans
        kmeans_model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,  # Número de inicializações diferentes
            max_iter=300  # Máximo de iterações para convergência
        )

        # Vectorizer multilíngue
        vectorizer_model = CountVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.7,
            max_features=5000,
            token_pattern=r'\b[a-zA-ZÀ-ÿ]{3,}\b'  # Incluir caracteres acentuados
        )

        # Inicializar BERTopic com K-means
        self.bertopic_model = BERTopic(
            embedding_model=self.sentence_model,
            umap_model=umap_model,
            hdbscan_model=kmeans_model,  # BERTopic aceita outros algoritmos no lugar do HDBSCAN
            vectorizer_model=vectorizer_model,
            verbose=True,
            calculate_probabilities=True,
            nr_topics="auto"
        )

        # Treinar o modelo
        topics, probs = self.bertopic_model.fit_transform(textos_treino)

        # Adicionar ao dataframe
        self.df_treino['topic_bertopic'] = topics
        # No K-means não temos probabilidades reais como no HDBSCAN, então vamos atribuir 1.0
        self.df_treino['topic_prob'] = 1.0

        # Criar mapeamentos
        self._criar_mapeamentos()

        # Analisar resultados
        self._analisar_topics_bertopic()

        n_topics = len(set(topics))
        print(f"Modelo BERTopic com K-means treinado! {n_topics} tópicos descobertos.")

        return topics, probs

    def recomendar_eventos(self, titulo, resumo, top_k=5):
        """
        Recomenda eventos baseado no BERTopic com K-means
        
        Args:
            titulo (str): Título do artigo
            resumo (str): Resumo do artigo
            top_k (int): Número de recomendações

        Returns:
            list: Lista de tuplas (evento, score)
        """
        # Detectar idiomas
        lang_titulo = self.detect_language(titulo)
        lang_resumo = self.detect_language(resumo)

        # Pré-processar
        titulo_proc = self.preprocess_text_multilingual(titulo, lang_titulo)
        resumo_proc = self.preprocess_text_multilingual(resumo, lang_resumo)
        texto_completo = (titulo_proc + " " + resumo_proc).strip()

        if len(texto_completo) < 5:
            return []

        # Prever tópico
        try:
            topics, _ = self.bertopic_model.transform([texto_completo])
            topic = topics[0]
            
            # Com K-means, todos os pontos são atribuídos a algum cluster
            # então não precisamos do tratamento especial para outliers (-1)
            
            if topic in self.topic_to_events_mapping:
                eventos_prob = self.topic_to_events_mapping[topic]
                recomendacoes = sorted(eventos_prob.items(),
                                     key=lambda x: x[1],
                                     reverse=True)[:top_k]
                return recomendacoes, topic, 1.0  # Confiança fixa em 1.0 para K-means
            else:
                # Este caso só ocorrerá se algo der errado
                # Usar abordagem de similaridade de embeddings como fallback
                embedding = self.sentence_model.encode([texto_completo])[0]
                
                # Calcular similaridade com todos os artigos do conjunto de treino
                embeddings_treino = self.sentence_model.encode(self.df_treino['texto_completo'].tolist())
                similaridades = cosine_similarity([embedding], embeddings_treino)[0]
                
                # Obter os índices dos N artigos mais similares
                indices_similares = similaridades.argsort()[-30:][::-1]
                
                # Contar eventos entre os artigos mais similares
                contagem_eventos = Counter()
                for idx in indices_similares:
                    evento = self.df_treino.iloc[idx]['evento_nome']
                    # Ponderar pela similaridade
                    contagem_eventos[evento] += similaridades[idx]
                
                # Normalizar pontuações
                total = sum(contagem_eventos.values())
                recomendacoes = [(evento, score/total) for evento, score in contagem_eventos.most_common(top_k)]
                return recomendacoes, topic, max(similaridades)

        except Exception as e:
            print(f"Erro na recomendação: {e}")
            return [], -1, 0

    def avaliar_recomendacao(self, k_values=[1, 3, 5]):
        """
        Avalia o sistema de recomendação usando métricas apropriadas

        Args:
            k_values (list): Valores de k para avaliar precision@k, recall@k
        """
        print("\n=== AVALIAÇÃO DO SISTEMA DE RECOMENDAÇÃO ===")

        precisoes = {k: [] for k in k_values}
        recalls = {k: [] for k in k_values}

        # Avaliar cada artigo do conjunto de teste
        for idx, row in tqdm(self.df_teste.iterrows(), total=len(self.df_teste),
                            desc="Avaliando recomendações"):

            evento_verdadeiro = row['evento_nome']
            titulo = row['titulo_artigo']
            resumo = row['resumo']

            # Obter recomendações
            recomendacoes, topic, confidence = self.recomendar_eventos(
                titulo, resumo, top_k=max(k_values)
            )

            if not recomendacoes:
                # Se não há recomendações, precision e recall são 0
                for k in k_values:
                    precisoes[k].append(0)
                    recalls[k].append(0)
                continue

            eventos_recomendados = [evento for evento, score in recomendacoes]

            # Calcular métricas para cada k
            for k in k_values:
                eventos_top_k = eventos_recomendados[:k]

                # Precision@k: quantos dos k recomendados são corretos
                precision_k = 1 if evento_verdadeiro in eventos_top_k else 0
                precisoes[k].append(precision_k)

                # Recall@k: se o evento correto está entre os k recomendados
                recall_k = 1 if evento_verdadeiro in eventos_top_k else 0
                recalls[k].append(recall_k)

        # Calcular médias
        for k in k_values:
            precision_media = np.mean(precisoes[k])
            recall_media = np.mean(recalls[k])
            f1_score = 2 * precision_media * recall_media / (precision_media + recall_media) if (precision_media + recall_media) > 0 else 0

            self.metricas['precision_at_k'][k] = precision_media
            self.metricas['recall_at_k'][k] = recall_media
            self.metricas['f1_at_k'][k] = f1_score

            print(f"Precision@{k}: {precision_media:.4f}")
            print(f"Recall@{k}: {recall_media:.4f}")
            print(f"F1-Score@{k}: {f1_score:.4f}")
            print()

        # Calcular cobertura do sistema
        artigos_com_recomendacao = 0
        for idx, row in self.df_teste.iterrows():
            recomendacoes, _, _ = self.recomendar_eventos(
                row['titulo_artigo'], row['resumo'], top_k=1
            )
            if recomendacoes:
                artigos_com_recomendacao += 1

        cobertura = artigos_com_recomendacao / len(self.df_teste)
        print(f"Cobertura do sistema: {cobertura:.4f} ({artigos_com_recomendacao}/{len(self.df_teste)} artigos)")

        return self.metricas

    def visualizar_resultados(self):
        """Visualiza os resultados da avaliação com matriz de confusão e gráfico de perda"""
        if not self.metricas['precision_at_k']:
            print("Execute a avaliação primeiro!")
            return

        # Criar figura com 2x2 subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # --- 1. Gráfico das métricas (original) ---
        k_values = list(self.metricas['precision_at_k'].keys())
        precision_values = list(self.metricas['precision_at_k'].values())
        recall_values = list(self.metricas['recall_at_k'].values())
        f1_values = list(self.metricas['f1_at_k'].values())

        ax1.plot(k_values, precision_values, marker='o', label='Precision@k', linewidth=2)
        ax1.plot(k_values, recall_values, marker='s', label='Recall@k', linewidth=2)
        ax1.plot(k_values, f1_values, marker='^', label='F1-Score@k', linewidth=2)
        ax1.set_xlabel('k (Top-k Recomendações)')
        ax1.set_ylabel('Score')
        ax1.set_title('Métricas de Avaliação do Sistema de Recomendação')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(k_values)

        # --- 2. Distribuição de tópicos (original) ---
        topic_counts = self.df_treino['topic_bertopic'].value_counts()
        # Com K-means não temos outliers (-1), então podemos usar todos os tópicos
        topic_counts_clean = topic_counts

        ax2.hist(topic_counts_clean.values, bins=20, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Número de Artigos por Tópico')
        ax2.set_ylabel('Frequência')
        ax2.set_title('Distribuição de Artigos por Tópico')
        ax2.grid(True, alpha=0.3)

        # --- 3. NOVO: Matriz de confusão ---
        print("Gerando matriz de confusão para k=1...")
        
        y_true = []
        y_pred = []
        
        # Avaliar cada artigo do conjunto de teste para k=1
        for idx, row in tqdm(self.df_teste.iterrows(), total=len(self.df_teste),
                            desc="Preparando matriz de confusão"):
            evento_verdadeiro = row['evento_nome']
            titulo = row['titulo_artigo']
            resumo = row['resumo']
            
            # Obter recomendações
            recomendacoes, _, _ = self.recomendar_eventos(titulo, resumo, top_k=1)
            
            y_true.append(evento_verdadeiro)
            if recomendacoes:
                y_pred.append(recomendacoes[0][0])  # Pegar o primeiro evento recomendado
            else:
                y_pred.append("SEM_RECOMENDAÇÃO")
        
        # Criar lista de eventos únicos para a matriz de confusão
        # Limitamos a 15 eventos para não tornar a matriz muito grande
        eventos_mais_comuns = Counter(y_true).most_common(15)
        eventos_para_matriz = [evento for evento, _ in eventos_mais_comuns]
        
        # Filtrar apenas os eventos mais comuns
        indices_filtrados = [i for i, evento in enumerate(y_true) if evento in eventos_para_matriz]
        y_true_filtrado = [y_true[i] for i in indices_filtrados]
        y_pred_filtrado = [y_pred[i] for i in indices_filtrados]
        
        # Criar matriz de confusão para os eventos mais comuns
        conf_matrix = confusion_matrix(y_true_filtrado, y_pred_filtrado, labels=eventos_para_matriz)
        
        # Normalizar para percentagem
        conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
        conf_matrix_norm = np.nan_to_num(conf_matrix_norm)  # Substituir NaN por zero
        
        # Plotar matriz de confusão
        sns.heatmap(conf_matrix_norm, annot=False, fmt='.2f', cmap='Blues', 
                    xticklabels=[ev[:10]+'...' for ev in eventos_para_matriz], 
                    yticklabels=[ev[:10]+'...' for ev in eventos_para_matriz],
                    ax=ax3)
        ax3.set_xlabel('Evento Predito')
        ax3.set_ylabel('Evento Real')
        ax3.set_title('Matriz de Confusão (Top 15 Eventos)')
        plt.setp(ax3.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        # --- 4. NOVO: Gráfico de "perda" ---
        # Como não temos um histórico de perda durante o treinamento,
        # vamos criar um gráfico que mostra a relação entre confiança e precisão
        
        print("Gerando gráfico de perda...")
        
        # Coletar dados de confiança e acerto
        confiancas = []
        acertos = []
        
        # Avaliar cada artigo do conjunto de teste
        for idx, row in tqdm(self.df_teste.iterrows(), total=len(self.df_teste),
                            desc="Preparando gráfico de perda"):
            evento_verdadeiro = row['evento_nome']
            titulo = row['titulo_artigo']
            resumo = row['resumo']
            
            # Obter recomendações
            recomendacoes, _, confidence = self.recomendar_eventos(titulo, resumo, top_k=3)
            
            if recomendacoes:
                eventos_recomendados = [evento for evento, _ in recomendacoes]
                acerto = 1 if evento_verdadeiro in eventos_recomendados else 0
                confiancas.append(confidence)
                acertos.append(acerto)
        
        # Organizar dados por confiança
        dados = sorted(zip(confiancas, acertos), key=lambda x: x[0])
        confiancas_ordenadas, acertos_ordenados = zip(*dados) if dados else ([], [])
        
        # Calcular precisão por faixas de confiança
        faixas = np.linspace(min(confiancas_ordenadas) if confiancas_ordenadas else 0, 
                             max(confiancas_ordenadas) if confiancas_ordenadas else 1, 
                             10)
        precisoes_por_faixa = []
        confiancas_por_faixa = []
        
        for i in range(len(faixas)-1):
            indices = [j for j, conf in enumerate(confiancas_ordenadas) 
                      if faixas[i] <= conf < faixas[i+1]]
            if indices:
                acertos_na_faixa = [acertos_ordenados[j] for j in indices]
                precisao = sum(acertos_na_faixa) / len(acertos_na_faixa)
                precisoes_por_faixa.append(precisao)
                confiancas_por_faixa.append((faixas[i] + faixas[i+1]) / 2)
        
        # Plotar relação entre confiança e precisão
        if confiancas_por_faixa:
            # Linha de precisão por confiança
            ax4.plot(confiancas_por_faixa, precisoes_por_faixa, 'b-o', linewidth=2)
            
            # Linha de "perda" (1 - precisão)
            perda = [1 - p for p in precisoes_por_faixa]
            ax4.plot(confiancas_por_faixa, perda, 'r-^', linewidth=2, label='Perda (1 - Precisão)')
            
            ax4.set_xlabel('Confiança da Recomendação')
            ax4.set_ylabel('Score')
            ax4.set_title('Relação entre Confiança e Precisão/Perda')
            ax4.legend(['Precisão', 'Perda (1 - Precisão)'])
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'Dados insuficientes para gerar gráfico', 
                    horizontalalignment='center', verticalalignment='center')

        plt.tight_layout()
        plt.show()

        # Estatísticas dos tópicos (original)
        print(f"\nEstatísticas dos tópicos:")
        print(f"Número total de tópicos: {len(topic_counts_clean)}")
        print(f"Média de artigos por tópico: {topic_counts_clean.mean():.2f}")
        print(f"Mediana de artigos por tópico: {topic_counts_clean.median():.2f}")
        print(f"Tópico com mais artigos: {topic_counts_clean.max()} artigos")
        print(f"Tópico com menos artigos: {topic_counts_clean.min()} artigos")

def main():
    """Função principal para BERTopic com K-means"""
    # Inicializar sistema com parâmetros otimizados para K-means
    sistema = SistemaRecomendacaoEventos(
        n_topics_bertopic=25,
        random_state=42,
        n_clusters=30  # Definindo o número de clusters para K-means
    )

    try:
        # Carregar e processar dados
        sistema.carregar_dados("eventos_artigos_filtrados.csv", min_artigos_por_evento=8)

        # Inicializar modelos
        sistema.inicializar_modelos()

        # Treinar BERTopic com K-means
        sistema.treinar_bertopic()

        # Avaliar sistema
        sistema.avaliar_recomendacao(k_values=[1, 3, 5, 10])

        # Visualizar resultados
        sistema.visualizar_resultados()
        
        # Adicionar resumo das métricas calculadas
        print("\n=== RESUMO DAS MÉTRICAS DE AVALIAÇÃO ===")
        print("| {:^10} | {:^12} | {:^12} | {:^12} |".format("k", "Precision", "Recall", "F1-Score"))
        print("|" + "-" * 48 + "|")
        
        for k in sorted(sistema.metricas['precision_at_k'].keys()):
            precision = sistema.metricas['precision_at_k'][k]
            recall = sistema.metricas['recall_at_k'][k]
            f1 = sistema.metricas['f1_at_k'][k]
            print("| {:^10} | {:^12.4f} | {:^12.4f} | {:^12.4f} |".format(k, precision, recall, f1))
        
        # Exemplo de uso
        print("\n=== EXEMPLO DE RECOMENDAÇÃO ===")
        if len(sistema.df_teste) > 0:
            exemplo = sistema.df_teste.iloc[0]
            print(f"Artigo de exemplo:")
            print(f"Título: {exemplo['titulo_artigo'][:100]}...")
            print(f"Evento real: {exemplo['evento_nome']}")

            recomendacoes, topic, confidence = sistema.recomendar_eventos(
                exemplo['titulo_artigo'],
                exemplo['resumo'],
                top_k=5
            )

            print(f"\nTópico identificado: {topic} (confiança: {confidence:.3f})")
            print("Top 5 eventos recomendados:")
            for i, (evento, score) in enumerate(recomendacoes, 1):
                print(f"  {i}. {evento} (score: {score:.3f})")

    except Exception as e:
        print(f"Erro durante a execução: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()