# Semantic Event Matcher

Um sistema inteligente de recomendação de eventos acadêmicos baseado em análise semântica de artigos científicos usando BERTopic e K-means clustering.

## 📋 Descrição

Este projeto implementa um sistema de recomendação que utiliza técnicas de processamento de linguagem natural e machine learning para sugerir eventos acadêmicos relevantes com base no conteúdo de artigos científicos. O sistema analisa títulos e resumos de artigos para identificar padrões temáticos e recomendar os eventos mais adequados para submissão.

## 🚀 Características Principais

- **Análise Semântica Multilíngue**: Suporte para português e inglês com detecção automática de idioma
- **Topic Modeling Avançado**: Utilização do BERTopic com clustering K-means para identificação de tópicos
- **Sistema de Recomendação**: Algoritmo de recomendação baseado em similaridade semântica
- **Métricas de Avaliação**: Precision@k, Recall@k, F1-score, MAP e NDCG
- **Visualizações Interativas**: Gráficos e análises visuais dos resultados
- **Pré-processamento Inteligente**: Limpeza e normalização de texto multilíngue

## 🛠️ Tecnologias Utilizadas

- **Python 3.8+**
- **BERTopic**: Para topic modeling
- **Sentence Transformers**: Para embeddings semânticos
- **scikit-learn**: Para clustering K-means e métricas
- **UMAP**: Para redução de dimensionalidade
- **pandas**: Para manipulação de dados
- **matplotlib/seaborn**: Para visualizações
- **NLTK**: Para processamento de linguagem natural
- **langdetect**: Para detecção de idiomas

## 📊 Dataset

O projeto utiliza um dataset de artigos científicos filtrados (`eventos_artigos_filtrados.csv`) contendo:
- **12.632 artigos** de eventos acadêmicos brasileiros
- Campos: título do artigo, ano da edição, nome do evento, resumo
- Eventos incluem: SBSeg, WebMedia, SBBD, SBES, entre outros

## 🔧 Instalação

1. Clone o repositório:
```bash
git clone https://github.com/seu-usuario/semantic-event-matcher.git
cd semantic-event-matcher
```

2. Instale as dependências:
```bash
pip install pandas numpy scikit-learn
pip install bertopic sentence-transformers
pip install umap-learn matplotlib seaborn
pip install nltk langdetect tqdm
pip install torch transformers
```

3. Baixe os recursos do NLTK (executado automaticamente no primeiro uso):
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

## 🚀 Como Usar

### Execução Básica

```python
from kmeans_bertopic import SistemaRecomendacaoEventos

# Inicializar o sistema
sistema = SistemaRecomendacaoEventos(
    n_topics_bertopic=25,
    random_state=42,
    n_clusters=30
)

# Carregar e processar dados
sistema.carregar_dados("eventos_artigos_filtrados.csv", min_artigos_por_evento=8)

# Inicializar modelos
sistema.inicializar_modelos()

# Treinar BERTopic
sistema.treinar_bertopic()

# Avaliar sistema
sistema.avaliar_recomendacao(k_values=[1, 3, 5, 10])

# Visualizar resultados
sistema.visualizar_resultados()
```

### Recomendação de Eventos

```python
# Exemplo de recomendação
titulo = "Análise de Segurança em Sistemas Distribuídos"
resumo = "Este trabalho apresenta uma análise..."

recomendacoes, topico, confianca = sistema.recomendar_eventos(
    titulo, resumo, top_k=5
)

print(f"Tópico identificado: {topico}")
print(f"Confiança: {confianca:.3f}")
for i, (evento, score) in enumerate(recomendacoes, 1):
    print(f"{i}. {evento} (score: {score:.3f})")
```

## 📈 Métricas de Avaliação

O sistema fornece métricas abrangentes de avaliação:

| Métrica | k=1 | k=3 | k=5 | k=10 |
|---------|-----|-----|-----|------|
| Precision@k | 0.xxxx | 0.xxxx | 0.xxxx | 0.xxxx |
| Recall@k | 0.xxxx | 0.xxxx | 0.xxxx | 0.xxxx |
| F1-Score@k | 0.xxxx | 0.xxxx | 0.xxxx | 0.xxxx |

## 📁 Estrutura do Projeto

```
semantic-event-matcher/
│
├── kmeans-bertopic.py          # Implementação principal do sistema
├── kmeans-bertopic.ipynb       # Notebook Jupyter para análise
├── eventos_artigos_filtrados.csv  # Dataset de artigos científicos
├── README.md                   # Este arquivo
└── requirements.txt            # Dependências (opcional)
```

## 🔬 Funcionalidades do Sistema

### Pré-processamento
- Detecção automática de idioma (português/inglês)
- Remoção de stopwords multilíngues
- Normalização e limpeza de texto
- Filtragem de artigos por critérios de qualidade

### Modelagem de Tópicos
- BERTopic com embeddings BERT multilíngues
- Clustering K-means personalizado
- Redução de dimensionalidade com UMAP
- Visualizações interativas dos tópicos

### Sistema de Recomendação
- Mapeamento de tópicos para eventos
- Cálculo de similaridade semântica
- Ranking de eventos por relevância
- Suporte a consultas multilíngues

---

