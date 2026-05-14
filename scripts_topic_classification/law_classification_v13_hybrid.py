"""
Sistema Híbrido V13 - Classificação de Leis
Combina V12 (grupos) + Similarity Search (sistemas específicos)

Pipeline:
1. V12 classifica GRUPO (~70% acurácia)
2. Similarity busca DENTRO do grupo (~95% acurácia)
3. Retorna sistema específico + hierarquia completa

Acurácia esperada: 70% × 95% = 66.5%+
"""

import pandas as pd
import numpy as np
import joblib
import re
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
import warnings
from scripts_topic_classification.mapeamento_grupos_v12 import agrupar_simplificado
warnings.filterwarnings('ignore')


class LawClassificationV13Hybrid:
    """Sistema híbrido de classificação de leis"""
    
    def __init__(self):
        # Componente V12 (classificação de grupos)
        self.v12_model = None
        self.v12_vectorizer = None
        self.v12_classifier = None
        self.mapeamento_sistemas = None
        
        # Componente Similarity (busca específica)
        self.knowledge_base = None
        self.vectorizers = {}
        self.vectors = {}
        
        # Preprocessamento
        try:
            self.stop_words = set(stopwords.words('portuguese'))
        except:
            nltk.download('stopwords', quiet=True)
            nltk.download('rslp', quiet=True)
            self.stop_words = set(stopwords.words('portuguese'))
        
        self.stemmer = RSLPStemmer()
    
    def _preprocessar_texto(self, texto):
        """Preprocessamento igual ao treinamento"""
        if pd.isna(texto):
            return ""
        
        texto = str(texto).lower()
        texto = re.sub(r'[^a-záàâãéèêíïóôõöúçñ\s]', ' ', texto)
        
        tokens = texto.split()
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 2]
        tokens = [self.stemmer.stem(t) for t in tokens[:500]]
        
        return ' '.join(tokens)
    
    def load_v12_model(self, model_path='modelo_v12_simplificado_final.pkl'):
        """Carrega modelo V12 para classificação de grupos"""
        try:
            print(f"\n📦 Carregando V12: {model_path}")
            
            self.v12_model = joblib.load(model_path)
            self.v12_vectorizer = self.v12_model['vectorizer']
            self.v12_classifier = self.v12_model['classifier']
            
            # Tentar pegar mapeamento (pode ter nomes diferentes)
            if 'mapeamento_sistemas' in self.v12_model:
                self.mapeamento_sistemas = self.v12_model['mapeamento_sistemas']
            elif 'mapeamento_grupos' in self.v12_model:
                self.mapeamento_sistemas = self.v12_model['mapeamento_grupos']
            else:
                print("⚠️  Modelo sem mapeamento, criando mapeamento vazio")
                self.mapeamento_sistemas = {}
            
            grupos = self.v12_classifier.classes_
            print(f"✅ V12 carregado: {len(grupos)} grupos")
            
            if self.mapeamento_sistemas:
                print(f"✅ Mapeamento: {len(self.mapeamento_sistemas)} sistemas")
            
            return True
            
        except Exception as e:
            print(f"❌ Erro ao carregar V12: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def load_knowledge_base(self, kb_path='base_conhecimento.parquet'):
        """Carrega base de conhecimento para similarity search"""
        try:
            print(f"\n📚 Carregando base de conhecimento: {kb_path}")
            
            self.knowledge_base = pd.read_parquet(kb_path)
            
            # Verificar colunas necessárias
            required_cols = ['nor_cod', 'nor_eme', 'sistema_gestao']
            missing = [col for col in required_cols if col not in self.knowledge_base.columns]
            
            if missing:
                print(f"❌ Colunas faltando: {missing}")
                return False
            
            # CORREÇÃO: Adicionar coluna de grupo usando função agrupar_simplificado
            print("🔧 Criando coluna 'grupo' usando mapeamento_grupos_v12...")
            self.knowledge_base['grupo'] = self.knowledge_base['sistema_gestao'].apply(
                agrupar_simplificado
            )
            
            # Verificar se criou a coluna
            if 'grupo' not in self.knowledge_base.columns:
                print("❌ Erro: coluna 'grupo' não foi criada!")
                return False
            
            grupos_unicos = self.knowledge_base['grupo'].nunique()
            print(f"✅ Base carregada: {len(self.knowledge_base):,} normas, {grupos_unicos} grupos")
            
            # Criar vectorizers por grupo
            self._criar_vectorizers_por_grupo()
            
            return True
            
        except Exception as e:
            print(f"❌ Erro ao carregar base: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _criar_vectorizers_por_grupo(self):
        """Cria vectorizers separados para cada grupo"""
        print("\n🔧 Criando vectorizers por grupo...")
        
        grupos = self.knowledge_base['grupo'].dropna().unique()
        
        for grupo in grupos:
            # Filtrar normas deste grupo
            df_grupo = self.knowledge_base[self.knowledge_base['grupo'] == grupo].copy()
            
            if len(df_grupo) == 0:
                continue
            
            # Preprocessar textos
            df_grupo['texto_processado'] = df_grupo['nor_eme'].apply(
                self._preprocessar_texto
            )
            
            # Criar vectorizer para este grupo
            vectorizer = TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                min_df=2
            )
            
            try:
                vectors = vectorizer.fit_transform(df_grupo['texto_processado'])
                
                self.vectorizers[grupo] = vectorizer
                self.vectors[grupo] = {
                    'vectors': vectors,
                    'indices': df_grupo.index.tolist()
                }
                
                print(f"  ✓ {grupo}: {len(df_grupo)} normas, {vectors.shape[1]} features")
                
            except Exception as e:
                print(f"  ✗ {grupo}: {e}")
        
        print(f"✅ {len(self.vectorizers)} vectorizers criados")
    
    def classify(self, ementa, corpo="", top_n=5, min_similarity=0.45):
        """
        Pipeline híbrido de classificação
        
        Args:
            ementa: Texto da ementa
            corpo: Texto do corpo (opcional)
            top_n: Número de resultados por grupo
            min_similarity: Similaridade mínima
            
        Returns:
            dict com classificações detalhadas
        """
        try:
            # ETAPA 1: V12 classifica GRUPO
            texto_completo = f"{ementa} {corpo[:1000]}" if corpo else ementa
            texto_proc = self._preprocessar_texto(texto_completo)
            texto_vec = self.v12_vectorizer.transform([texto_proc])
            
            # Predição V12
            grupo_pred = self.v12_classifier.predict(texto_vec)[0]
            probabilidades = self.v12_classifier.predict_proba(texto_vec)[0]
            
            # Pegar top 2 grupos mais prováveis
            top_grupos_idx = np.argsort(probabilidades)[::-1][:2]
            grupos_buscar = [self.v12_classifier.classes_[idx] for idx in top_grupos_idx]
            
            # ETAPA 2: Similarity DENTRO dos grupos
            todas_classificacoes = []
            
            for grupo in grupos_buscar:
                if grupo not in self.vectorizers:
                    continue
                
                # Vetorizar texto para este grupo
                vectorizer = self.vectorizers[grupo]
                query_vec = vectorizer.transform([texto_proc])
                
                # Calcular similaridades
                vectors_grupo = self.vectors[grupo]['vectors']
                indices_grupo = self.vectors[grupo]['indices']
                
                similarities = cosine_similarity(query_vec, vectors_grupo)[0]
                
                # Top N mais similares
                top_indices = np.argsort(similarities)[::-1][:top_n]
                
                for idx in top_indices:
                    sim_score = similarities[idx]
                    
                    if sim_score < min_similarity:
                        continue
                    
                    # Pegar norma similar da base
                    kb_idx = indices_grupo[idx]
                    norma_similar = self.knowledge_base.iloc[kb_idx]
                    
                    # Classificar confiança
                    if sim_score >= 0.75:
                        confianca = 'ALTA'
                    elif sim_score >= 0.55:
                        confianca = 'BOA'
                    else:
                        confianca = 'BAIXA'
                    
                    # Montar texto completo da norma similar (ementa + corpo)
                    ementa_similar_full = str(norma_similar.get('nor_eme', ''))
                    corpo_similar = str(norma_similar.get('nor_cor_descricao', ''))
                    texto_completo_similar = f"{ementa_similar_full} {corpo_similar}".strip()
                    
                    classificacao = {
                        'sistema_gestao': norma_similar.get('sistema_gestao', ''),
                        'tema': norma_similar.get('tema', ''),
                        'subtema': norma_similar.get('subtema', ''),
                        'obrigacao': norma_similar.get('obrigacao_legal', ''),
                        'grupo': grupo,
                        'similarity_score': float(sim_score),
                        'confianca': confianca,
                        'nor_cod_similar': norma_similar.get('nor_cod', ''),
                        'ementa_similar': ementa_similar_full[:200],
                        'texto_completo_similar': texto_completo_similar[:2000],  # NOVO!
                        'grupo_probabilidade': float(probabilidades[top_grupos_idx[0]] 
                                                    if grupo == grupo_pred else probabilidades[top_grupos_idx[1]])
                    }
                    
                    todas_classificacoes.append(classificacao)
            
            # Remover duplicatas por sistema_gestao (manter maior similaridade)
            if todas_classificacoes:
                df_class = pd.DataFrame(todas_classificacoes)
                df_class = df_class.sort_values('similarity_score', ascending=False)
                df_class = df_class.drop_duplicates(subset=['sistema_gestao'], keep='first')
                todas_classificacoes = df_class.to_dict('records')
            
            # Resultado final
            return {
                'classificacoes': todas_classificacoes,
                'grupo_principal': grupo_pred,
                'grupo_probabilidade': float(probabilidades[top_grupos_idx[0]]),
                'multiplas_classificacoes': len(todas_classificacoes) > 1,
                'total_aspectos': len(todas_classificacoes),
                'ementa_completa': str(ementa),
                'corpo_completo': str(corpo) if corpo else '',
                'data_classificacao': datetime.now()
            }
            
        except Exception as e:
            print(f"❌ Erro na classificação: {e}")
            return {
                'erro': str(e),
                'classificacoes': [],
                'grupo_principal': None
            }
    
    def export_to_excel(self, resultados_df, filename):
        """Exporta resultados para Excel"""
        try:
            with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
                # Aba 1: Classificações
                colunas_ordem = ['index', 
                                'titulo_da_norma', 'origem_publicacao', 'texto_integral',
                                'aspecto', 
                                'sistema_gestao', 'tema', 'subtema', 'obrigacao',
                                'grupo', 'similarity_score', 'confianca',
                                'numero_norma_similar', 'ementa_similar', 'texto_completo_norma_similar',
                                'multiplas_classificacoes', 'total_aspectos',
                                'grupo_principal', 'grupo_probabilidade',
                                'data_classificacao']
                
                colunas_existentes = [col for col in colunas_ordem if col in resultados_df.columns]
                df_export = resultados_df[colunas_existentes].copy()
                
                df_export.to_excel(writer, sheet_name='Classificações', index=False)
                
                # Aba 2: Estatísticas
                stats = []
                stats.append(['Métrica', 'Valor'])
                stats.append(['Total de classificações', len(resultados_df)])
                stats.append(['Total de normas únicas', resultados_df['index'].nunique()])
                
                if 'confianca' in resultados_df.columns:
                    stats.append([''])
                    stats.append(['Distribuição de Confiança', ''])
                    for conf in ['ALTA', 'BOA', 'BAIXA']:
                        count = (resultados_df['confianca'] == conf).sum()
                        pct = count / len(resultados_df) * 100 if len(resultados_df) > 0 else 0
                        stats.append([conf, f"{count} ({pct:.1f}%)"])
                
                if 'sistema_gestao' in resultados_df.columns:
                    stats.append([''])
                    stats.append(['Top 15 Sistemas de Gestão', ''])
                    sistema_counts = resultados_df['sistema_gestao'].value_counts().head(15)
                    for sistema, count in sistema_counts.items():
                        pct = count / len(resultados_df) * 100 if len(resultados_df) > 0 else 0
                        stats.append([sistema[:60], f"{count} ({pct:.1f}%)"])
                
                if 'grupo' in resultados_df.columns:
                    stats.append([''])
                    stats.append(['Distribuição por Grupo', ''])
                    grupo_counts = resultados_df['grupo'].value_counts()
                    for grupo, count in grupo_counts.items():
                        pct = count / len(resultados_df) * 100 if len(resultados_df) > 0 else 0
                        stats.append([grupo, f"{count} ({pct:.1f}%)"])
                
                pd.DataFrame(stats).to_excel(writer, sheet_name='Estatísticas', 
                                            index=False, header=False)
            
            print(f"✅ Excel exportado: {filename}")
            return True
            
        except Exception as e:
            print(f"❌ Erro ao exportar Excel: {e}")
            return False


if __name__ == "__main__":
    print("🚀 Sistema Híbrido V13 - Law Classification")
    print("="*60)
    
    # Teste básico
    sistema = LawClassificationV13Hybrid()
    
    # Carregar modelos
    if sistema.load_v12_model():
        if sistema.load_knowledge_base():
            print("\n✅ Sistema pronto para uso!")
        else:
            print("\n❌ Erro ao carregar base de conhecimento")
    else:
        print("\n❌ Erro ao carregar modelo V12")